//! UMAP / densMAP Adam optimiser on MLX. Same maths and stateless edge
//! sampling as the cubecl version in `training::umap_optimiser_gpu`, so the
//! two agree up to float rounding.
//!
//! One epoch is two kernels, as on the cubecl path: gradient per node, then
//! the Adam step per coordinate. Above `NEG_WINDOW_NODES` nodes the negatives
//! move out of the gradient kernel into one launch per target window. MLX kernels write fresh output buffers, so
//! fusing them into one per-node kernel would be race-free, but it ran slower
//! than the split.
//!
//! The host stays at most one epoch ahead of the device: it submits epoch
//! `t` asynchronously, then waits on epoch `t - 1`. Unbounded, it would queue
//! the whole run and hold every epoch's buffers at once.

use crate::mlx::ffi::*;
use crate::prelude::*;
use crate::training::umap_csr::*;
use crate::training::umap_optimisers::UmapOptimParams;
use crate::utils::density::{correlation_stats, DENS_EPS};
use crate::utils::math::hilbert_order;

////////////
// Consts //
////////////

/// Threads per threadgroup for every kernel. Matches the cubecl optimiser's
/// preferred workgroup; not tuned on MLX.
const UMAP_MLX_THREADGROUP: i32 = 256;

/// Number of entries in the per-epoch f32 parameter buffer, see
/// [`GRAD_SOURCE`] for the layout.
const N_EPOCH_PARAMS: usize = 13;

/// Epochs between progress lines at normal verbosity.
pub(super) const LOG_EVERY: usize = 50;

/// Node count from which the nodes are relabelled along a Hilbert curve, so
/// graph neighbours sit close in memory. Same threshold as the cubecl path, so
/// both draw the same negatives at a given seed. Not tuned for speed: the
/// relabelling slows the CSR build on the host, which only large graphs earn
/// back.
pub(super) const HILBERT_MIN_N: usize = 100_000;

////////////////////
// Kernel sources //
////////////////////

/// Device twin of [`crate::training::umap_csr::hash32`].
const HASH_HEADER: &str = r#"
inline uint umap_hash32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Negatives an edge draws at this firing: `negatives_for_firing` on the CPU.
inline uint umap_negatives_at_firing(uint epoch, uint rate, uint lo, uint neg_num, uint neg_den) {
    uint k = (mulhi(epoch, rate) << 1) | (lo >> 31);
    uint count = k * neg_num / neg_den - (k - 1) * neg_num / neg_den;
    return (k == 1 && count > 0) ? count - 1 : count;
}

// Repulsion from the node's negatives in the target window [lo, hi): the
// whole Weyl sequence is replayed, only the targets in the window gathered.
// `P` because MLX binds arrays of fewer than 8 elements as `constant`.
template <int N_DIM, typename P>
inline void umap_repulse(
    P embd, thread float* grad, thread const float* self_pos,
    uint node, uint total, uint n, uint epoch, uint key, uint lo, uint hi,
    float a, float b, float two_gamma_b, float clip_val, float rep_eps) {
    uint x = umap_hash32(umap_hash32(key ^ node) ^ epoch);
    for (uint q = 0; q < total; q++) {
        x += 0x9e3779b9u;
        uint kn = mulhi(x, n);
        if (kn == node || kn < lo || kn >= hi) continue;
        uint base_k = kn * N_DIM;
        float dist_sq_k = 0.0f;
        for (int d = 0; d < N_DIM; d++) {
            float diff = self_pos[d] - embd[base_k + d];
            dist_sq_k += diff * diff;
        }
        float dist_sq_safe = dist_sq_k + rep_eps;
        float dist_sq_b = pow(dist_sq_safe, b);
        float denom = dist_sq_safe * (1.0f + a * dist_sq_b);
        float grad_coeff = min(two_gamma_b / denom, clip_val);
        for (int d = 0; d < N_DIM; d++) {
            grad[d] += grad_coeff * (self_pos[d] - embd[base_k + d]);
        }
    }
}
"#;

/// Gradient, one thread per node over its CSR slice: attraction and the
/// densMAP term on the edges that fire, then the node's negatives as one
/// Weyl sequence. Without densMAP a SIMD group walks its 32 rows in turn,
/// lanes striding each row, so the CSR reads coalesce. The CPU's stateless samples, as the cubecl
/// `umap_grad_accum`. Writes the full gradient and whether any edge fired.
///
/// Template ints: `N_DIM`, `DENS` (0 or 1, compiles the density term in or
/// out). `up = [n, epoch, key, neg_num, neg_den, neg_hi]`: negatives below `neg_hi`
/// are gathered here, later windows by [`NEG_WINDOW_SOURCE`]. `fp = [unused, a, b, 2ab,
/// 2 gamma b, clip, rep_eps, dist_sq_threshold, lr_alpha, epsc, 1 - beta1,
/// 1 - beta2, dens_coeff]`, shared by both epoch kernels.
const GRAD_SOURCE: &str = r#"
    uint node = thread_position_in_grid.x;
    uint n = up[0];
    uint epoch = up[1];
    uint key = up[2];
    uint neg_num = up[3];
    uint neg_den = up[4];

    float a = fp[1];
    float b = fp[2];
    float two_a_b = fp[3];
    float two_gamma_b = fp[4];
    float clip_val = fp[5];
    float rep_eps = fp[6];
    float dsq_thr = fp[7];
    float dens_coeff = fp[12];

    uint base_self = node * N_DIM;
    float self_pos[N_DIM];
    float grad[N_DIM];
    for (int d = 0; d < N_DIM; d++) {
        self_pos[d] = node < n ? embd[base_self + d] : 0.0f;
        grad[d] = 0.0f;
    }

    bool active = false;
    uint total = 0;
    if (!DENS) {
        // one row at a time per SIMD group: the lanes stride the row's
        // entries so the CSR reads are coalesced, and lane r keeps row r.
        // Every lane takes part, so nodes past n leave only after the walk.
        uint lane = thread_index_in_simdgroup;
        uint row0 = node - lane;
        for (uint r = 0; r < 32; r++) {
            uint row = row0 + r;
            if (row >= n) break;
            float rs[N_DIM];
            float acc[N_DIM];
            for (int d = 0; d < N_DIM; d++) {
                rs[d] = simd_shuffle(self_pos[d], (ushort)r);
                acc[d] = 0.0f;
            }
            uint cnt = 0;
            uint act = 0;
            uint row_end = node_edge_offsets[row + 1];
            for (uint pos = node_edge_offsets[row] + lane; epoch >= 1 && pos < row_end; pos += 32) {
                uint rate = rates[pos];
                uint lo = epoch * rate;
                if ((lo & 0x7fffffffu) >= rate) continue;
                act = 1;
                uint other = csr_other_node[pos];
                uint base_other = other * N_DIM;
                float delta[N_DIM];
                float dist_sq = 0.0f;
                for (int d = 0; d < N_DIM; d++) {
                    delta[d] = embd[base_other + d] - rs[d];
                    dist_sq += delta[d] * delta[d];
                }
                if (dist_sq >= dsq_thr) {
                    float dist_sq_b = pow(dist_sq, b);
                    float denom = 1.0f + a * dist_sq_b;
                    float grad_coeff = two_a_b * dist_sq_b / (dist_sq * denom);
                    for (int d = 0; d < N_DIM; d++) {
                        acc[d] += 2.0f * grad_coeff * delta[d];
                    }
                }
                cnt += umap_negatives_at_firing(epoch, rate, lo, neg_num, neg_den);
            }
            uint row_total = simd_sum(cnt);
            uint row_active = simd_max(act);
            for (int d = 0; d < N_DIM; d++) {
                float g = simd_sum(acc[d]);
                if (lane == r) grad[d] = g;
            }
            if (lane == r) {
                total = row_total;
                active = row_active != 0;
            }
        }
        if (node >= n) return;
    } else {
        if (node >= n) return;
        uint start = node_edge_offsets[node];
        uint end = node_edge_offsets[node + 1];
        for (uint pos = start; epoch >= 1 && pos < end; pos++) {
            uint rate = rates[pos];
            uint lo = epoch * rate;
            if ((lo & 0x7fffffffu) >= rate) continue;
            active = true;
            uint other = csr_other_node[pos];

            uint base_other = other * N_DIM;
            float delta[N_DIM];
            float dist_sq = 0.0f;
            for (int d = 0; d < N_DIM; d++) {
                delta[d] = embd[base_other + d] - self_pos[d];
                dist_sq += delta[d] * delta[d];
            }

            if (dist_sq >= dsq_thr) {
                float dist_sq_b = pow(dist_sq, b);
                float denom = 1.0f + a * dist_sq_b;
                float grad_coeff = two_a_b * dist_sq_b / (dist_sq * denom);
                for (int d = 0; d < N_DIM; d++) {
                    grad[d] += 2.0f * grad_coeff * delta[d];
                }

                // densMAP, signed along (self - other): ascent on the correlation.
                // The factor 2 mirrors the attractive term, as each undirected
                // edge is visited once per endpoint.
                if (DENS) {
                    float phi = 1.0f / denom;
                    float dphi_term = a * b * dist_sq_b / dist_sq * phi;
                    float common = 1.0f - b * (1.0f - phi);
                    float dr_self = (phi / dens_phi_sum[node])
                        * (common / exp(dens_re[node]) + dphi_term);
                    float dr_other = (phi / dens_phi_sum[other])
                        * (common / exp(dens_re[other]) + dphi_term);
                    float cor = dens_coeff
                        * (dens_weight[node] * dr_self + dens_weight[other] * dr_other)
                        / mu[csr_edge_idx[pos]];
                    float two_cor = 2.0f * cor;
                    for (int d = 0; d < N_DIM; d++) {
                        float g = clamp(two_cor * -delta[d], -clip_val, clip_val);
                        grad[d] += 2.0f * g;
                    }
                }
            }

            total += umap_negatives_at_firing(epoch, rate, lo, neg_num, neg_den);
        }
    }

    umap_repulse<N_DIM>(embd, grad, self_pos, node, total, n, epoch, key, 0, up[5],
                        a, b, two_gamma_b, clip_val, rep_eps);

    for (int d = 0; d < N_DIM; d++) {
        grad_out[base_self + d] = grad[d];
    }
    has_update[node] = active ? 1u : 0u;
    neg_total[node] = total;
"#;

/// Repulsion for one negative-target window, added onto the gradient. One
/// thread per node; runs after [`GRAD_SOURCE`], which wrote each node's
/// negative count. Writes the whole gradient, as MLX outputs are fresh.
///
/// Template int: `N_DIM`. `up = [n, epoch, key, lo, hi]`. `fp` as in
/// [`GRAD_SOURCE`].
const NEG_WINDOW_SOURCE: &str = r#"
    uint node = thread_position_in_grid.x;
    uint n = up[0];
    if (node >= n) return;
    uint base_self = node * N_DIM;
    float self_pos[N_DIM];
    float g[N_DIM];
    for (int d = 0; d < N_DIM; d++) {
        self_pos[d] = embd[base_self + d];
        g[d] = grad[base_self + d];
    }
    umap_repulse<N_DIM>(embd, g, self_pos, node, neg_total[node], n, up[1], up[2],
                        up[3], up[4], fp[1], fp[2], fp[4], fp[5], fp[6]);
    for (int d = 0; d < N_DIM; d++) {
        grad_out[base_self + d] = g[d];
    }
"#;

/// Adam step, one thread per coordinate. Nodes with no firing edge keep
/// their coordinates and moments, as in the cubecl `has_update` skip.
///
/// Template int: `N_DIM`. `up` and `fp` as in [`GRAD_SOURCE`].
const ADAM_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint n = up[0];
    if (i >= n * N_DIM) return;
    float lr_alpha = fp[8];
    float epsc = fp[9];
    float omb1 = fp[10];
    float omb2 = fp[11];
    float m_old = m[i];
    float v_old = v[i];
    float e_old = embd[i];
    if (has_update[i / N_DIM] != 0) {
        float g = grad[i];
        float m_new = m_old + omb1 * (g - m_old);
        float v_new = v_old + omb2 * (g * g - v_old);
        m_out[i] = m_new;
        v_out[i] = v_new;
        embd_out[i] = e_old + lr_alpha * m_new / (sqrt(v_new) + epsc);
    } else {
        m_out[i] = m_old;
        v_out[i] = v_old;
        embd_out[i] = e_old;
    }
"#;

/// densMAP embedding radii, one thread per node over its full CSR slice.
/// Writes `re = log(dens_eps + sum phi * dsq / sum phi)` and `phi_sum`.
///
/// Template int: `N_DIM`. `up = [n]`. `rp = [a, b, dens_eps, tiny]`, `tiny`
/// floors the kernel sum for nodes left isolated by edge pruning.
const RADII_KERNEL_SOURCE: &str = r#"
    uint node = thread_position_in_grid.x;
    uint n = up[0];
    if (node >= n) return;
    float a = rp[0];
    float b = rp[1];
    float dens_eps = rp[2];
    float tiny = rp[3];

    uint base_self = node * N_DIM;
    float sum_sq = 0.0f;
    float sum_phi = 0.0f;
    for (uint pos = node_edge_offsets[node]; pos < node_edge_offsets[node + 1]; pos++) {
        uint base_other = csr_other_node[pos] * N_DIM;
        float dist_sq = 0.0f;
        for (int d = 0; d < N_DIM; d++) {
            float diff = embd[base_self + d] - embd[base_other + d];
            dist_sq += diff * diff;
        }
        float phi = 1.0f / (1.0f + a * pow(dist_sq, b));
        sum_sq += phi * dist_sq;
        sum_phi += phi;
    }
    re[node] = log(dens_eps + sum_sq / max(sum_phi, tiny));
    phi_sum[node] = sum_phi;
"#;

//////////////////
// Device state //
//////////////////

/// The arrays every epoch reads and rewrites.
struct EpochState {
    /// Embedding `[n * n_dim]`
    embd: Array,
    /// First Adam moment `[n * n_dim]`
    m: Array,
    /// Second Adam moment `[n * n_dim]`
    v: Array,
}

/// Arrays uploaded once and read by every epoch.
struct GraphArrays {
    /// CSR row pointers `[n + 1]`
    node_edge_offsets: Array,
    /// CSR edge index per entry; densMAP only, a `[1]` dummy otherwise
    csr_edge_idx: Array,
    /// CSR other endpoint per entry
    csr_other_node: Array,
    /// Fixed-point firing rate per CSR entry
    rates: Array,
    /// Graph weight per edge `[n_edges]`; densMAP only, a `[1]` dummy otherwise
    mu: Array,
}

/// densMAP arrays the gradient kernel reads; `[1]` dummies when the density
/// term is off this epoch, since the `DENS = 0` kernel never touches them.
struct DensArrays {
    /// Embedding log radii `[n]`
    re: Array,
    /// Per-node kernel sums `[n]`
    phi_sum: Array,
    /// Per-node correlation sensitivities `[n]`
    weight: Array,
}

impl DensArrays {
    /// Length-one placeholders for epochs without the density term.
    ///
    /// ### Returns
    ///
    /// Three `[1]` zero arrays
    fn dummy() -> Self {
        Self {
            re: Array::from_f32(&[0.0], &[1]),
            phi_sum: Array::from_f32(&[0.0], &[1]),
            weight: Array::from_f32(&[0.0], &[1]),
        }
    }
}

/// One-dimensional launch over at least `total` threads, rounded up to whole
/// threadgroups: the CSR walks stride by the SIMD width, so a partial group
/// would skip entries. Every kernel has to return for threads past `total`.
///
/// ### Params
///
/// * `total` - Number of threads with work
///
/// ### Returns
///
/// `(grid, threadgroup)` for [`MetalKernel::apply`]
pub(super) fn launch_1d(total: usize) -> ([i32; 3], [i32; 3]) {
    let tg = UMAP_MLX_THREADGROUP as usize;
    ([(total.div_ceil(tg) * tg) as i32, 1, 1], [tg as i32, 1, 1])
}

/// The compiled kernels plus the run constants they are launched with.
struct Kernels {
    /// [`GRAD_SOURCE`]
    grad: MetalKernel,
    /// [`NEG_WINDOW_SOURCE`]
    neg_window: MetalKernel,
    /// [`ADAM_SOURCE`]
    adam: MetalKernel,
    /// densMAP radii kernel, [`RADII_KERNEL_SOURCE`]
    radii: MetalKernel,
    /// Number of nodes
    n: usize,
    /// Embedding dimensionality
    n_dim: usize,
    /// Nodes per negative-target window, `n` split evenly into windows of at
    /// most [`NEG_WINDOW_NODES`]. A single window (`>= n`) keeps the
    /// negatives in the gradient kernel
    window: usize,
}

impl Kernels {
    /// Register every kernel. MLX compiles each on first use.
    ///
    /// ### Params
    ///
    /// * `n` - Number of nodes
    /// * `n_dim` - Embedding dimensionality
    ///
    /// ### Returns
    ///
    /// The kernel set
    fn new(n: usize, n_dim: usize) -> Self {
        let grad = MetalKernel::new(
            "manifolds_umap_grad",
            &[
                "embd",
                "rates",
                "node_edge_offsets",
                "csr_edge_idx",
                "csr_other_node",
                "mu",
                "dens_re",
                "dens_phi_sum",
                "dens_weight",
                "up",
                "fp",
            ],
            &["grad_out", "has_update", "neg_total"],
            HASH_HEADER,
            GRAD_SOURCE,
        );
        let neg_window = MetalKernel::new(
            "manifolds_umap_neg_window",
            &["embd", "neg_total", "grad", "up", "fp"],
            &["grad_out"],
            HASH_HEADER,
            NEG_WINDOW_SOURCE,
        );
        let adam = MetalKernel::new(
            "manifolds_umap_adam",
            &["grad", "has_update", "m", "v", "embd", "up", "fp"],
            &["embd_out", "m_out", "v_out"],
            "",
            ADAM_SOURCE,
        );
        let radii = MetalKernel::new(
            "manifolds_umap_dens_radii",
            &["embd", "node_edge_offsets", "csr_other_node", "up", "rp"],
            &["re", "phi_sum"],
            "",
            RADII_KERNEL_SOURCE,
        );
        let n_windows = n.div_ceil(NEG_WINDOW_NODES as usize).max(1);
        Self {
            grad,
            neg_window,
            adam,
            radii,
            n,
            n_dim,
            window: n.div_ceil(n_windows),
        }
    }

    /// Thread grid with one thread per node.
    ///
    /// ### Returns
    ///
    /// `(grid, threadgroup)` for [`MetalKernel::apply`]
    fn node_grid(&self) -> ([i32; 3], [i32; 3]) {
        launch_1d(self.n)
    }

    /// Queue one epoch: gradient, then the Adam step.
    ///
    /// ### Params
    ///
    /// * `st` - State of the previous epoch
    /// * `g` - Constant graph arrays
    /// * `dens` - Density arrays, or dummies when `dens_on` is false
    /// * `dens_on` - Compile in the density term
    /// * `epoch` - Epoch
    /// * `key` - Negative-sample hash key
    /// * `neg_per_firing` - Negatives per firing as `(num, den)`
    /// * `fp` - Per-epoch f32 parameters, see [`GRAD_SOURCE`]
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) state of the next epoch
    #[allow(clippy::too_many_arguments)]
    fn epoch(
        &self,
        st: &EpochState,
        g: &GraphArrays,
        dens: &DensArrays,
        dens_on: bool,
        epoch: u32,
        key: u32,
        neg_per_firing: (u32, u32),
        fp: &Array,
        s: &Stream,
    ) -> Result<EpochState, ManifoldsError> {
        let total = [(self.n * self.n_dim) as i32];
        let nodes = [self.n as i32];
        let (grid, tg) = self.node_grid();
        let fused = self.window >= self.n;
        let neg_hi = if fused { self.n as u32 } else { 0 };
        let (neg_num, neg_den) = neg_per_firing;
        let up = Array::from_u32(&[self.n as u32, epoch, key, neg_num, neg_den, neg_hi], &[6]);
        let mut g_out = self
            .grad
            .apply(
                &[
                    &st.embd,
                    &g.rates,
                    &g.node_edge_offsets,
                    &g.csr_edge_idx,
                    &g.csr_other_node,
                    &g.mu,
                    &dens.re,
                    &dens.phi_sum,
                    &dens.weight,
                    &up,
                    fp,
                ],
                &[
                    OutputSpec {
                        shape: &total,
                        dtype: MLX_FLOAT32,
                    },
                    OutputSpec {
                        shape: &nodes,
                        dtype: MLX_UINT32,
                    },
                    OutputSpec {
                        shape: &nodes,
                        dtype: MLX_UINT32,
                    },
                ],
                grid,
                tg,
                &[("N_DIM", self.n_dim as i32), ("DENS", dens_on as i32)],
                s,
            )?
            .into_iter();
        let mut grad = g_out.next().expect("the gradient kernel has three outputs");
        let has_update = g_out.next().expect("the gradient kernel has three outputs");
        let neg_total = g_out.next().expect("the gradient kernel has three outputs");

        let mut lo = if fused { self.n } else { 0 };
        while lo < self.n {
            let hi = (lo + self.window).min(self.n);
            let wup = Array::from_u32(&[self.n as u32, epoch, key, lo as u32, hi as u32], &[5]);
            grad = self
                .neg_window
                .apply(
                    &[&st.embd, &neg_total, &grad, &wup, fp],
                    &[OutputSpec {
                        shape: &total,
                        dtype: MLX_FLOAT32,
                    }],
                    grid,
                    tg,
                    &[("N_DIM", self.n_dim as i32)],
                    s,
                )?
                .pop()
                .expect("the window kernel has one output");
            lo = hi;
        }

        let (grid, tg) = launch_1d(self.n * self.n_dim);
        let mut a_out = self
            .adam
            .apply(
                &[&grad, &has_update, &st.m, &st.v, &st.embd, &up, fp],
                &[
                    OutputSpec {
                        shape: &total,
                        dtype: MLX_FLOAT32,
                    },
                    OutputSpec {
                        shape: &total,
                        dtype: MLX_FLOAT32,
                    },
                    OutputSpec {
                        shape: &total,
                        dtype: MLX_FLOAT32,
                    },
                ],
                grid,
                tg,
                &[("N_DIM", self.n_dim as i32)],
                s,
            )?
            .into_iter();

        let mut next_a = || a_out.next().expect("the Adam kernel has three outputs");
        Ok(EpochState {
            embd: next_a(),
            m: next_a(),
            v: next_a(),
        })
    }

    /// Run the radii kernel on the current embedding and wait for it.
    ///
    /// ### Params
    ///
    /// * `embd` - Current embedding `[n * n_dim]`
    /// * `g` - Constant graph arrays
    /// * `up` - `[n]`
    /// * `rp` - `[a, b, dens_eps, tiny]`
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// Evaluated `(re, phi_sum)`, both `[n]`
    fn radii(
        &self,
        embd: &Array,
        g: &GraphArrays,
        up: &Array,
        rp: &Array,
        s: &Stream,
    ) -> Result<(Array, Array), ManifoldsError> {
        let nodes = [self.n as i32];
        let (grid, tg) = self.node_grid();
        let mut out = self
            .radii
            .apply(
                &[embd, &g.node_edge_offsets, &g.csr_other_node, up, rp],
                &[
                    OutputSpec {
                        shape: &nodes,
                        dtype: MLX_FLOAT32,
                    },
                    OutputSpec {
                        shape: &nodes,
                        dtype: MLX_FLOAT32,
                    },
                ],
                grid,
                tg,
                &[("N_DIM", self.n_dim as i32)],
                s,
            )?
            .into_iter();
        let re = out.next().expect("the radii kernel has two outputs");
        let phi_sum = out.next().expect("the radii kernel has two outputs");
        eval_all(&[&re, &phi_sum], false)?;
        Ok((re, phi_sum))
    }
}

/// Refresh the densMAP state for one epoch.
///
/// Radii on the device, then the correlation statistics on the host in `f64`
/// (summing `n` log-radii in `f32` is exactly the subtract-the-mean pattern
/// that loses its digits), then the per-node weights on the host, which is a
/// single pass over `n` values.
///
/// ### Params
///
/// * `k` - Kernel set
/// * `embd` - Current embedding
/// * `g` - Constant graph arrays
/// * `params` - UMAP parameters, for `a` and `b`
/// * `dens` - Constant density state, already in `f32`
/// * `s` - Stream to run on
///
/// ### Returns
///
/// The density arrays for the gradient kernel and `dens_coeff`
fn dens_update(
    k: &Kernels,
    embd: &Array,
    g: &GraphArrays,
    params: &UmapOptimParams<f32>,
    dens: &DensState<f32>,
    s: &Stream,
) -> Result<(DensArrays, f32), ManifoldsError> {
    let up = Array::from_u32(&[k.n as u32], &[1]);
    let rp = Array::from_f32(&[params.a, params.b, DENS_EPS as f32, f32::EPSILON], &[4]);
    let (re, phi_sum) = k.radii(embd, g, &up, &rp, s)?;
    let re_host = re.as_f32()?;
    let (re_mean, re_std, cov) = correlation_stats(re_host, &dens.r, dens.params.var_shift);
    let inv_var = 1.0 / (re_std * re_std);
    let weight: Vec<f32> = dens
        .r
        .iter()
        .zip(re_host)
        .map(|(&r, &re)| r - cov * (re - re_mean) * inv_var)
        .collect();
    let weight = Array::from_f32(&weight, &[k.n as i32]);
    let denom = k.n.saturating_sub(1).max(1) as f32;
    let coeff = dens.params.lambda * dens.mu_tot / (re_std * denom);
    Ok((
        DensArrays {
            re,
            phi_sum,
            weight,
        },
        coeff,
    ))
}

//////////
// Main //
//////////

/// Run the full UMAP (or densMAP) Adam optimisation on MLX.
///
/// Device-resident throughout: graph and state are uploaded once, the
/// gradient (one launch per negative window) and Adam kernels run per
/// epoch, and the embedding is read back once at the end. densMAP adds a
/// radii kernel and a host round trip on its active epochs, as on the cubecl
/// path. Computes in `f32` whatever `T` is.
///
/// Without densMAP and from [`HILBERT_MIN_N`] nodes, the nodes are relabelled
/// along a Hilbert curve over the initial layout before upload and mapped back
/// on readback. Same result in distribution, but the negative-sampling stream
/// differs from an unordered run at the same seed.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][n_dim]`, overwritten with the result
/// * `graph` - Adjacency list of the symmetrised UMAP graph. Self-loops are
///   dropped. Each entry is its own edge, so a weight that differs between
///   `(i, j)` and `(j, i)` applies as given in each direction
/// * `params` - Adam and UMAP hyperparameters
/// * `dens` - densMAP state, or `None` for plain UMAP
/// * `seed` - Seed for negative sampling, truncated to `u32`
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` with `embd` updated in place. `NoData` for an empty embedding,
/// `NoGraphEdges` if no edge survives, `MlxError` if an mlx-c call fails.
pub fn optimise_embedding_adam_mlx<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    dens: Option<&DensState<T>>,
    seed: u64,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    let n = embd.len();
    let n_epochs = params.epochs(n);
    if n == 0 {
        return Err(ManifoldsError::NoData);
    }
    check_graph_size(graph.len(), n)?;
    let n_dim = embd[0].len();
    let verbosity = parse_verbosity_level(verbose);

    let params = params.cast::<f32>();
    let dens = dens.map(|d| d.cast::<f32>());
    // densMAP state is indexed in the input labels, so it keeps them
    let order = (dens.is_none() && n_dim >= 2 && n >= HILBERT_MIN_N).then(|| hilbert_order(embd));
    let rank = order.as_ref().map(|order| {
        let mut rank = vec![0usize; n];
        for (new, &old) in order.iter().enumerate() {
            rank[old] = new;
        }
        rank
    });
    // one entry per directed edge, built in parallel; the sampling reads
    // nothing per undirected edge, as in `optimise_embedding_adam_parallel`
    let csr = UmapCsrGraph::from_entry_rows(n, |i| {
        let old = order.as_ref().map_or(i, |o| o[i]);
        let rank = rank.as_deref();
        graph[old]
            .iter()
            .map(move |&(j, w)| (rank.map_or(j, |r| r[j]), w.to_f32().unwrap()))
    })?;
    drop(rank);
    let embd_flat: Vec<f32> = (0..n)
        .flat_map(|new| {
            let old = order.as_ref().map_or(new, |o| o[new]);
            embd[old].iter().map(|x| x.to_f32().unwrap())
        })
        .collect();

    install_error_handler();
    let s = Stream::default_gpu();
    let k = Kernels::new(n, n_dim);

    let total = [(n * n_dim) as i32];
    let edges = [csr.n_edges as i32];
    let csr_len = [csr.csr_other_node.len() as i32];
    let zeros = vec![0.0f32; n * n_dim];
    // the edge index and weights only feed the density term
    let g = GraphArrays {
        node_edge_offsets: Array::from_u32(&csr.node_edge_offsets, &[n as i32 + 1]),
        csr_edge_idx: match dens.is_some() {
            true => Array::from_u32(&csr.csr_edge_idx, &csr_len),
            false => Array::from_u32(&[0], &[1]),
        },
        csr_other_node: Array::from_u32(&csr.csr_other_node, &csr_len),
        rates: Array::from_u32(&csr.firing_rates(), &csr_len),
        mu: match dens.is_some() {
            true => Array::from_f32(&csr.mu, &edges),
            false => Array::from_f32(&[0.0], &[1]),
        },
    };
    let mut st = EpochState {
        embd: Array::from_f32(&embd_flat, &total),
        m: Array::from_f32(&zeros, &total),
        v: Array::from_f32(&zeros, &total),
    };
    let key = negative_hash_key(seed);

    let two = 2.0f32;
    let mut fp = [0.0f32; N_EPOCH_PARAMS];
    fp[1] = params.a;
    fp[2] = params.b;
    fp[3] = two * params.a * params.b;
    fp[4] = two * params.gamma * params.b;
    fp[5] = GRAD_CLIP_VAL as f32;
    fp[6] = GRAD_REP_EPS as f32;
    fp[7] = GRAD_DIST_SQ_THRESHOLD as f32;
    fp[10] = 1.0 - params.beta1;
    fp[11] = 1.0 - params.beta2;

    for epoch in 0..n_epochs {
        // radii and weights before the gradient, so both see the same embedding
        let (dens_arrays, dens_coeff) = match dens.as_ref() {
            Some(d) if d.is_active(epoch, n_epochs) => {
                let (arrays, coeff) = dens_update(&k, &st.embd, &g, &params, d, &s)?;
                (arrays, Some(coeff))
            }
            _ => (DensArrays::dummy(), None),
        };

        let (lr_alpha, epsc) = adam_epoch_scalars(&params, epoch, n_epochs);
        fp[8] = lr_alpha;
        fp[9] = epsc;
        fp[12] = dens_coeff.unwrap_or(0.0);
        let fp_arr = Array::from_f32(&fp, &[N_EPOCH_PARAMS as i32]);

        let next = k.epoch(
            &st,
            &g,
            &dens_arrays,
            dens_coeff.is_some(),
            epoch as u32,
            key,
            adam_neg_per_firing(params.neg_sample_rate),
            &fp_arr,
            &s,
        )?;
        eval_all(&[&next.embd, &next.m, &next.v], true)?;
        eval_all(&[&st.embd], false)?;
        st = next;

        if verbosity.normal_verbosity() && ((epoch + 1) % LOG_EVERY == 0 || epoch + 1 == n_epochs) {
            println!("  Epoch {}/{}", epoch + 1, n_epochs);
        }
    }

    eval_all(&[&st.embd], false)?;
    let out = st.embd.as_f32()?;
    for (new, row) in out.chunks_exact(n_dim).enumerate() {
        let old = order.as_ref().map_or(new, |o| o[new]);
        for (coord, &x) in embd[old].iter_mut().zip(row) {
            *coord = T::from(x).unwrap();
        }
    }
    drop(st);
    drop(g);
    clear_cache()
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic symmetric graph: node `i` links to `i + 1 ..= i + 4`
    /// (mod `n`) with LCG weights in `(0.05, 1]`.
    fn ring_graph(n: usize) -> Vec<Vec<(usize, f32)>> {
        let mut state = 12345u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            0.05 + 0.95 * ((state >> 33) as f32 / (1u64 << 31) as f32)
        };
        let mut g = vec![Vec::new(); n];
        for i in 0..n {
            for off in 1..=4 {
                let j = (i + off) % n;
                let w = next();
                g[i].push((j, w));
                g[j].push((i, w));
            }
        }
        g
    }

    /// Deterministic embedding `[n * 2]` spread over roughly `[-5, 5]`.
    fn spread_embd(n: usize) -> Vec<f32> {
        (0..2 * n)
            .map(|i| ((i as f32 * 0.618_034).fract() - 0.5) * 10.0)
            .collect()
    }

    fn params() -> UmapOptimParams<f32> {
        UmapOptimParams {
            a: 1.5,
            b: 0.9,
            lr: 1.0,
            gamma: 1.0,
            n_epochs: Some(50),
            neg_sample_rate: 5,
            min_dist: 0.1,
            beta1: 0.5,
            beta2: 0.9,
            eps: 1e-7,
        }
    }

    fn dens_setup(n: usize) -> DensState<f32> {
        let r: Vec<f32> = (0..n).map(|i| i as f32 - (n as f32 - 1.0) / 2.0).collect();
        let norm = (r.iter().map(|x| x * x).sum::<f32>() / (n as f32 - 1.0)).sqrt();
        DensState {
            params: DensParams::new(Some(2.0_f32), Some(1.0), Some(0.1)),
            r: r.iter().map(|x| x / norm).collect(),
            mu_sum: vec![2.0_f32; n],
            mu_tot: 2.0 * n as f32,
        }
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let d = (g - w).abs();
            assert!(
                d <= tol * (1.0 + w.abs()),
                "{ctx}: elem {i}: got {g} want {w} (diff {d})"
            );
        }
    }

    /// Host state of one epoch: embedding and moments.
    type HostState = (Vec<f32>, Vec<f32>, Vec<f32>);

    /// Density radii and weights, when the density term ran.
    type DensOut = Option<(Vec<f32>, Vec<f32>)>;

    /// One MLX epoch from the given host state. Also returns the
    /// density radii and weights when `dens` is set.
    fn mlx_epoch(
        csr: &UmapCsrGraph<f32>,
        st: &HostState,
        params: &UmapOptimParams<f32>,
        epoch: usize,
        key: u32,
        dens: Option<&DensState<f32>>,
        window: Option<usize>,
    ) -> (HostState, DensOut) {
        let n = csr.n;
        let s = Stream::default_gpu();
        let mut k = Kernels::new(n, 2);
        if let Some(w) = window {
            k.window = w;
        }
        let total = [2 * n as i32];
        let edges = [csr.n_edges as i32];
        let csr_len = [2 * csr.n_edges as i32];
        let g = GraphArrays {
            node_edge_offsets: Array::from_u32(&csr.node_edge_offsets, &[n as i32 + 1]),
            csr_edge_idx: Array::from_u32(&csr.csr_edge_idx, &csr_len),
            csr_other_node: Array::from_u32(&csr.csr_other_node, &csr_len),
            rates: Array::from_u32(&csr.firing_rates(), &csr_len),
            mu: Array::from_f32(&csr.mu, &edges),
        };
        let state = EpochState {
            embd: Array::from_f32(&st.0, &total),
            m: Array::from_f32(&st.1, &total),
            v: Array::from_f32(&st.2, &total),
        };
        let (dens_arrays, coeff) = match dens {
            Some(d) => {
                let (a, c) = dens_update(&k, &state.embd, &g, params, d, &s).unwrap();
                (a, Some(c))
            }
            None => (DensArrays::dummy(), None),
        };
        let (lr_alpha, epsc) = adam_epoch_scalars(params, epoch, params.epochs(n));
        let fp = [
            0.0,
            params.a,
            params.b,
            2.0 * params.a * params.b,
            2.0 * params.gamma * params.b,
            GRAD_CLIP_VAL as f32,
            GRAD_REP_EPS as f32,
            GRAD_DIST_SQ_THRESHOLD as f32,
            lr_alpha,
            epsc,
            1.0 - params.beta1,
            1.0 - params.beta2,
            coeff.unwrap_or(0.0),
        ];
        let next = k
            .epoch(
                &state,
                &g,
                &dens_arrays,
                coeff.is_some(),
                epoch as u32,
                key,
                adam_neg_per_firing(params.neg_sample_rate),
                &Array::from_f32(&fp, &[N_EPOCH_PARAMS as i32]),
                &s,
            )
            .unwrap();
        eval_all(&[&next.embd, &next.m, &next.v], false).unwrap();
        let dens_out = coeff.map(|_| {
            (
                dens_arrays.re.as_f32().unwrap().to_vec(),
                dens_arrays.weight.as_f32().unwrap().to_vec(),
            )
        });
        (
            (
                next.embd.as_f32().unwrap().to_vec(),
                next.m.as_f32().unwrap().to_vec(),
                next.v.as_f32().unwrap().to_vec(),
            ),
            dens_out,
        )
    }

    /// The same epoch on the host via the shared CPU mirrors.
    fn cpu_epoch(
        csr: &UmapCsrGraph<f32>,
        st: &HostState,
        params: &UmapOptimParams<f32>,
        epoch: usize,
        key: u32,
        dens: Option<&CpuDensRef<f32>>,
    ) -> HostState {
        let n = csr.n;
        let rates = csr.firing_rates();
        let grad = cpu_grad_accum(
            &st.0,
            csr,
            2,
            epoch,
            key,
            params.neg_sample_rate,
            params,
            dens,
        );
        let has_update: Vec<u32> = (0..n)
            .map(|node| {
                let s0 = csr.node_edge_offsets[node] as usize;
                let s1 = csr.node_edge_offsets[node + 1] as usize;
                (epoch >= 1 && (s0..s1).any(|p| fires(rates[p], epoch as u64))) as u32
            })
            .collect();
        let (mut embd, mut m, mut v) = (st.0.clone(), st.1.clone(), st.2.clone());
        cpu_adam_update(
            &grad,
            &has_update,
            &mut m,
            &mut v,
            &mut embd,
            n,
            2,
            params,
            epoch,
            params.epochs(n),
        );
        (embd, m, v)
    }

    /// Non-trivial starting state: spread embedding, non-zero moments.
    fn start_state(csr: &UmapCsrGraph<f32>) -> HostState {
        let n = csr.n;
        let m: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.37).sin() * 0.1).collect();
        let v: Vec<f32> = (0..2 * n)
            .map(|i| 0.01 + (i as f32 * 0.11).cos().abs())
            .collect();
        (spread_embd(n), m, v)
    }

    #[test]
    fn test_mlx_epoch_matches_cpu_reference() {
        // 65 and 70 leave a last SIMD group with fewer nodes than lanes
        for n in [64, 65, 70] {
            let csr = UmapCsrGraph::from_graph(&ring_graph(n)).unwrap();
            let params = params();
            let st = start_state(&csr);
            // epoch 3: the heavier edges fire, the light ones do not
            let (got, _) = mlx_epoch(&csr, &st, &params, 3, 42, None, None);
            let want = cpu_epoch(&csr, &st, &params, 3, 42, None);
            assert_close(&got.0, &want.0, 1e-4, "embd");
            assert_close(&got.1, &want.1, 1e-4, "m");
            assert_close(&got.2, &want.2, 1e-4, "v");
            assert!(got.0 != st.0, "no edge fired, the test proves nothing");
        }
    }

    #[test]
    fn test_mlx_driver_runs_on_three_nodes() {
        let graph = vec![
            vec![(1, 1.0), (2, 1.0)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(0, 1.0), (1, 1.0)],
        ];
        let mut e = vec![vec![0.0f32, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        optimise_embedding_adam_mlx(&mut e, &graph, &params(), None, 42, 0).unwrap();
        assert!(e.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    fn test_mlx_epoch_negative_windows_match_cpu() {
        let csr = UmapCsrGraph::from_graph(&ring_graph(64)).unwrap();
        let params = params();
        let st = start_state(&csr);
        // 7-node windows: every negative goes through a window launch, the
        // last window ragged
        let (got, _) = mlx_epoch(&csr, &st, &params, 3, 42, None, Some(7));
        let want = cpu_epoch(&csr, &st, &params, 3, 42, None);
        assert_close(&got.0, &want.0, 1e-4, "embd");
        assert_close(&got.1, &want.1, 1e-4, "m");
        assert_close(&got.2, &want.2, 1e-4, "v");
    }

    #[test]
    fn test_mlx_epoch_nothing_fires_is_identity() {
        let csr = UmapCsrGraph::from_graph(&ring_graph(32)).unwrap();
        let st = start_state(&csr);
        // nothing fires at epoch 0
        let (got, _) = mlx_epoch(&csr, &st, &params(), 0, 7, None, None);
        assert_eq!(got.0, st.0);
        assert_eq!(got.1, st.1);
        assert_eq!(got.2, st.2);
    }

    #[test]
    fn test_mlx_epoch_with_density_matches_cpu() {
        let csr = UmapCsrGraph::from_graph(&ring_graph(48)).unwrap();
        let params = params();
        let dens = dens_setup(csr.n);
        let st = start_state(&csr);

        let (got, dens_out) = mlx_epoch(&csr, &st, &params, 3, 42, Some(&dens), None);
        let (re_mlx, weight_mlx) = dens_out.unwrap();

        let (re, phi_sum) = cpu_dens_radii(&st.0, &csr, 2, &params);
        assert_close(&re_mlx, &re, 1e-4, "dens radii");
        let (re_mean, re_std, cov) = correlation_stats(&re, &dens.r, dens.params.var_shift);
        let inv_var = 1.0 / (re_std * re_std);
        let weight: Vec<f32> = dens
            .r
            .iter()
            .zip(&re)
            .map(|(&r, &e)| r - cov * (e - re_mean) * inv_var)
            .collect();
        assert_close(&weight_mlx, &weight, 1e-3, "dens weights");
        let cpu_dens = CpuDensRef {
            re,
            phi_sum,
            weight,
            coeff: dens.params.lambda * dens.mu_tot / (re_std * (csr.n - 1) as f32),
        };
        let want = cpu_epoch(&csr, &st, &params, 3, 42, Some(&cpu_dens));
        assert_close(&got.0, &want.0, 1e-3, "embd with density");

        // the density arm must actually change something
        let (plain, _) = mlx_epoch(&csr, &st, &params, 3, 42, None, None);
        let max_diff = got
            .1
            .iter()
            .zip(&plain.1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-6, "density term had no effect ({max_diff})");
    }

    #[test]
    fn test_mlx_driver_deterministic_and_finite() {
        let graph = ring_graph(200);
        let start: Vec<Vec<f32>> = spread_embd(200).chunks(2).map(|c| c.to_vec()).collect();
        let run = || {
            let mut e = start.clone();
            optimise_embedding_adam_mlx(&mut e, &graph, &params(), None, 42, 0).unwrap();
            e
        };
        let (a, b) = (run(), run());
        assert_eq!(a, b, "same seed, different result");
        assert!(a.iter().flatten().all(|x| x.is_finite()));
        assert!(a != start, "optimiser did not move anything");
    }

    #[test]
    fn test_mlx_driver_rejects_empty() {
        let mut e: Vec<Vec<f32>> = vec![];
        let res = optimise_embedding_adam_mlx(&mut e, &[], &params(), None, 0, 0);
        assert!(matches!(res, Err(ManifoldsError::NoData)));
    }
}
