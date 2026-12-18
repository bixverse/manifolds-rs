//! GPU port of the umap-learn 0.6 Adam ([`crate::training::umap_optimiser_v06`]).
//!
//! Large layouts run one fused launch per epoch: each node's thread walks its
//! CSR row on stateless firing rates, draws its negatives from a hashed Weyl
//! sequence, and takes its Adam step into a second buffer. These are the
//! CPU's samples, so a seed gives the CPU's run up to float rounding. The
//! hard-negative projection order is built on the host off a readback, as is
//! the force-ratio adaptation. Small layouts keep the reference's
//! small-layout kernels: stateful clocks, a separate Adam step and a node
//! order shuffled on the host. `f32` only.

#![allow(missing_docs)] // cubecl weirdness

use cubecl::prelude::*;
use cubecl::Device;
use cubecl_utils_rs::prelude::*;
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};

use crate::prelude::*;
use crate::training::umap_csr::{check_graph_size, negative_hash_key, UmapCsrGraph};
use crate::training::umap_optimiser_gpu::{hash32_gpu, mul_hi, sync_client, umap_workgroup_size};
use crate::training::umap_optimiser_v06::*;
use crate::training::umap_optimisers::{SplitPowLut, UmapOptimParams};

///////////////
// Constants //
///////////////

/// Bits per limb in [`v06_mulmod`]. Both factors sit below the modulus, so
/// with a modulus under `2^(2 * V06_MULMOD_LIMB)` every partial product fits
/// in a `u32`.
const V06_MULMOD_LIMB: u32 = 10;

// The hash modulus is the node count of a small layout, so the limb split
// above cannot overflow.
const _: () = assert!(V06_SMALL_LAYOUT_MAX < 1 << (2 * V06_MULMOD_LIMB));

//////////////////
// Device state //
//////////////////

/// Device-resident state of one 0.6 Adam run.
struct V06GpuState {
    /// Embedding `[n * n_dim]`
    embd: GpuTensor<f32>,
    /// First Adam moment `[n * n_dim]`
    m: GpuTensor<f32>,
    /// Second Adam moment `[n * n_dim]`
    v: GpuTensor<f32>,
    /// Gradient scratch `[n * n_dim]`, overwritten every epoch
    grad: GpuTensor<f32>,
    /// CSR row pointers `[n + 1]`
    offsets: GpuTensor<u32>,
    /// Edge index per CSR entry `[n_entries]`
    edge_idx: GpuTensor<u32>,
    /// Other endpoint per CSR entry `[n_entries]`
    other: GpuTensor<u32>,
    /// Sampling period per edge `[n_edges]`
    epochs_per_sample: GpuTensor<f32>,
    /// Negative-sampling period per edge `[n_edges]`
    epochs_per_neg: GpuTensor<f32>,
    /// Next sample epoch per CSR entry `[n_entries]`
    next_sample: GpuTensor<f32>,
    /// Negatives drawn up to this epoch, per CSR entry `[n_entries]`
    next_neg: GpuTensor<f32>,
    /// Workgroup size of every launch
    wg: u32,
    /// One unit per node
    cubes_node: CubeCount,
    /// One unit per embedding coordinate
    cubes_elem: CubeCount,
}

impl V06GpuState {
    /// Upload the embedding and graph.
    ///
    /// ### Params
    ///
    /// * `embd` - Flat row-major embedding `[n * n_dim]`
    /// * `n_dim` - Embedding dimension
    /// * `csr` - Graph in CSR form
    /// * `neg_period_scale` - `V06_NEG_PERIOD_SCALE / neg_sample_rate`
    /// * `client` - CubeCL client
    ///
    /// ### Returns
    ///
    /// The state, or the allocation or grid error.
    fn upload(
        embd: &[f32],
        n_dim: usize,
        csr: &UmapCsrGraph<f32>,
        neg_period_scale: f32,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let n = csr.n;
        let n_entries = csr.csr_edge_idx.len();
        let limits = GpuLimits::from_client(client);
        let wg = umap_workgroup_size(&limits);
        let plan = |kernel: &'static str, total: usize| -> Result<CubeCount, ManifoldsError> {
            let (gx, gy) = grid_2d((total as u32).div_ceil(wg), &limits)?;
            Ok(checked_cube_count(kernel, gx, gy, 1, &limits)?)
        };

        let epochs_per_neg: Vec<f32> = csr
            .epochs_per_sample
            .iter()
            .map(|&e| e * neg_period_scale)
            .collect();
        let next_sample: Vec<f32> = csr
            .csr_edge_idx
            .iter()
            .map(|&e| csr.epochs_per_sample[e as usize])
            .collect();
        let next_neg: Vec<f32> = csr
            .csr_edge_idx
            .iter()
            .map(|&e| epochs_per_neg[e as usize])
            .collect();
        let zeros = vec![0.0f32; n * n_dim];

        Ok(Self {
            embd: GpuTensor::from_slice(embd, vec![n * n_dim], client)?,
            m: GpuTensor::from_slice(&zeros, vec![n * n_dim], client)?,
            v: GpuTensor::from_slice(&zeros, vec![n * n_dim], client)?,
            grad: GpuTensor::from_slice(&zeros, vec![n * n_dim], client)?,
            offsets: GpuTensor::from_slice(&csr.node_edge_offsets, vec![n + 1], client)?,
            edge_idx: GpuTensor::from_slice(&csr.csr_edge_idx, vec![n_entries], client)?,
            other: GpuTensor::from_slice(&csr.csr_other_node, vec![n_entries], client)?,
            epochs_per_sample: GpuTensor::from_slice(
                &csr.epochs_per_sample,
                vec![csr.n_edges],
                client,
            )?,
            epochs_per_neg: GpuTensor::from_slice(&epochs_per_neg, vec![csr.n_edges], client)?,
            next_sample: GpuTensor::from_slice(&next_sample, vec![n_entries], client)?,
            next_neg: GpuTensor::from_slice(&next_neg, vec![n_entries], client)?,
            wg,
            cubes_node: plan("v06_grad_accum", n)?,
            cubes_elem: plan("v06_adam_update", n * n_dim)?,
        })
    }
}

/////////////
// Kernels //
/////////////

/// `(a * b) mod m` without overflowing `u32`, for `a, b < m < 2^20`.
///
/// ### Params
///
/// * `a`, `b` - Factors, both below `m`
/// * `m` - Modulus
///
/// ### Returns
///
/// The product modulo `m`.
#[cube]
fn v06_mulmod(a: u32, b: u32, m: u32) -> u32 {
    let mask = (1u32 << V06_MULMOD_LIMB) - 1u32;
    let hi = (a * (b >> V06_MULMOD_LIMB)) % m;
    ((hi << V06_MULMOD_LIMB) + a * (b & mask)) % m
}

/// Gradient accumulation of the 0.6 Adam. One thread per node.
///
/// Walks the node's CSR row. Every entry whose clock has come due pulls the
/// node towards its neighbour and draws its due negatives,
/// `order[(win_start + (p * (epoch + q + 1)) mod modulus) mod n]` for CSR
/// position `p` and draw `q`, each repelling with the tanh soft clip. The
/// thread owns its row's clocks, so it advances them in place. Writes the
/// node's gradient in full.
///
/// ### Params
///
/// * `embd` - Embedding `[n * n_dim]`
/// * `offsets` - CSR row pointers `[n + 1]`
/// * `edge_idx` - Edge index per CSR entry
/// * `other` - Other endpoint per CSR entry
/// * `epochs_per_sample` - Sampling period per edge
/// * `epochs_per_neg` - Negative period per edge
/// * `next_sample` - Next sample epoch per CSR entry, advanced in place
/// * `next_neg` - Negative clock per CSR entry, advanced in place
/// * `order` - Negative order `[n]`
/// * `ranks` - Rank of each node in `order` `[n]`; read only when `windowed`
/// * `grad` - Gradient output `[n * n_dim]`
/// * `n` - Number of nodes
/// * `epoch` - Current epoch
/// * `epoch_f` - Current epoch as a float
/// * `a`, `b` - Curve parameters
/// * `attr_coeff` - `attr_scale * 2 * a * b`
/// * `two_gamma_b` - `2 * gamma * b`
/// * `gamma` - Repulsion strength
/// * `clip` - `min(gamma, V06_REP_CLIP_MAX)`
/// * `rep_eps` - Additive epsilon on the repulsive squared distance
/// * `neg_scale` - Hard-negative repulsion scale
/// * `range` - Hard-negative window
/// * `modulus` - Hash modulus, the window or `n`
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimension; comptime, loops over it unroll
/// * `windowed` - Whether negatives come from a window around the node's rank;
///   comptime
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> node
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn v06_grad_accum<F: Float + CubeElement + LaunchArg>(
    embd: &Tensor<F>,
    offsets: &Tensor<u32>,
    edge_idx: &Tensor<u32>,
    other: &Tensor<u32>,
    epochs_per_sample: &Tensor<F>,
    epochs_per_neg: &Tensor<F>,
    next_sample: &mut Tensor<F>,
    next_neg: &mut Tensor<F>,
    order: &Tensor<u32>,
    ranks: &Tensor<u32>,
    grad: &mut Tensor<F>,
    n: u32,
    epoch: u32,
    epoch_f: F,
    a: F,
    b: F,
    attr_coeff: F,
    two_gamma_b: F,
    gamma: F,
    clip: F,
    rep_eps: F,
    neg_scale: F,
    range: u32,
    modulus: u32,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
    #[comptime] windowed: bool,
) {
    let node = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if node >= n {
        terminate!();
    }
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let base_self = node * n_dim_ct;

    let mut cur = Array::<F>::new(n_dim_ct as usize);
    let mut g = Array::<F>::new(n_dim_ct as usize);
    #[unroll]
    for d in 0..n_dim_ct {
        cur[d as usize] = embd[(base_self + d) as usize];
        g[d as usize] = zero;
    }

    let mut win_start = 0u32;
    if windowed {
        let center = ranks[node as usize];
        let half = range / 2u32;
        if center > half {
            win_start = center - half;
        }
        if win_start + range > n {
            win_start = n - range;
        }
    }

    let start = offsets[node as usize];
    let end = offsets[(node + 1u32) as usize];
    let mut p = start;
    while p < end {
        let ns = next_sample[p as usize];
        if ns <= epoch_f {
            let e = edge_idx[p as usize];
            let base_j = other[p as usize] * n_dim_ct;

            let mut dsq = zero;
            #[unroll]
            for d in 0..n_dim_ct {
                let diff = cur[d as usize] - embd[(base_j + d) as usize];
                dsq += diff * diff;
            }
            if dsq > zero {
                let dsq_b = F::powf(dsq, b);
                let coeff = -attr_coeff * dsq_b / (dsq * (a * dsq_b + one));
                #[unroll]
                for d in 0..n_dim_ct {
                    g[d as usize] += coeff * (cur[d as usize] - embd[(base_j + d) as usize]);
                }
            }
            next_sample[p as usize] = ns + epochs_per_sample[e as usize];

            let epn = epochs_per_neg[e as usize];
            let nn = next_neg[p as usize];
            let n_neg_f = F::floor((epoch_f - nn) / epn);
            let mut n_neg = 0u32;
            if n_neg_f > zero {
                n_neg = u32::cast_from(n_neg_f);
            }
            let p_mod = p % modulus;
            let mut q = 0u32;
            while q < n_neg {
                let hash = v06_mulmod(p_mod, (epoch + q + 1u32) % modulus, modulus);
                let base_k = order[((win_start + hash) % n) as usize] * n_dim_ct;
                let mut dsq_k = zero;
                #[unroll]
                for d in 0..n_dim_ct {
                    let diff = cur[d as usize] - embd[(base_k + d) as usize];
                    dsq_k += diff * diff;
                }
                if dsq_k > zero {
                    let coeff = two_gamma_b / ((rep_eps + dsq_k) * (a * F::powf(dsq_k, b) + one));
                    if coeff > zero {
                        let norm = coeff * F::sqrt(dsq_k);
                        let c = neg_scale * coeff * clip * F::tanh(norm / gamma) / norm;
                        #[unroll]
                        for d in 0..n_dim_ct {
                            g[d as usize] += c * (cur[d as usize] - embd[(base_k + d) as usize]);
                        }
                    }
                }
                q += 1u32;
            }
            next_neg[p as usize] = nn + F::cast_from(n_neg) * epn;
        }
        p += 1u32;
    }

    #[unroll]
    for d in 0..n_dim_ct {
        grad[(base_self + d) as usize] = g[d as usize];
    }
}

/// Adam step of the 0.6 optimiser. One thread per coordinate; coordinates
/// with a zero gradient keep their moments and position, as the reference.
///
/// ### Params
///
/// * `grad` - Gradients `[n * n_dim]`
/// * `m`, `v` - Adam moments, updated in place
/// * `embd` - Embedding, updated in place
/// * `n_total` - `n * n_dim`
/// * `step` - `alpha / (1 - beta1^t)`
/// * `inv_bc2` - `1 / (1 - beta2^t)`
/// * `beta1`, `beta2` - Moment decays
/// * `eps` - Denominator epsilon
/// * `wg_size` - Workgroup size; comptime
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` ->
///   coordinate
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn v06_adam_update<F: Float + CubeElement + LaunchArg>(
    grad: &Tensor<F>,
    m: &mut Tensor<F>,
    v: &mut Tensor<F>,
    embd: &mut Tensor<F>,
    n_total: u32,
    step: F,
    inv_bc2: F,
    beta1: F,
    beta2: F,
    eps: F,
    #[comptime] wg_size: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if i >= n_total {
        terminate!();
    }
    let g = grad[i as usize];
    if g != F::new(0.0_f32) {
        let one = F::new(1.0_f32);
        let mi = beta1 * m[i as usize] + (one - beta1) * g;
        let vi = beta2 * v[i as usize] + (one - beta2) * g * g;
        m[i as usize] = mi;
        v[i as usize] = vi;
        embd[i as usize] += step * mi / (F::sqrt(vi * inv_bc2) + eps);
    }
}

/// Negatives an edge draws at its `k`th firing,
/// `floor(k num / den) - floor((k - 1) num / den)`, one fewer at the first.
///
/// ### Params
///
/// * `epoch` - Current epoch
/// * `rate` - Fixed-point firing rate of the edge
/// * `lo` - `epoch * rate`, wrapping
/// * `neg_num`, `neg_den` - Negatives per firing as a fraction
///
/// ### Returns
///
/// The negative count.
#[cube]
fn v06_negatives_at_firing(epoch: u32, rate: u32, lo: u32, neg_num: u32, neg_den: u32) -> u32 {
    let k = (mul_hi(epoch, rate) << 1u32) | (lo >> 31u32);
    let mut count = k * neg_num / neg_den - (k - 1u32) * neg_num / neg_den;
    if k == 1u32 && count > 0u32 {
        count -= 1u32;
    }
    count
}

/// Copy the embedding into projection order, `embd_rank[t] = embd[order[t]]`,
/// so the hard negatives of `v06_layout_epoch` gather from a contiguous
/// window instead of from nodes scattered over the whole embedding.
///
/// ### Params
///
/// * `embd` - Embedding `[n * n_dim]`
/// * `order` - Projection order `[n]`
/// * `embd_rank` - Output `[n * n_dim]`
/// * `n` - Number of nodes
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimension; comptime
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> rank
#[cube(launch_unchecked)]
fn v06_rank_gather<F: Float + CubeElement + LaunchArg>(
    embd: &Tensor<F>,
    order: &Tensor<u32>,
    embd_rank: &mut Tensor<F>,
    n: u32,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
) {
    let t = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if t >= n {
        terminate!();
    }
    let node = order[t as usize];
    #[unroll]
    for d in 0..n_dim_ct {
        embd_rank[(t * n_dim_ct + d) as usize] = embd[(node * n_dim_ct + d) as usize];
    }
}

/// One epoch of the 0.6 Adam on a large layout: gradient and Adam step fused,
/// one thread per node. Same samples as the CPU's
/// [`crate::training::umap_csr::SampleSource::resolve`]: an edge fires when
/// the fractional part of `epoch * rate` drops below `rate`, firing `k` draws
/// `floor(k num / den) - floor((k - 1) num / den)` negatives (one fewer at
/// the first), and the negatives are a Weyl sequence from
/// [`weyl_start`], each the `x / 2^32` quantile of the node's window.
/// Writes the new position to `embd_next`, since other threads still read
/// the old one.
///
/// ### Params
///
/// * `embd` - Embedding `[n * n_dim]`, read only
/// * `embd_next` - New embedding `[n * n_dim]`, written in full
/// * `m`, `v` - Adam moments, updated in place
/// * `offsets` - CSR row pointers `[n + 1]`
/// * `other` - Other endpoint per CSR entry
/// * `rates` - Fixed-point firing rate per CSR entry
/// * `order` - Projection order `[n]`; read only when `windowed`
/// * `embd_rank` - Embedding in projection order `[n * n_dim]`
///   (`v06_rank_gather`); read only when `windowed`
/// * `n` - Number of nodes
/// * `epoch` - Current epoch
/// * `key` - Negative-sample hash key
/// * `neg_num`, `neg_den` - Negatives per firing as a fraction
/// * `range` - Hard-negative window
/// * `a`, `b` - Curve parameters
/// * `two_a_b` - `2 * a * b`
/// * `rep_num` - `scale * 2 * gamma * b`, the numerator of the repulsion
/// * `gamma` - Repulsion strength
/// * `clip` - `min(gamma, V06_REP_CLIP_MAX)`
/// * `rep_eps` - Additive epsilon on the repulsive squared distance
/// * `step` - `alpha / (1 - beta1^t)`
/// * `inv_bc2` - `1 / (1 - beta2^t)`
/// * `beta1`, `beta2` - Moment decays
/// * `adam_eps` - Denominator epsilon
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimension; comptime, loops over it unroll
/// * `windowed` - Whether negatives come from a window of the projection
///   order; comptime
/// * `plane_rows` - Walk the CSR one row per plane, lanes striding the row's
///   entries, so the CSR reads coalesce; comptime. Needs a fixed plane size
///   dividing `wg_size`
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> rank
///   `t`, node `order[t]` when `windowed`, else node `t`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn v06_layout_epoch<F: Float + CubeElement + LaunchArg>(
    embd: &Tensor<F>,
    embd_next: &mut Tensor<F>,
    m: &mut Tensor<F>,
    v: &mut Tensor<F>,
    offsets: &Tensor<u32>,
    other: &Tensor<u32>,
    rates: &Tensor<u32>,
    order: &Tensor<u32>,
    embd_rank: &Tensor<F>,
    n: u32,
    epoch: u32,
    key: u32,
    neg_num: u32,
    neg_den: u32,
    range: u32,
    a: F,
    b: F,
    two_a_b: F,
    rep_num: F,
    gamma: F,
    clip: F,
    rep_eps: F,
    step: F,
    inv_bc2: F,
    beta1: F,
    beta2: F,
    adam_eps: F,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
    #[comptime] windowed: bool,
    #[comptime] plane_rows: bool,
) {
    // windowed, thread t takes the node of rank t, so a cube's hard-negative
    // windows overlap and their gathers from `embd_rank` share the cache
    let t = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut node = t;
    let mut cur = Array::<F>::new(n_dim_ct as usize);
    let mut g = Array::<F>::new(n_dim_ct as usize);
    #[unroll]
    for d in 0..n_dim_ct {
        cur[d as usize] = zero;
        g[d as usize] = zero;
    }
    if t < n {
        if windowed {
            node = order[t as usize];
            #[unroll]
            for d in 0..n_dim_ct {
                cur[d as usize] = embd_rank[(t * n_dim_ct + d) as usize];
            }
        } else {
            #[unroll]
            for d in 0..n_dim_ct {
                cur[d as usize] = embd[(node * n_dim_ct + d) as usize];
            }
        }
    }
    let base_self = node * n_dim_ct;

    let mut total = 0u32;
    if plane_rows {
        // one row at a time per plane: the lanes stride the row's entries so
        // the CSR reads are coalesced, and lane r keeps row r
        if epoch >= 1u32 {
            let lane = UNIT_POS_PLANE;
            let t0 = t - lane;
            let mut rs = Array::<F>::new(n_dim_ct as usize);
            let mut acc = Array::<F>::new(n_dim_ct as usize);
            let mut po = Array::<F>::new(n_dim_ct as usize);
            for r in 0..PLANE_DIM {
                if t0 + r >= n {
                    break;
                }
                let row = plane_shuffle(node, r);
                #[unroll]
                for d in 0..n_dim_ct {
                    rs[d as usize] = plane_shuffle(cur[d as usize], r);
                    acc[d as usize] = zero;
                }
                let mut cnt = 0u32;
                let row_end = offsets[(row + 1u32) as usize];
                let mut p = offsets[row as usize] + lane;
                while p < row_end {
                    let rate = rates[p as usize];
                    let lo = epoch * rate;
                    if (lo & 0x7fff_ffffu32) < rate {
                        let base_j = other[p as usize] * n_dim_ct;
                        let mut dsq = zero;
                        #[unroll]
                        for d in 0..n_dim_ct {
                            po[d as usize] = embd[(base_j + d) as usize];
                            let diff = rs[d as usize] - po[d as usize];
                            dsq += diff * diff;
                        }
                        if dsq > zero {
                            let dsq_b = F::powf(dsq, b);
                            let coeff = -two_a_b * dsq_b / (dsq * (a * dsq_b + one));
                            #[unroll]
                            for d in 0..n_dim_ct {
                                acc[d as usize] += coeff * (rs[d as usize] - po[d as usize]);
                            }
                        }
                        cnt += v06_negatives_at_firing(epoch, rate, lo, neg_num, neg_den);
                    }
                    p += PLANE_DIM;
                }
                let row_total = plane_sum(cnt);
                #[unroll]
                for d in 0..n_dim_ct {
                    let gd = plane_sum(acc[d as usize]);
                    if lane == r {
                        g[d as usize] = gd;
                    }
                }
                if lane == r {
                    total = row_total;
                }
            }
        }
    } else if epoch >= 1u32 && t < n {
        {
            let start = offsets[node as usize];
            let end = offsets[(node + 1u32) as usize];
            let mut p = start;
            while p < end {
                let rate = rates[p as usize];
                let lo = epoch * rate;
                if (lo & 0x7fff_ffffu32) < rate {
                    let base_j = other[p as usize] * n_dim_ct;
                    let mut dsq = zero;
                    #[unroll]
                    for d in 0..n_dim_ct {
                        let diff = cur[d as usize] - embd[(base_j + d) as usize];
                        dsq += diff * diff;
                    }
                    if dsq > zero {
                        let dsq_b = F::powf(dsq, b);
                        let coeff = -two_a_b * dsq_b / (dsq * (a * dsq_b + one));
                        #[unroll]
                        for d in 0..n_dim_ct {
                            g[d as usize] +=
                                coeff * (cur[d as usize] - embd[(base_j + d) as usize]);
                        }
                    }
                    total += v06_negatives_at_firing(epoch, rate, lo, neg_num, neg_den);
                }
                p += 1u32;
            }
        }
    }

    // nodes past `n` leave here, after the plane walk that needs them. A
    // `terminate!` inside a comptime branch did not stop the thread
    if t >= n {
        terminate!();
    }

    let mut win_start = 0u32;
    let mut span = n;
    if windowed {
        // centred on the node's rank t, clamped into [0, n - range]
        let half = range / 2u32;
        win_start = u32::min(u32::max(t, half) - half, n - range);
        span = range;
    }
    let mut x = hash32_gpu(hash32_gpu(key ^ node) ^ epoch);
    let mut q = 0u32;
    let mut pk = Array::<F>::new(n_dim_ct as usize);
    while q < total {
        x += 0x9e37_79b9u32;
        // windowed, `k` is a rank and `embd_rank[k]` the embedding of `order[k]`
        let k = win_start + mul_hi(x, span);
        let base_k = k * n_dim_ct;
        let mut dsq = zero;
        #[unroll]
        for d in 0..n_dim_ct {
            if windowed {
                pk[d as usize] = embd_rank[(base_k + d) as usize];
            } else {
                pk[d as usize] = embd[(base_k + d) as usize];
            }
            let diff = cur[d as usize] - pk[d as usize];
            dsq += diff * diff;
        }
        // rep_num = 0 (gamma = 0) would give 0 * tanh(0 / 0)
        if dsq > zero && rep_num > zero {
            let c = rep_num / ((rep_eps + dsq) * (a * F::powf(dsq, b) + one));
            let r = F::sqrt(dsq);
            let coeff = clip * F::tanh(c * r / gamma) / r;
            #[unroll]
            for d in 0..n_dim_ct {
                g[d as usize] += coeff * (cur[d as usize] - pk[d as usize]);
            }
        }
        q += 1u32;
    }

    #[unroll]
    for d in 0..n_dim_ct {
        let i = (base_self + d) as usize;
        let gd = g[d as usize];
        if gd != zero {
            let mi = beta1 * m[i] + (one - beta1) * gd;
            let vi = beta2 * v[i] + (one - beta2) * gd * gd;
            m[i] = mi;
            v[i] = vi;
            embd_next[i] = cur[d as usize] + step * mi / (F::sqrt(vi * inv_bc2) + adam_eps);
        } else {
            embd_next[i] = cur[d as usize];
        }
    }
}

//////////
// Main //
//////////

/// Run the 0.6 Adam layout on the GPU.
///
/// Layouts above [`V06_SMALL_LAYOUT_MAX`] nodes take
/// [`optimise_layout_v06_gpu_large`]. Smaller ones run the small-layout
/// kernels here: stateful edge clocks and negatives hashed into a node order
/// shuffled or re-projected on the host every epoch, as the CPU's
/// small-layout path. A seed draws the same orders as the CPU run; results
/// differ only in float rounding.
///
/// ### Params
///
/// * `embd` - Flat row-major embedding `[n * n_dim]`, modified in place
/// * `n_dim` - Embedding dimension
/// * `csr` - Graph in CSR form
/// * `cfg` - Layout configuration
/// * `device` - CubeCL device
/// * `seed` - Seed for node orders, projections and the scale adaptation
/// * `verbose` - `0` silent, `1` or `2` print the epoch every 50 epochs
///
/// ### Returns
///
/// `Ok(())`, `ManifoldsError::GraphSizeMismatch` if the graph and the
/// embedding disagree, or a device error.
fn optimise_layout_v06_gpu(
    embd: &mut [f32],
    n_dim: usize,
    csr: &UmapCsrGraph<f32>,
    cfg: &V06Config<f32>,
    device: Device,
    seed: u64,
    verbose: usize,
) -> Result<(), ManifoldsError> {
    let verbosity = parse_verbosity_level(verbose);
    let n = csr.n;
    if embd.len() != n * n_dim {
        return Err(ManifoldsError::GraphSizeMismatch {
            n_graph: n,
            n_embd: embd.len() / n_dim.max(1),
        });
    }

    if n > V06_SMALL_LAYOUT_MAX {
        return optimise_layout_v06_gpu_large(embd, n_dim, csr, cfg, device, seed, verbose);
    }
    let hard_negatives = cfg.neg_selection_range < n;

    let client = device.client();
    let neg_period_scale = neg_period_scale(cfg.neg_sample_rate) as f32;
    let state = V06GpuState::upload(embd, n_dim, csr, neg_period_scale, &client)?;
    let wg = state.wg;

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut order_gpu = GpuTensor::from_slice(&order, vec![n], &client)?;
    let ranks_gpu = GpuTensor::from_slice(&[0u32], vec![1], &client)?;

    let alphas = alpha_schedule(cfg.n_epochs, cfg.lr as f64, cfg.good_init);
    let (beta1, beta2) = (V06_BETA1 as f32, V06_BETA2 as f32);
    let two_gamma_b = 2.0 * cfg.gamma * cfg.b;
    let clip = cfg.gamma.min(V06_REP_CLIP_MAX as f32);
    let attr_scale = V06_SMALL_ATTRACTION_SCALE as f32;

    for epoch in 0..cfg.n_epochs {
        unsafe {
            v06_grad_accum::launch_unchecked::<f32>(
                &client,
                state.cubes_node.clone(),
                CubeDim::new_1d(wg),
                state.embd.into_tensor_arg(),
                state.offsets.into_tensor_arg(),
                state.edge_idx.into_tensor_arg(),
                state.other.into_tensor_arg(),
                state.epochs_per_sample.into_tensor_arg(),
                state.epochs_per_neg.into_tensor_arg(),
                state.next_sample.into_tensor_arg(),
                state.next_neg.into_tensor_arg(),
                order_gpu.into_tensor_arg(),
                ranks_gpu.into_tensor_arg(),
                state.grad.into_tensor_arg(),
                n as u32,
                epoch as u32,
                epoch as f32,
                cfg.a,
                cfg.b,
                attr_scale * 2.0 * cfg.a * cfg.b,
                two_gamma_b,
                cfg.gamma,
                clip,
                V06_REP_EPS as f32,
                1.0,
                n as u32,
                n as u32,
                wg,
                n_dim as u32,
                false,
            );
        }

        let t = (epoch + 1) as i32;
        let bc1 = 1.0 - V06_BETA1.powi(t);
        let bc2 = 1.0 - V06_BETA2.powi(t);
        unsafe {
            v06_adam_update::launch_unchecked::<f32>(
                &client,
                state.cubes_elem.clone(),
                CubeDim::new_1d(wg),
                state.grad.into_tensor_arg(),
                state.m.into_tensor_arg(),
                state.v.into_tensor_arg(),
                state.embd.into_tensor_arg(),
                (n * n_dim) as u32,
                (alphas[epoch] / bc1) as f32,
                (1.0 / bc2) as f32,
                beta1,
                beta2,
                V06_ADAM_EPS as f32,
                wg,
            );
        }

        if hard_negatives {
            embd.copy_from_slice(&state.embd.clone().read(&client)?);
            (order, _) = projection_order(embd, n_dim, &mut rng);
        } else {
            order.shuffle(&mut rng);
        }
        order_gpu = GpuTensor::from_slice(&order, vec![n], &client)?;

        if verbosity.normal_verbosity() && ((epoch + 1) % 50 == 0 || epoch + 1 == cfg.n_epochs) {
            // launches are async; sync so the print tracks the device
            sync_client(&client)?;
            println!("  Epoch {}/{}", epoch + 1, cfg.n_epochs);
        }
    }

    embd.copy_from_slice(&state.embd.read(&client)?);
    Ok(())
}

/// The 0.6 Adam on the GPU for a layout above [`V06_SMALL_LAYOUT_MAX`]
/// nodes: one fused launch per epoch ([`v06_layout_epoch`]) on stateless
/// firing rates, with the hard-negative projection order built on the host
/// off a readback, as the CPU's [`optimise_layout_v06`] does. Draws the same
/// samples as the CPU run; differs only in float rounding (device `powf` and
/// `tanh` against the CPU's radial tables).
///
/// ### Params
///
/// * `embd` - Flat row-major embedding `[n * n_dim]`, modified in place
/// * `n_dim` - Embedding dimension
/// * `csr` - Graph in CSR form
/// * `cfg` - Layout configuration
/// * `device` - CubeCL device
/// * `seed` - Seed for projections, negatives and the scale adaptation
/// * `verbose` - `0` silent, `1` or `2` print the epoch every 50 epochs
///
/// ### Returns
///
/// `Ok(())` or a device error.
fn optimise_layout_v06_gpu_large(
    embd: &mut [f32],
    n_dim: usize,
    csr: &UmapCsrGraph<f32>,
    cfg: &V06Config<f32>,
    device: Device,
    seed: u64,
    verbose: usize,
) -> Result<(), ManifoldsError> {
    let verbosity = parse_verbosity_level(verbose);
    let n = csr.n;
    let windowed = cfg.neg_selection_range < n;
    let range = n.min(V06_MIN_NEG_SELECTION_RANGE.max(cfg.neg_selection_range));
    let mut neg_scale = HardNegScale::new(cfg.neg_selection_range, n);
    let lut = SplitPowLut::new(cfg.b);

    let client = device.client();
    let limits = GpuLimits::from_client(&client);
    let wg = umap_workgroup_size(&limits);
    let (gx, gy) = grid_2d((n as u32).div_ceil(wg), &limits)?;
    let cubes = checked_cube_count("v06_layout_epoch", gx, gy, 1, &limits)?;

    let total = n * n_dim;
    let zeros = vec![0.0f32; total];
    let n_entries = csr.csr_other_node.len();
    let mut cur = GpuTensor::from_slice(embd, vec![total], &client)?;
    let mut nxt = GpuTensor::from_slice(&zeros, vec![total], &client)?;
    let m = GpuTensor::from_slice(&zeros, vec![total], &client)?;
    let v = GpuTensor::from_slice(&zeros, vec![total], &client)?;
    let offsets = GpuTensor::from_slice(&csr.node_edge_offsets, vec![n + 1], &client)?;
    let other = GpuTensor::from_slice(&csr.csr_other_node, vec![n_entries], &client)?;
    let rates = GpuTensor::from_slice(&csr.firing_rates(), vec![n_entries], &client)?;
    let key = negative_hash_key(seed);

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut adapt_rng = SmallRng::seed_from_u64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let mut order = if windowed {
        projection_order(embd, n_dim, &mut rng).0
    } else {
        vec![0u32]
    };
    let mut order_gpu = GpuTensor::from_slice(&order, vec![order.len()], &client)?;
    let embd_rank_len = if windowed { total } else { 1 };
    let embd_rank =
        GpuTensor::from_slice(&vec![0.0f32; embd_rank_len], vec![embd_rank_len], &client)?;
    let plane_rows = plane_partitions(wg, &limits).is_some();

    let (neg_num, neg_den) = neg_per_firing(cfg.neg_sample_rate);
    let alphas = alpha_schedule(cfg.n_epochs, cfg.lr as f64, cfg.good_init);
    let clip = cfg.gamma.min(V06_REP_CLIP_MAX as f32);

    for epoch in 0..cfg.n_epochs {
        if windowed && HardNegScale::due(epoch, cfg.n_epochs) {
            neg_scale.update(negative_force_ratio(
                embd,
                n_dim,
                &order,
                cfg.neg_selection_range.max(1),
                cfg,
                &lut,
                &mut adapt_rng,
            ));
        }
        let t = (epoch + 1) as i32;
        let bc1 = 1.0 - V06_BETA1.powi(t);
        let bc2 = 1.0 - V06_BETA2.powi(t);
        if windowed {
            unsafe {
                v06_rank_gather::launch_unchecked::<f32>(
                    &client,
                    cubes.clone(),
                    CubeDim::new_1d(wg),
                    cur.into_tensor_arg(),
                    order_gpu.into_tensor_arg(),
                    embd_rank.into_tensor_arg(),
                    n as u32,
                    wg,
                    n_dim as u32,
                );
            }
        }
        unsafe {
            v06_layout_epoch::launch_unchecked::<f32>(
                &client,
                cubes.clone(),
                CubeDim::new_1d(wg),
                cur.into_tensor_arg(),
                nxt.into_tensor_arg(),
                m.into_tensor_arg(),
                v.into_tensor_arg(),
                offsets.into_tensor_arg(),
                other.into_tensor_arg(),
                rates.into_tensor_arg(),
                order_gpu.into_tensor_arg(),
                embd_rank.into_tensor_arg(),
                n as u32,
                epoch as u32,
                key,
                neg_num,
                neg_den,
                range as u32,
                cfg.a,
                cfg.b,
                2.0 * cfg.a * cfg.b,
                (neg_scale.scale * 2.0 * cfg.gamma as f64 * cfg.b as f64) as f32,
                cfg.gamma,
                clip,
                V06_REP_EPS as f32,
                (alphas[epoch] / bc1) as f32,
                (1.0 / bc2) as f32,
                V06_BETA1 as f32,
                V06_BETA2 as f32,
                V06_ADAM_EPS as f32,
                wg,
                n_dim as u32,
                windowed,
                plane_rows,
            );
        }
        std::mem::swap(&mut cur, &mut nxt);

        if windowed {
            embd.copy_from_slice(&cur.clone().read(&client)?);
            order = projection_order(embd, n_dim, &mut rng).0;
            order_gpu = GpuTensor::from_slice(&order, vec![n], &client)?;
        }
        if verbosity.normal_verbosity() && ((epoch + 1) % 50 == 0 || epoch + 1 == cfg.n_epochs) {
            // launches are async; sync so the print tracks the device
            sync_client(&client)?;
            println!("  Epoch {}/{}", epoch + 1, cfg.n_epochs);
        }
    }

    embd.copy_from_slice(&cur.read(&client)?);
    Ok(())
}

/// Optimise a UMAP embedding with the umap-learn 0.6 Adam on the GPU.
///
/// Puts the initialisation at its force-balance scale on the host
/// (`rescale_balance`), then runs the layout on the device. `beta1`, `beta2`
/// and `eps` in `params` are ignored; the 0.6 constants are fixed.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][n_dim]`, modified in place
/// * `graph` - Symmetric adjacency list, rows sorted by column. Each entry
///   is its own edge, so a weight that differs between `(i, j)` and `(j, i)`
///   applies as given in each direction.
/// * `params` - Curve, learning rate, repulsion, epochs and negative rate
/// * `good_init` - Use the short warm-up meant for a good initialisation
/// * `device` - CubeCL device
/// * `seed` - Random seed
/// * `verbose` - `0` silent, `1` or `2` print the epoch every 50 epochs
///
/// ### Returns
///
/// `Ok(())`, the graph construction error or a device error.
pub fn optimise_embedding_adam_v06_gpu(
    embd: &mut [Vec<f32>],
    graph: &[Vec<(usize, f32)>],
    params: &UmapOptimParams<f32>,
    good_init: bool,
    device: Device,
    seed: u64,
    verbose: usize,
) -> Result<(), ManifoldsError> {
    let n = embd.len();
    if n == 0 {
        return Err(ManifoldsError::NoData);
    }
    check_graph_size(graph.len(), n)?;
    let n_dim = embd[0].len();
    let mut flat: Vec<f32> = embd.iter().flatten().copied().collect();
    let csr = UmapCsrGraph::from_entry_rows(n, |i| graph[i].iter().copied())?;
    let cfg = V06Config {
        a: params.a,
        b: params.b,
        gamma: params.gamma,
        lr: params.lr,
        n_epochs: params.epochs(n),
        neg_sample_rate: params.neg_sample_rate,
        neg_selection_range: auto_neg_selection_range(n),
        good_init,
    };
    rescale_balance(&mut flat, n_dim, &csr, &cfg);
    optimise_layout_v06_gpu(&mut flat, n_dim, &csr, &cfg, device, seed, verbose)?;

    for (point, chunk) in embd.iter_mut().zip(flat.chunks_exact(n_dim)) {
        point.copy_from_slice(chunk);
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use rand::Rng;

    /// Default wgpu device, or `None` without a usable adapter.
    fn try_device() -> Option<WgpuDevice> {
        let device = WgpuDevice::default();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            <WgpuRuntime>::client(&device);
        }))
        .ok()
        .map(|_| device)
    }

    /// Two rings of `n_per` nodes, each node linked to its `k` ring
    /// neighbours on either side.
    fn two_rings(n_per: usize, k: usize) -> Vec<Vec<(usize, f32)>> {
        let mut graph = vec![Vec::new(); 2 * n_per];
        for c in 0..2 {
            for i in 0..n_per {
                for o in 1..=k {
                    let a = c * n_per + i;
                    let b = c * n_per + (i + o) % n_per;
                    graph[a].push((b, 1.0));
                    graph[b].push((a, 1.0));
                }
            }
        }
        graph
    }

    /// Run CPU and GPU from the same start and seed, return the largest
    /// coordinate gap relative to the embedding's span.
    fn cpu_gpu_gap(n_per: usize, range: usize, n_epochs: usize) -> Option<f32> {
        let device = try_device()?;
        let graph = two_rings(n_per, 5);
        let csr = UmapCsrGraph::from_graph(&graph).unwrap();
        let p = UmapOptimParams::<f32>::default_2d();
        let cfg = V06Config {
            a: p.a,
            b: p.b,
            gamma: 1.0,
            lr: 1.0,
            n_epochs,
            neg_sample_rate: 5,
            neg_selection_range: range,
            good_init: false,
        };
        let mut rng = SmallRng::seed_from_u64(3);
        let mut cpu: Vec<f32> = (0..4 * n_per)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        rescale_isotropic(&mut cpu, 2, 1.0);
        let mut gpu = cpu.clone();

        optimise_layout_v06(&mut cpu, 2, &csr, &cfg, 11, 0).unwrap();
        optimise_layout_v06_gpu(&mut gpu, 2, &csr, &cfg, device.into(), 11, 0).unwrap();

        assert!(gpu.iter().all(|x| x.is_finite()));
        let span = cpu.iter().fold(0.0f32, |s, x| s.max(x.abs()));
        let gap = cpu
            .iter()
            .zip(&gpu)
            .fold(0.0f32, |s, (a, b)| s.max((a - b).abs()));
        Some(gap / span)
    }

    #[test]
    fn test_v06_gpu_matches_cpu_small_layout() {
        if let Some(gap) = cpu_gpu_gap(200, 800, 5) {
            assert!(gap < 1e-3, "relative gap {gap}");
        }
    }

    #[test]
    fn test_v06_gpu_matches_cpu_uniform_negatives() {
        if let Some(gap) = cpu_gpu_gap(1500, 6000, 5) {
            assert!(gap < 1e-3, "relative gap {gap}");
        }
    }

    #[test]
    fn test_v06_gpu_matches_cpu_hard_negatives() {
        // two epochs only (nothing fires at epoch 0): rounding soon swaps two
        // near-tied ranks in the projection order, after which CPU and GPU
        // draw different negatives (as two CPU runs do from starts 1e-7 apart)
        if let Some(gap) = cpu_gpu_gap(1500, 500, 2) {
            assert!(gap < 1e-3, "relative gap {gap}");
        }
    }
}
