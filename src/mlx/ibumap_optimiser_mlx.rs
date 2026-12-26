//! ibUMAP on MLX. Same update, grid and edge schedule as the cubecl version
//! in `training::ibumap_optimiser_gpu`, so the two agree up to float
//! rounding.
//!
//! One node per box, so the charges are the box counts: an atomic count per
//! point, the counts written as an `nb x nb` grid that `rfft2` zero-pads, one
//! broadcast multiply against the spectra of `K dx` and `K dy`, and a batched
//! `irfft2`. The update recomputes each point's box from its position with
//! the count kernel's arithmetic. All `f32`.

use rayon::prelude::*;

use crate::mlx::ffi::*;
use crate::mlx::lmc_mlx::LmcMlx;
use crate::mlx::tsne_optimiser_mlx::TSNE_MLX_THREADGROUP;
use crate::mlx::umap_optimiser_mlx::HILBERT_MIN_N;
use crate::prelude::*;
use crate::training::ibumap_optimiser::*;
use crate::training::umap_csr::{check_graph_size, UmapCsrGraph, GRAD_CLIP_VAL, GRAD_REP_EPS};
use crate::training::umap_optimisers::UmapOptimParams;
use crate::utils::lmc::LmcState;
use crate::utils::math::hilbert_order;

////////////
// Consts //
////////////

/// Threads per threadgroup for every kernel. A multiple of 32 for the SIMD
/// reductions; not tuned on MLX.
const IBUMAP_MLX_THREADGROUP: usize = 256;

// the distance-correlation kernels write one extent per t-SNE threadgroup
const _: () = assert!(IBUMAP_MLX_THREADGROUP == TSNE_MLX_THREADGROUP);

/// Entries in the per-epoch f32 parameter buffer, see [`UPDATE_SOURCE`].
const N_EPOCH_PARAMS: usize = 10;

/// Epochs between progress lines at normal verbosity.
const PRINT_EVERY: usize = 50;

////////////////////
// Kernel sources //
////////////////////

/// Occupancy count per box. Atomic kernel, output zero-filled.
///
/// `gu = [n, nb, nf, n_groups, n_edges]`, `fp` see [`UPDATE_SOURCE`].
const COUNT_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    if (i >= gu[0]) return;
    uint nb = gu[1];
    float top = (float)(nb - 1);
    float fx = clamp(floor((pos[2 * i] - fp[0]) / fp[1]), 0.0f, top);
    float fy = clamp(floor((pos[2 * i + 1] - fp[0]) / fp[1]), 0.0f, top);
    atomic_fetch_add_explicit(&box_count[(uint)fy * nb + (uint)fx], 1u, memory_order_relaxed);
"#;

/// Box counts as an `nb x nb` float grid.
///
/// `gu = [n, nb, nf, n_groups, n_edges]`.
const GRID_SOURCE: &str = r#"
    uint b = thread_position_in_grid.x;
    if (b >= gu[1] * gu[1]) return;
    grid[b] = (float)box_count[b];
"#;

/// Threadgroup min and max over SIMD-group partials. Every thread of the
/// group must call these.
const REDUCE_HEADER: &str = r#"
inline float tg_min(float v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    v = simd_min(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = sh[0];
    for (uint k = 1; k < nsg; k++) r = min(r, sh[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline float tg_max(float v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    v = simd_max(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = sh[0];
    for (uint k = 1; k < nsg; k++) r = max(r, sh[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
"#;

/// Attraction over the fired edges with hub damping, the field at the box
/// node with the norm clip, the SGD step, and one `[min, max]` partial of the
/// new positions per threadgroup. A SIMD group walks its 32 CSR rows in turn,
/// lanes striding each row, so the CSR reads coalesce.
///
/// `gu = [n, nb, nf, n_groups, n_edges]`. `fp = [coord_min, box_width,
/// epoch, alpha, a, b, 2ab, clip, rep_lim, norm_eps]`.
const UPDATE_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint n = gu[0];
    float lo = INFINITY;
    float hi = -INFINITY;
    float alpha = fp[3];
    float a = fp[4];
    float b = fp[5];
    float clip = fp[7];
    float xi = i < n ? pos[2 * i] : 0.0f;
    float yi = i < n ? pos[2 * i + 1] : 0.0f;
    float ax = 0.0f;
    float ay = 0.0f;
    // one row at a time per SIMD group: the lanes stride the row's entries
    // so the CSR reads are coalesced, and lane r keeps row r
    uint lane = thread_index_in_simdgroup;
    uint row0 = i - lane;
    for (uint r = 0; r < 32; r++) {
        uint row = row0 + r;
        if (row >= n) break;
        float rx = simd_shuffle(xi, (ushort)r);
        float ry = simd_shuffle(yi, (ushort)r);
        float sx = 0.0f;
        float sy = 0.0f;
        uint end = indptr[row + 1];
        for (uint p = indptr[row] + lane; p < end; p += 32) {
            if (cursor[p] <= fp[2]) {
                uint j = other[p];
                float dx = rx - pos[2 * j];
                float dy = ry - pos[2 * j + 1];
                float d2 = dx * dx + dy * dy;
                if (d2 > 0.0f) {
                    float pb = pow(d2, b);
                    float g = -fp[6] * (pb / d2) / (a * pb + 1.0f);
                    sx += alpha * clamp(g * dx, -clip, clip);
                    sy += alpha * clamp(g * dy, -clip, clip);
                }
            }
        }
        float tx = simd_sum(sx);
        float ty = simd_sum(sy);
        if (lane == r) {
            ax = tx;
            ay = ty;
        }
    }
    if (i < n) {
        uint nb = gu[1];
        uint nf = gu[2];
        float top = (float)(nb - 1);
        uint bx = (uint)clamp(floor((xi - fp[0]) / fp[1]), 0.0f, top);
        uint by = (uint)clamp(floor((yi - fp[0]) / fp[1]), 0.0f, top);
        uint o = (nb + by) * nf + nb + bx;
        float s = alpha * rep_weight[i];
        float rx = conv[o] * s;
        float ry = conv[nf * nf + o] * s;
        float norm = sqrt(rx * rx + ry * ry);
        if (norm > fp[8]) {
            float f = fp[8] / (norm + fp[9]);
            rx *= f;
            ry *= f;
        }
        float d = damp[i];
        float nx = xi + ax * d + rx;
        float ny = yi + ay * d + ry;
        pos_out[2 * i] = nx;
        pos_out[2 * i + 1] = ny;
        lo = min(nx, ny);
        hi = max(nx, ny);
    }
    threadgroup float sh[32];
    uint sg = simdgroup_index_in_threadgroup;
    uint nsg = simdgroups_per_threadgroup;
    float l = tg_min(lo, sh, sg, lane, nsg);
    float h = tg_max(hi, sh, sg, lane, nsg);
    if (thread_position_in_threadgroup.x == 0) {
        ext[2 * threadgroup_position_in_grid.x] = l;
        ext[2 * threadgroup_position_in_grid.x + 1] = h;
    }
"#;

/// Spatial kernels `[K dx, K dy]`, element `(r, c)` holding the kernel at
/// offset `((c - m) h, (r - m) h)` for `1 <= r, c <= 2m - 1`, zero elsewhere.
///
/// `ku = [m, nf]`, `kf = [h, a, b, 2 gamma b, eps, cap]`.
const KERNEL_SOURCE: &str = r#"
    uint idx = thread_position_in_grid.x;
    uint m = ku[0];
    uint nf = ku[1];
    uint nn = nf * nf;
    if (idx >= 2 * nn) return;
    uint t = idx / nn;
    uint r = (idx % nn) / nf;
    uint c = idx % nf;
    float v = 0.0f;
    if (r >= 1 && r < 2 * m && c >= 1 && c < 2 * m) {
        float dx = ((float)c - (float)m) * kf[0];
        float dy = ((float)r - (float)m) * kf[0];
        float d2 = dx * dx + dy * dy;
        if (d2 > 0.0f) {
            float k = min(kf[3] / ((kf[4] + d2) * (kf[1] * pow(d2, kf[2]) + 1.0f)), kf[5]);
            v = t == 0 ? k * dx : k * dy;
        }
    }
    kern[idx] = v;
"#;

/// Edge schedule advance, one thread per edge.
///
/// `gu = [n, nb, nf, n_groups, n_edges]`, `fp` see [`UPDATE_SOURCE`].
const SCHEDULE_SOURCE: &str = r#"
    uint e = thread_position_in_grid.x;
    if (e >= gu[4]) return;
    float c = cursor[e];
    cursor_out[e] = c <= fp[2] ? c + epochs_per_sample[e] : c;
"#;

/////////////
// Helpers //
/////////////

/// One-dimensional launch over whole threadgroups covering `total` threads,
/// so the partial index of a group is its threadgroup index.
///
/// ### Params
///
/// * `total` - Number of threads
///
/// ### Returns
///
/// `(grid, threadgroup)` for [`MetalKernel::apply`]
fn launch_1d(total: usize) -> ([i32; 3], [i32; 3]) {
    let tg = IBUMAP_MLX_THREADGROUP;
    ([(total.div_ceil(tg) * tg) as i32, 1, 1], [tg as i32, 1, 1])
}

/// Output spec shorthand.
///
/// ### Params
///
/// * `shape` - Output shape
/// * `dtype` - Element type
///
/// ### Returns
///
/// The spec
fn spec(shape: &[i32], dtype: mlx_dtype) -> OutputSpec<'_> {
    OutputSpec { shape, dtype }
}

/// Grid size and kernel spectra for one box count and quantised width.
struct Grid {
    /// Boxes per side
    n_boxes: usize,
    /// Quantisation level of the width, the cache key with `n_boxes`
    level: i64,
    /// Box width
    width: f64,
    /// FFT grid side
    n_fft: usize,
    /// Half spectra of `[K dx, K dy]`, complex `[2, nf, nf / 2 + 1]`
    kspec: Array,
}

impl Grid {
    /// Build the spatial kernels with [`KERNEL_SOURCE`] and transform them,
    /// all on the device: the quantised width moves most epochs, so the
    /// spectra are rebuilt often.
    ///
    /// ### Params
    ///
    /// * `n_boxes`, `width`, `level` - From [`ibfft_grid_size`]
    /// * `a`, `b`, `gamma` - Kernel parameters
    /// * `k` - Kernel set
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The grid, spectra evaluated.
    fn new(
        (n_boxes, width, level): (usize, f64, i64),
        a: f64,
        b: f64,
        gamma: f64,
        k: &Kernels,
        s: &Stream,
    ) -> Result<Self, ManifoldsError> {
        let nf = (2 * n_boxes).next_power_of_two();
        let nfi = nf as i32;
        let ku = Array::from_u32(&[n_boxes as u32, nf as u32], &[2]);
        let kf = Array::from_f32(
            &[
                width as f32,
                a as f32,
                b as f32,
                (2.0 * gamma * b) as f32,
                GRAD_REP_EPS as f32,
                IBFFT_KERNEL_CLIP as f32,
            ],
            &[6],
        );
        let (g, tg) = launch_1d(2 * nf * nf);
        let kspec = k
            .kernel
            .apply(
                &[&ku, &kf],
                &[spec(&[2, nfi, nfi], MLX_FLOAT32)],
                g,
                tg,
                &[],
                s,
            )?
            .pop()
            .expect("kernel fill has one output")
            .rfft2([nfi, nfi], s)?;
        Ok(Self {
            n_boxes,
            level,
            width,
            n_fft: nf,
            kspec,
        })
    }
}

/// The compiled kernels.
struct Kernels {
    /// [`COUNT_SOURCE`], atomic
    count: MetalKernel,
    /// [`GRID_SOURCE`]
    grid: MetalKernel,
    /// [`UPDATE_SOURCE`]
    update: MetalKernel,
    /// [`SCHEDULE_SOURCE`]
    schedule: MetalKernel,
    /// [`KERNEL_SOURCE`]
    kernel: MetalKernel,
}

impl Kernels {
    /// Register every kernel. MLX compiles each on first use.
    ///
    /// ### Returns
    ///
    /// The kernel set
    fn new() -> Self {
        Self {
            count: MetalKernel::new_atomic(
                "manifolds_ibumap_count",
                &["pos", "gu", "fp"],
                &["box_count"],
                "",
                COUNT_SOURCE,
            ),
            grid: MetalKernel::new(
                "manifolds_ibumap_grid",
                &["box_count", "gu"],
                &["grid"],
                "",
                GRID_SOURCE,
            ),
            update: MetalKernel::new(
                "manifolds_ibumap_update",
                &[
                    "pos",
                    "conv",
                    "indptr",
                    "other",
                    "cursor",
                    "rep_weight",
                    "damp",
                    "gu",
                    "fp",
                ],
                &["pos_out", "ext"],
                REDUCE_HEADER,
                UPDATE_SOURCE,
            ),
            schedule: MetalKernel::new(
                "manifolds_ibumap_schedule",
                &["cursor", "epochs_per_sample", "gu", "fp"],
                &["cursor_out"],
                "",
                SCHEDULE_SOURCE,
            ),
            kernel: MetalKernel::new(
                "manifolds_ibumap_kernel",
                &["ku", "kf"],
                &["kern"],
                "",
                KERNEL_SOURCE,
            ),
        }
    }
}

//////////
// Main //
//////////

/// Optimise a 2D UMAP embedding the ibUMAP way, on MLX.
///
/// Same update as `optimise_embedding_ibumap_gpu`: SGD with
/// `alpha = lr (1 - t / T)`, attraction over the sampled edges damped at
/// hubs, and the grid field weighted by `m d_i / (2 n)` and norm-clipped,
/// with at most `IBFFT_MAX_BOXES_GPU` boxes per side. The extent is read back
/// every epoch to place the grid. Computes in `f32` whatever `T` is.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `graph` - Symmetric adjacency list, `graph[i]` holding `(j, weight)`
/// * `params` - `a`, `b`, `lr`, `gamma`, `n_epochs` and `neg_sample_rate`
///   are read
/// * `verbose` - `0` silent, `1` progress
///
/// ### Returns
///
/// `Ok(())` on success; `NoData` for an empty embedding, `IncorrectDim`
/// unless 2D, `NoGraphEdges` for a graph without edges, `MlxError` if an
/// mlx-c call fails.
///
/// ### References
///
/// Chen et al., arXiv:2610.01445, 2026 (ibUMAP).
pub fn optimise_embedding_ibumap_mlx<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    ibumap_mlx_impl(embd, graph, params, None, verbose)
}

/// [`optimise_embedding_ibumap_mlx`] with the landmark distance-correlation
/// term, the MLX twin of `optimise_anchor_ibumap_gpu`.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `graph` - Symmetric adjacency list, `graph[i]` holding `(j, weight)`
/// * `params` - As in [`optimise_embedding_ibumap_mlx`]
/// * `lmc` - Distance-correlation state. Its weight follows the decay of the
///   step size
/// * `verbose` - `0` silent, `1` progress
///
/// ### Returns
///
/// `Ok(())` on success; `GraphSizeMismatch` if `lmc` covers a different number
/// of points, further errors as [`optimise_embedding_ibumap_mlx`].
///
/// ### References
///
/// Chen et al., arXiv:2610.01445, 2026 (ibUMAP); Gildenblat & Pahnke,
/// AnchorMap, 2026.
pub fn optimise_anchor_ibumap_mlx<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    lmc: &mut LmcState<T>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    lmc.check_size(embd.len())?;
    ibumap_mlx_impl(embd, graph, params, Some(lmc), verbose)
}

/// Shared MLX ibUMAP loop.
///
/// ### Params
///
/// * `embd` - Initial embedding, overwritten with the result
/// * `graph` - Symmetric adjacency list
/// * `params` - Optimisation parameters
/// * `lmc` - Distance-correlation state, or `None`
/// * `verbose` - Verbosity level
///
/// ### Returns
///
/// `Ok(())` on success; errors as [`optimise_embedding_ibumap_mlx`].
fn ibumap_mlx_impl<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    mut lmc: Option<&mut LmcState<T>>,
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
    if embd[0].len() != 2 {
        return Err(ManifoldsError::IncorrectDim {
            n_dim: embd[0].len(),
        });
    }
    let verbosity = parse_verbosity_level(verbose);
    let f = |x: T| x.to_f32().unwrap();

    let order = (n >= HILBERT_MIN_N).then(|| hilbert_order(embd));
    let rank = order.as_ref().map(|order| {
        let mut rank = vec![0usize; n];
        for (new, &old) in order.iter().enumerate() {
            rank[old] = new;
        }
        rank
    });
    // one entry per directed edge, built in parallel: with symmetric weights
    // the two cursors of an edge tick together, so the samples match the
    // CPU's undirected edges, and the cursor index is the entry index
    let csr = UmapCsrGraph::from_entry_rows(n, |i| {
        let old = order.as_ref().map_or(i, |o| o[i]);
        let rank = rank.as_deref();
        graph[old]
            .iter()
            .map(move |&(j, w)| (rank.map_or(j, |r| r[j]), w))
    })?;
    drop(rank);
    let degrees: Vec<T> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (s, e) = (
                csr.node_edge_offsets[i] as usize,
                csr.node_edge_offsets[i + 1] as usize,
            );
            csr.mu[s..e].iter().fold(T::zero(), |acc, &w| acc + w)
        })
        .collect();
    let (rep_weight, damp) = ibfft_point_weights(&degrees, params.neg_sample_rate);
    let rep_weight: Vec<f32> = rep_weight.into_iter().map(f).collect();
    let damp: Vec<f32> = damp.into_iter().map(f).collect();
    let eps: Vec<f32> = csr.epochs_per_sample.iter().map(|&x| f(x)).collect();

    let pos: Vec<f32> = (0..n)
        .flat_map(|k| {
            let p = &embd[order.as_ref().map_or(k, |o| o[k])];
            [f(p[0]), f(p[1])]
        })
        .collect();
    let (mut lo, mut hi) = pos
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
            (l.min(v as f64), h.max(v as f64))
        });

    install_error_handler();
    let s = Stream::default_gpu();
    let k = Kernels::new();
    let (nn_i, ne) = (n as i32, csr.n_edges);
    let n_groups = n.div_ceil(IBUMAP_MLX_THREADGROUP);
    let indptr = Array::from_u32(&csr.node_edge_offsets, &[nn_i + 1]);
    let other = Array::from_u32(&csr.csr_other_node, &[ne as i32]);
    let epochs_per_sample = Array::from_f32(&eps, &[ne as i32]);
    let rep_weight = Array::from_f32(&rep_weight, &[nn_i]);
    let damp = Array::from_f32(&damp, &[nn_i]);
    drop(csr);

    let mut pos = Array::from_f32(&pos, &[nn_i, 2]);
    let mut cursor = Array::from_f32(&eps, &[ne as i32]);
    let mut ext: Option<Array> = None;
    let mut grid: Option<Grid> = None;
    let mut lmc_mlx = lmc
        .as_deref()
        .map(|state| LmcMlx::new(state, order.as_deref()));

    let (a, b) = (params.a.to_f64().unwrap(), params.b.to_f64().unwrap());
    let gamma = params.gamma.to_f64().unwrap();
    let lr = params.lr.to_f64().unwrap();

    for epoch in 0..n_epochs {
        if let Some(e) = &ext {
            eval_all(&[e], false)?;
            (lo, hi) = e
                .as_f32()?
                .as_chunks::<2>()
                .0
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| {
                    (l.min(c[0] as f64), h.max(c[1] as f64))
                });
        }
        let size = ibfft_grid_size(n, hi - lo, IBFFT_MAX_BOXES_GPU);
        if grid
            .as_ref()
            .is_none_or(|g| g.n_boxes != size.0 || g.level != size.2)
        {
            grid = Some(Grid::new(size, a, b, gamma, &k, &s)?);
        }
        let g = grid.as_ref().expect("grid built above");
        let (nb, nf) = (g.n_boxes, g.n_fft);

        let alpha = lr * (1.0 - epoch as f64 / n_epochs as f64);
        let fp = Array::from_f32(
            &[
                lo as f32,
                g.width as f32,
                epoch as f32,
                alpha as f32,
                a as f32,
                b as f32,
                (2.0 * a * b) as f32,
                GRAD_CLIP_VAL as f32,
                (alpha * IBFFT_REPULSION_CLIP) as f32,
                IBFFT_NORM_EPS as f32,
            ],
            &[N_EPOCH_PARAMS as i32],
        );
        let gu = Array::from_u32(
            &[n as u32, nb as u32, nf as u32, n_groups as u32, ne as u32],
            &[5],
        );

        let (gn, tg) = launch_1d(n);
        let box_count = k
            .count
            .apply_zeroed(
                &[&pos, &gu, &fp],
                &[spec(&[(nb * nb) as i32], MLX_UINT32)],
                gn,
                tg,
                &[],
                &s,
            )?
            .pop()
            .expect("count has one output");
        let (gb, tgb) = launch_1d(nb * nb);
        let charges = k
            .grid
            .apply(
                &[&box_count, &gu],
                &[spec(&[nb as i32, nb as i32], MLX_FLOAT32)],
                gb,
                tgb,
                &[],
                &s,
            )?
            .pop()
            .expect("grid has one output");
        let nfi = nf as i32;
        // rfft2 zero-pads the nb x nb counts to nf x nf
        let conv = charges
            .rfft2([nfi, nfi], &s)?
            .multiply(&g.kspec, &s)?
            .irfft2([nfi, nfi], &s)?;
        // submit the field as its own command buffer; batched with the update
        // the epoch runs markedly slower, a split after the count does not help
        eval_all(&[&conv], true)?;
        let mut out = k
            .update
            .apply(
                &[
                    &pos,
                    &conv,
                    &indptr,
                    &other,
                    &cursor,
                    &rep_weight,
                    &damp,
                    &gu,
                    &fp,
                ],
                &[
                    spec(&[nn_i, 2], MLX_FLOAT32),
                    spec(&[2 * n_groups as i32], MLX_FLOAT32),
                ],
                gn,
                tg,
                &[],
                &s,
            )?
            .into_iter();
        let mut pos_next = out.next().expect("update has two outputs");
        let mut ext_next = out.next().expect("update has two outputs");
        let mut lmc_live = false;
        if let (Some(state), Some(dev)) = (lmc.as_deref_mut(), lmc_mlx.as_mut()) {
            let decay = 1.0 - epoch as f64 / n_epochs as f64;
            if let Some((weight, redrawn)) = state.next_epoch(epoch, n_epochs, decay) {
                if redrawn {
                    dev.refresh(state, &s)?;
                }
                (pos_next, ext_next) = dev.step(&pos, &pos_next, &ext_next, true, weight, &s)?;
                lmc_live = true;
            }
        }
        let (ge, tge) = launch_1d(ne);
        let cursor_next = k
            .schedule
            .apply(
                &[&cursor, &epochs_per_sample, &gu, &fp],
                &[spec(&[ne as i32], MLX_FLOAT32)],
                ge,
                tge,
                &[],
                &s,
            )?
            .pop()
            .expect("schedule has one output");
        eval_all(&[&pos_next, &ext_next, &cursor_next], true)?;
        pos = pos_next;
        cursor = cursor_next;
        ext = Some(ext_next);

        if verbosity.normal_verbosity() && ((epoch + 1) % PRINT_EVERY == 0 || epoch + 1 == n_epochs)
        {
            println!(
                "  Epoch {}/{} | span = {:.1} | n_boxes = {}",
                epoch + 1,
                n_epochs,
                hi - lo,
                nb
            );
            if let (Some(dev), true) = (lmc_mlx.as_ref(), lmc_live) {
                let (corr, radius) = dev.read_stats()?;
                println!("    distance correlation {corr:.4} | RMS radius {radius:.2}");
            }
        }
    }

    eval_all(&[&pos], false)?;
    let out = pos.as_f32()?;
    for k in 0..n {
        let p = &mut embd[order.as_ref().map_or(k, |o| o[k])];
        p[0] = T::from(out[2 * k]).unwrap();
        p[1] = T::from(out[2 * k + 1]).unwrap();
    }
    drop(pos);
    drop(grid);
    drop(lmc_mlx);
    clear_cache()?;
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(all(test, feature = "fft_tsne"))]
mod tests {
    use super::*;
    use crate::utils::lmc::LmcParams;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// Two clusters of `n / 2` points with random within-cluster edges and a
    /// jittered square start.
    #[allow(clippy::type_complexity)]
    fn two_clusters(n: usize) -> (Vec<Vec<f32>>, Vec<Vec<(usize, f32)>>) {
        let mut rng = StdRng::seed_from_u64(3);
        let half = n / 2;
        let mut graph = vec![Vec::new(); n];
        for i in 0..n {
            let base = if i < half { 0 } else { half };
            for _ in 0..6 {
                let j = base + rng.random_range(0..half);
                if j != i && !graph[i].iter().any(|&(k, _)| k == j) {
                    let w = rng.random_range(0.2f32..1.0);
                    graph[i].push((j, w));
                    graph[j].push((i, w));
                }
            }
        }
        let embd = (0..n)
            .map(|_| {
                vec![
                    rng.random_range(-10.0f32..10.0),
                    rng.random_range(-10.0f32..10.0),
                ]
            })
            .collect();
        (embd, graph)
    }

    #[test]
    fn test_ibumap_mlx_tracks_cpu() {
        let (start, graph) = two_clusters(2_000);
        for epochs in [1usize, 5] {
            let params = UmapOptimParams::<f32> {
                n_epochs: Some(epochs),
                ..UmapOptimParams::default_2d()
            };
            let mut cpu = start.clone();
            optimise_embedding_ibumap(&mut cpu, &graph, &params, IbumapField::Displacement, 0)
                .unwrap();
            let mut mlx = start.clone();
            optimise_embedding_ibumap_mlx(&mut mlx, &graph, &params, 0).unwrap();
            let rel = step_mismatch(&cpu, &mlx, &start);
            assert!(rel < 1e-3, "{epochs} epochs: step mismatch {rel:.2e}");
        }
    }

    /// Difference between two embeddings over the movement of the first.
    fn step_mismatch(a: &[Vec<f32>], b: &[Vec<f32>], start: &[Vec<f32>]) -> f64 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for ((a, b), s) in a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .zip(start.iter().flatten())
        {
            num += ((a - b) as f64).powi(2);
            den += ((a - s) as f64).powi(2);
        }
        (num / den).sqrt()
    }

    #[test]
    fn test_anchor_ibumap_mlx_tracks_cpu() {
        // the larger one is relabelled
        for n in [2_000, HILBERT_MIN_N] {
            let (start, graph) = two_clusters(n);
            let data = faer::Mat::from_fn(n, 3, |i, k| ((i * (k + 3)) % 101) as f32);
            let params = UmapOptimParams::<f32> {
                n_epochs: Some(5),
                ..UmapOptimParams::default_2d()
            };
            let state = |weight| {
                let p = LmcParams::new(weight, 1.0, 0.2, None, None);
                LmcState::new(p, data.as_ref(), "euclidean", 1).unwrap()
            };
            let on_mlx = |weight| {
                let mut embd = start.clone();
                optimise_anchor_ibumap_mlx(&mut embd, &graph, &params, &mut state(weight), 0)
                    .unwrap();
                embd
            };
            let mut cpu = start.clone();
            let field = IbumapField::Displacement;
            optimise_anchor_ibumap(&mut cpu, &graph, &params, field, &mut state(0.5), 0).unwrap();
            let mlx = on_mlx(0.5);
            let rel = step_mismatch(&cpu, &mlx, &start);
            assert!(rel < 1e-3, "{n} points: step mismatch {rel:.2e}");
            assert_eq!(mlx, on_mlx(0.5));

            let mut plain = start.clone();
            optimise_embedding_ibumap_mlx(&mut plain, &graph, &params, 0).unwrap();
            assert_eq!(plain, on_mlx(0.0));
            assert!(step_mismatch(&plain, &mlx, &start) > 0.1);
        }
    }
}
