//! FFT t-SNE (and DREAMS) on MLX, three-kernel as described here or spline,
//! see `mlx::tsne_spline_mlx`. Same schedule, grid geometry,
//! update rule and bucketing as the cubecl version in
//! `training::tsne_optimiser_gpu`: atomic box counting, a single-threadgroup
//! scan and a scatter, and per-threadgroup partials for `Z`, the recentring
//! mean, the DREAMS norm and the extent. The splat differs: one SIMD group
//! per box instead of one thread per grid node.
//!
//! The atomic ranks make the in-box point order, and so the splat summation
//! order, vary between runs: results are not bit-reproducible, as on cubecl.
//! Large runs relabel the points once, see `training::tsne_relabel`.
//!
//! MLX's own ops only do the convolution: `rfft2`, one broadcast complex
//! multiply against the two cached force spectra and a batched `irfft2`. `Z`
//! is a sum over the charge spectrum. All `f32`.

use crate::data::structures::*;
use crate::mlx::ffi::*;
use crate::mlx::lmc_mlx::LmcMlx;
use crate::mlx::tsne_spline_mlx::{spline_repulsion, SplineGrid, SplineKernels};
use crate::prelude::*;
use crate::training::tsne_optimiser::*;
use crate::training::tsne_relabel::{layout_order, permute_pairs, relabel_epoch, DeviceCsr};
use crate::utils::lmc::LmcState;

////////////
// Consts //
////////////

/// Threads per threadgroup for every kernel here. Not tuned on MLX. The
/// reduction kernels assume a multiple of 32.
pub(crate) const TSNE_MLX_THREADGROUP: usize = 256;

/// Epochs between extent readbacks. Same as the cubecl path.
const GRID_CHECK_INTERVAL: usize = 10;

/// Multiple of the extent growth over the last check interval that the grid
/// is sized ahead for. Same as the cubecl path.
const GRID_GROWTH_SAFETY: f64 = 1.5;

/// Entries in the per-epoch f32 parameter buffer of the update kernel, see
/// [`UPDATE_SOURCE`] for the layout.
const N_STEP_PARAMS: usize = 9;

////////////////////
// Kernel sources //
////////////////////

/// Lagrange basis `k` on `NI` equispaced nodes in `[0, 1]` (node `j` at
/// `(j + 0.5) / NI`), evaluated at `t`.
const LAGRANGE_HEADER: &str = r#"
template <int NI>
inline float lagrange_basis(float t, int k) {
    float inv = 1.0f / (float)NI;
    float sk = ((float)k + 0.5f) * inv;
    float num = 1.0f;
    float den = 1.0f;
    for (int j = 0; j < NI; j++) {
        if (j != k) {
            float sj = ((float)j + 0.5f) * inv;
            num *= t - sj;
            den *= sk - sj;
        }
    }
    return num / den;
}
"#;

/// Box id and Lagrange weights per point. A point past the grid edge between
/// extent checks snaps to the edge instead of extrapolating the weights.
///
/// Template int: `NI`. `gu = [n, nb, nf, n_groups, n_zp]`, `gp = [coord_min,
/// box_width]`.
const PREP_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint n = gu[0];
    if (i >= n) return;
    uint nb = gu[1];
    float top = (float)(nb - 1);
    float rx = (pos[2 * i] - gp[0]) / gp[1];
    float ry = (pos[2 * i + 1] - gp[0]) / gp[1];
    float fx = clamp(floor(rx), 0.0f, top);
    float fy = clamp(floor(ry), 0.0f, top);
    float tx = clamp(rx - fx, 0.0f, 1.0f);
    float ty = clamp(ry - fy, 0.0f, 1.0f);
    for (int k = 0; k < NI; k++) {
        wx[i * NI + k] = lagrange_basis<NI>(tx, k);
        wy[i * NI + k] = lagrange_basis<NI>(ty, k);
    }
    box_id[i] = (uint)fy * nb + (uint)fx;
"#;

/// Rank of every point inside its box, counting the boxes as it goes. Atomic
/// kernel, outputs zero-filled; the rank order is whatever the atomics give.
///
/// `gu = [n, nb, nf, n_groups, n_zp]`.
const COUNT_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    if (i >= gu[0]) return;
    uint r = atomic_fetch_add_explicit(&box_count[box_id[i]], 1u, memory_order_relaxed);
    atomic_store_explicit(&slot[i], r, memory_order_relaxed);
"#;

/// Exclusive scan of the box counts into `nb^2 + 1` box starts, one
/// threadgroup. Each thread sums a contiguous chunk, the chunk sums are
/// scanned with SIMD prefix sums, then each thread writes its chunk.
///
/// `gu = [n, nb, nf, n_groups, n_zp]`.
const SCAN_SOURCE: &str = r#"
    uint t = thread_position_in_threadgroup.x;
    uint len = gu[1] * gu[1];
    uint chunk = (len + threads_per_threadgroup.x - 1) / threads_per_threadgroup.x;
    uint lo = min(t * chunk, len);
    uint hi = min(lo + chunk, len);
    uint acc = 0;
    for (uint b = lo; b < hi; b++) acc += box_count[b];

    threadgroup uint sg_total[32];
    uint pre = simd_prefix_exclusive_sum(acc);
    if (thread_index_in_simdgroup == threads_per_simdgroup - 1) {
        sg_total[simdgroup_index_in_threadgroup] = pre + acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        uint l = thread_index_in_simdgroup;
        uint v = l < simdgroups_per_threadgroup ? sg_total[l] : 0u;
        sg_total[l] = simd_prefix_exclusive_sum(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint run = sg_total[simdgroup_index_in_threadgroup] + pre;
    for (uint b = lo; b < hi; b++) {
        box_start[b] = run;
        run += box_count[b];
    }
    if (t == threads_per_threadgroup.x - 1) box_start[len] = run;
"#;

/// Scatter point indices into box order.
///
/// `gu = [n, nb, nf, n_groups, n_zp]`.
const SCATTER_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    if (i >= gu[0]) return;
    order[box_start[box_id[i]] + slot[i]] = i;
"#;

/// Threadgroup sum and max over SIMD-group partials. `sh` holds one slot per
/// SIMD group; every thread gets the result. Every thread of the group must
/// call these, so kernels using them never return early.
pub(crate) const REDUCE_HEADER: &str = r#"
inline float tg_sum(float v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint k = 0; k < nsg; k++) r += sh[k];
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

/// Unit-charge splat onto the zero-filled grid, one SIMD group per box.
/// Lanes stride over the box's points, so each point's weights are read
/// once rather than once per node, and every lane keeps all `NI^2` node sums
/// in registers before a `simd_sum` per node.
///
/// Template int: `NI`. `gu = [n, nb, nf, n_groups, n_zp]`.
const SPLAT_SOURCE: &str = r#"
    uint b = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    uint nb = gu[1];
    uint nf = gu[2];
    // b is uniform over the SIMD group, so the whole group leaves together
    if (b >= nb * nb) return;
    float acc[NI * NI];
    for (int k = 0; k < NI * NI; k++) acc[k] = 0.0f;
    uint end = box_start[b + 1];
    for (uint p = box_start[b] + lane; p < end; p += 32) {
        uint pt = order[p];
        float wxl[NI];
        for (int ix = 0; ix < NI; ix++) wxl[ix] = wx[pt * NI + ix];
        for (int iy = 0; iy < NI; iy++) {
            float w_y = wy[pt * NI + iy];
            for (int ix = 0; ix < NI; ix++) acc[iy * NI + ix] += w_y * wxl[ix];
        }
    }
    uint row0 = (b / nb) * NI;
    uint col0 = (b % nb) * NI;
    for (int k = 0; k < NI * NI; k++) {
        float v = simd_sum(acc[k]);
        if (lane == (uint)(k & 31)) grid[(row0 + k / NI) * nf + col0 + k % NI] = v;
    }
"#;

/// Per-threadgroup partials of `Z`, self terms included, as a sum over the
/// charge spectrum (Parseval). The half spectrum stands in for its mirror
/// image, so every column bar the first and the Nyquist one counts twice.
///
/// `gu = [n, nb, nf, n_groups, n_zp]`.
const ENERGY_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint nf = gu[2];
    uint nh = nf / 2 + 1;
    float v = 0.0f;
    if (i < nf * nh) {
        uint c = i % nh;
        float re = spec[i].real;
        float im = spec[i].imag;
        v = (c == 0 || c == nh - 1 ? 1.0f : 2.0f) * (re * re + im * im) * qspec[i].real;
    }
    threadgroup float sh[32];
    float tot = tg_sum(v, sh, simdgroup_index_in_threadgroup, thread_index_in_simdgroup,
                       simdgroups_per_threadgroup);
    if (thread_position_in_threadgroup.x == 0) zp[threadgroup_position_in_grid.x] = tot;
"#;

/// Interpolate the raw repulsion per point from the two convolved grids
/// `conv = [q^2 dx, q^2 dy]`.
///
/// Template int: `NI`. `gu = [n, nb, nf, n_groups, n_zp]`.
const GATHER_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    if (i >= gu[0]) return;
    uint nb = gu[1];
    uint nf = gu[2];
    uint nn = nf * nf;
    uint m = nb * NI;
    uint b = box_id[i];
    uint by = b / nb;
    uint bx = b % nb;
    float fx = 0.0f;
    float fy = 0.0f;
    for (int iy = 0; iy < NI; iy++) {
        float w_y = wy[i * NI + iy];
        uint row = (m + by * NI + iy) * nf + m + bx * NI;
        for (int ix = 0; ix < NI; ix++) {
            float w = w_y * wx[i * NI + ix];
            uint o = row + ix;
            fx += w * conv[o];
            fy += w * conv[nn + o];
        }
    }
    rep[2 * i] = fx;
    rep[2 * i + 1] = fy;
"#;

/// Attraction over the CSR graph fused with the Jacobs gains, momentum, step
/// cap and (with `DREAMS`) the regulariser step. Writes fresh position,
/// velocity and gain buffers, so neighbour reads always see the old step.
///
/// Every threadgroup reduces the `Z` partials (and with `DREAMS` the
/// `||Y||^2` partials of the incoming positions) itself, which saves a
/// launch, and writes one partial of the new positions for the recentring.
///
/// Template int: `DREAMS` (0 or 1). `gu = [n, nb, nf, n_groups, n_zp]`. `fp =
/// [exag, lr, momentum, min_gain, max_step, z_floor, inv_ref_norm,
/// dreams_keep, dreams_coef]`.
const UPDATE_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint nsg = simdgroups_per_threadgroup;
    uint n = gu[0];
    uint n_groups = gu[3];
    threadgroup float sh[32];

    float zacc = 0.0f;
    for (uint k = t; k < gu[4]; k += tpg) zacc += zp[k];
    // drop the self terms q_ii = 1
    float z_raw = tg_sum(zacc, sh, sg, lane, nsg) - (float)n;
    float zz = z_raw > fp[5] ? z_raw : 1.0f;
    float alpha = 0.0f;
    if (DREAMS) {
        float nacc = 0.0f;
        for (uint k = t; k < n_groups; k += tpg) nacc += np[k];
        alpha = sqrt(tg_sum(nacc, sh, sg, lane, nsg)) * fp[6];
    }

    float new_x = 0.0f;
    float new_y = 0.0f;
    float px = i < n ? pos[2 * i] : 0.0f;
    float py = i < n ? pos[2 * i + 1] : 0.0f;

    // attraction, one row at a time per SIMD group: the lanes stride the
    // row's edges so the CSR reads are coalesced, and lane r keeps row r
    uint row0 = i - lane;
    float att_x = 0.0f;
    float att_y = 0.0f;
    for (uint r = 0; r < 32; r++) {
        uint row = row0 + r;
        if (row >= n) break;
        float rx = simd_shuffle(px, (ushort)r);
        float ry = simd_shuffle(py, (ushort)r);
        float ax = 0.0f;
        float ay = 0.0f;
        uint end = indptr[row + 1];
        for (uint e = indptr[row] + lane; e < end; e += 32) {
            uint j = indices[e];
            float dx = rx - pos[2 * j];
            float dy = ry - pos[2 * j + 1];
            float f = values[e] / (1.0f + dx * dx + dy * dy);
            ax += f * dx;
            ay += f * dy;
        }
        ax = simd_sum(ax);
        ay = simd_sum(ay);
        if (lane == r) {
            att_x = ax;
            att_y = ay;
        }
    }

    if (i < n) {
        float exag = fp[0];
        float lr = fp[1];
        float momentum = fp[2];
        float min_gain = fp[3];
        float max_step = fp[4];

        float gx = exag * att_x - rep[2 * i] / zz;
        float gy = exag * att_y - rep[2 * i + 1] / zz;
        float ux = vel[2 * i];
        float uy = vel[2 * i + 1];
        float g_x = gains[2 * i];
        float g_y = gains[2 * i + 1];
        // Jacobs gains: grow when gradient and update disagree in sign
        g_x = ((gx > 0.0f) != (ux > 0.0f)) ? g_x + 0.2f : g_x * 0.8f;
        g_y = ((gy > 0.0f) != (uy > 0.0f)) ? g_y + 0.2f : g_y * 0.8f;
        g_x = max(g_x, min_gain);
        g_y = max(g_y, min_gain);
        ux = momentum * ux - lr * g_x * gx;
        uy = momentum * uy - lr * g_y * gy;
        float step_sq = ux * ux + uy * uy;
        if (step_sq > max_step * max_step) {
            float scale = max_step / sqrt(step_sq);
            ux *= scale;
            uy *= scale;
        }
        vel_out[2 * i] = ux;
        vel_out[2 * i + 1] = uy;
        gains_out[2 * i] = g_x;
        gains_out[2 * i + 1] = g_y;
        if (DREAMS) {
            float keep = fp[7];
            float coef = fp[8];
            new_x = px + keep * ux - coef * (px - alpha * reference[2 * i]);
            new_y = py + keep * uy - coef * (py - alpha * reference[2 * i + 1]);
        } else {
            new_x = px + ux;
            new_y = py + uy;
        }
        pos_out[2 * i] = new_x;
        pos_out[2 * i + 1] = new_y;
    }

    float sx = tg_sum(new_x, sh, sg, lane, nsg);
    float sy = tg_sum(new_y, sh, sg, lane, nsg);
    if (t == 0) {
        mp[2 * threadgroup_position_in_grid.x] = sx;
        mp[2 * threadgroup_position_in_grid.x + 1] = sy;
    }
"#;

/// Recentre on the origin and record, per threadgroup, the largest absolute
/// coordinate and `sum x^2 + y^2` (the DREAMS scale of the next epoch).
/// Every threadgroup reduces the position partials itself.
///
/// `gu = [n, nb, nf, n_groups, n_zp]`.
const RECENTRE_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint nsg = simdgroups_per_threadgroup;
    uint n = gu[0];
    uint n_groups = gu[3];
    threadgroup float sh[32];

    float sx = 0.0f;
    float sy = 0.0f;
    for (uint k = t; k < n_groups; k += tpg) {
        sx += mp[2 * k];
        sy += mp[2 * k + 1];
    }
    float mx = tg_sum(sx, sh, sg, lane, nsg) / (float)n;
    float my = tg_sum(sy, sh, sg, lane, nsg) / (float)n;

    float ext = 0.0f;
    float sq = 0.0f;
    if (i < n) {
        float x = pos[2 * i] - mx;
        float y = pos[2 * i + 1] - my;
        pos_out[2 * i] = x;
        pos_out[2 * i + 1] = y;
        ext = max(abs(x), abs(y));
        sq = x * x + y * y;
    }
    float e = tg_max(ext, sh, sg, lane, nsg);
    float q = tg_sum(sq, sh, sg, lane, nsg);
    if (t == 0) {
        ep[threadgroup_position_in_grid.x] = e;
        np[threadgroup_position_in_grid.x] = q;
    }
"#;

//////////////
// Geometry //
//////////////

/// FFT grid geometry. The CPU path's box count and half-width; the FFT side
/// is the next power of two that holds the zero-padded `2 m` nodes.
#[derive(Clone, Copy, Debug)]
struct GridGeometry {
    /// FFT grid side
    n_fft: usize,
    /// Boxes per dimension
    n_boxes: usize,
    /// Half-width of the grid in embedding units
    half: f64,
}

impl GridGeometry {
    /// Pick the grid for an embedding extent.
    ///
    /// ### Params
    ///
    /// * `half_span` - Largest absolute coordinate of the embedding
    /// * `ni` - Interpolation nodes per box
    ///
    /// ### Returns
    ///
    /// The geometry.
    fn for_extent(half_span: f64, ni: usize) -> Self {
        let (n_boxes, half) = fft_grid_geometry(half_span);
        Self {
            n_fft: (2 * ni * n_boxes).next_power_of_two(),
            n_boxes,
            half,
        }
    }

    /// Box width in embedding units.
    fn box_width(&self) -> f64 {
        2.0 * self.half / self.n_boxes as f64
    }
}

/// Grid-dependent device state: the geometry scalars and the kernel spectra.
struct Grid {
    /// Geometry the spectra were built for
    geom: GridGeometry,
    /// `[n, nb, nf, n_groups, n_zp]`
    gu: Array,
    /// `[coord_min, box_width]`
    gp: Array,
    /// Half spectra of `[q^2 dx, q^2 dy]`, complex `[2, nf, nf / 2 + 1]`
    kspec: Array,
    /// Half spectrum of `q` centred on offset zero and scaled by `1 / nf^2`,
    /// complex `[nf, nf / 2 + 1]` with a zero imaginary part
    qspec: Array,
    /// Threadgroups of the `Z` sum over the half spectrum
    n_zp: usize,
}

impl Grid {
    /// Build the spatial kernels on the host and transform them on the
    /// device. Element `(r, c)` of the two force kernels holds the kernel at
    /// offset `((c - m) h, (r - m) h)` for `1 <= r, c <= 2m - 1`, zero
    /// elsewhere. `q` is wrapped around offset zero at `(0, 0)` instead, which
    /// makes its spectrum real.
    ///
    /// ### Params
    ///
    /// * `geom` - Grid geometry
    /// * `n` - Number of points
    /// * `ni` - Interpolation nodes per box
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The grid state, spectra evaluated.
    fn new(geom: GridGeometry, n: usize, ni: usize, s: &Stream) -> Result<Self, ManifoldsError> {
        let nf = geom.n_fft;
        let nn = nf * nf;
        let m = geom.n_boxes * ni;
        let h = geom.box_width() / ni as f64;
        let mut k = vec![0.0f32; 2 * nn];
        let mut k_q = vec![0.0f32; nn];
        for r in 1..2 * m {
            for c in 1..2 * m {
                let dx = (c as f64 - m as f64) * h;
                let dy = (r as f64 - m as f64) * h;
                let q = 1.0 / (1.0 + dx * dx + dy * dy);
                let o = r * nf + c;
                k[o] = (q * q * dx) as f32;
                k[nn + o] = (q * q * dy) as f32;
                k_q[(r + nf - m) % nf * nf + (c + nf - m) % nf] = (q / nn as f64) as f32;
            }
        }
        let nfi = nf as i32;
        let kspec = Array::from_f32(&k, &[2, nfi, nfi]).rfft2([nfi, nfi], s)?;
        let qspec = Array::from_f32(&k_q, &[nfi, nfi]).rfft2([nfi, nfi], s)?;
        eval_all(&[&kspec, &qspec], false)?;
        let n_zp = n_groups(nf * (nf / 2 + 1));
        Ok(Self {
            geom,
            gu: Array::from_u32(
                &[
                    n as u32,
                    geom.n_boxes as u32,
                    nf as u32,
                    n_groups(n) as u32,
                    n_zp as u32,
                ],
                &[5],
            ),
            gp: Array::from_f32(&[-geom.half as f32, geom.box_width() as f32], &[2]),
            kspec,
            qspec,
            n_zp,
        })
    }
}

/////////////
// Kernels //
/////////////

/// The compiled kernels.
struct Kernels {
    /// [`PREP_SOURCE`]
    prep: MetalKernel,
    /// [`COUNT_SOURCE`], atomic
    count: MetalKernel,
    /// [`SCAN_SOURCE`]
    scan: MetalKernel,
    /// [`SCATTER_SOURCE`]
    scatter: MetalKernel,
    /// [`SPLAT_SOURCE`]
    splat: MetalKernel,
    /// [`ENERGY_SOURCE`]
    energy: MetalKernel,
    /// [`GATHER_SOURCE`]
    gather: MetalKernel,
    /// [`UPDATE_SOURCE`]
    update: MetalKernel,
    /// [`RECENTRE_SOURCE`]
    recentre: MetalKernel,
}

impl Kernels {
    /// Register every kernel. MLX compiles each on first use.
    ///
    /// ### Returns
    ///
    /// The kernel set
    fn new() -> Self {
        Self {
            prep: MetalKernel::new(
                "manifolds_tsne_prep",
                &["pos", "gu", "gp"],
                &["box_id", "wx", "wy"],
                LAGRANGE_HEADER,
                PREP_SOURCE,
            ),
            count: MetalKernel::new_atomic(
                "manifolds_tsne_count",
                &["box_id", "gu"],
                &["box_count", "slot"],
                "",
                COUNT_SOURCE,
            ),
            scan: MetalKernel::new(
                "manifolds_tsne_scan",
                &["box_count", "gu"],
                &["box_start"],
                "",
                SCAN_SOURCE,
            ),
            scatter: MetalKernel::new(
                "manifolds_tsne_scatter",
                &["box_id", "slot", "box_start", "gu"],
                &["order"],
                "",
                SCATTER_SOURCE,
            ),
            splat: MetalKernel::new(
                "manifolds_tsne_splat",
                &["order", "box_start", "wx", "wy", "gu"],
                &["grid"],
                "",
                SPLAT_SOURCE,
            ),
            energy: MetalKernel::new(
                "manifolds_tsne_energy",
                &["spec", "qspec", "gu"],
                &["zp"],
                REDUCE_HEADER,
                ENERGY_SOURCE,
            ),
            gather: MetalKernel::new(
                "manifolds_tsne_gather",
                &["conv", "box_id", "wx", "wy", "gu"],
                &["rep"],
                "",
                GATHER_SOURCE,
            ),
            update: MetalKernel::new(
                "manifolds_tsne_update",
                &[
                    "pos",
                    "vel",
                    "gains",
                    "rep",
                    "zp",
                    "indptr",
                    "indices",
                    "values",
                    "reference",
                    "np",
                    "gu",
                    "fp",
                ],
                &["pos_out", "vel_out", "gains_out", "mp"],
                REDUCE_HEADER,
                UPDATE_SOURCE,
            ),
            recentre: MetalKernel::new(
                "manifolds_tsne_recentre",
                &["pos", "mp", "gu"],
                &["pos_out", "ep", "np"],
                REDUCE_HEADER,
                RECENTRE_SOURCE,
            ),
        }
    }
}

/// Number of threadgroups covering `n` points.
///
/// ### Params
///
/// * `n` - Number of points
///
/// ### Returns
///
/// `ceil(n / TSNE_MLX_THREADGROUP)`
pub(crate) fn n_groups(n: usize) -> usize {
    n.div_ceil(TSNE_MLX_THREADGROUP)
}

/// One-dimensional launch over `total` threads.
///
/// ### Params
///
/// * `total` - Number of threads
///
/// ### Returns
///
/// `(grid, threadgroup)` for [`MetalKernel::apply`]
pub(crate) fn launch_1d(total: usize) -> ([i32; 3], [i32; 3]) {
    ([total as i32, 1, 1], [TSNE_MLX_THREADGROUP as i32, 1, 1])
}

/// Launch over whole threadgroups covering `n` points, for the kernels that
/// write one partial per threadgroup: every group is full, so the partial
/// index is the threadgroup index.
///
/// ### Params
///
/// * `n` - Number of points
///
/// ### Returns
///
/// `(grid, threadgroup)` for [`MetalKernel::apply`]
pub(crate) fn launch_groups(n: usize) -> ([i32; 3], [i32; 3]) {
    launch_1d(n_groups(n) * TSNE_MLX_THREADGROUP)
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
pub(crate) fn spec(shape: &[i32], dtype: mlx_dtype) -> OutputSpec<'_> {
    OutputSpec { shape, dtype }
}

//////////////////
// Device state //
//////////////////

/// Graph and DREAMS arrays, constant over the run.
struct Constants {
    /// CSR row pointers `[n + 1]`
    indptr: Array,
    /// CSR neighbours `[nnz]`
    indices: Array,
    /// CSR affinities `[nnz]`
    values: Array,
    /// Centred DREAMS reference `[n, 2]`, or a `[2]` stub without DREAMS
    reference: Array,
}

impl Constants {
    /// Copy the graph and the reference into MLX arrays.
    ///
    /// ### Params
    ///
    /// * `csr` - Affinity graph
    /// * `reference` - Interleaved DREAMS reference, or the stub
    ///
    /// ### Returns
    ///
    /// The arrays.
    fn new<T: ManifoldsFloat>(csr: &DeviceCsr<T>, reference: &[f32]) -> Self {
        let values: Vec<f32> = csr.values.iter().map(|w| w.to_f32().unwrap()).collect();
        Self {
            indptr: Array::from_u32(&csr.indptr, &[csr.indptr.len() as i32]),
            indices: Array::from_u32(&csr.indices, &[csr.indices.len() as i32]),
            values: Array::from_f32(&values, &[values.len() as i32]),
            reference: Array::from_f32(reference, &[reference.len() as i32]),
        }
    }
}

/// The arrays the step rewrites every epoch.
struct StepState {
    /// Positions `[n, 2]`, centred
    pos: Array,
    /// Momentum `[n, 2]`
    vel: Array,
    /// Gains `[n, 2]`
    gains: Array,
    /// Per-threadgroup largest absolute coordinate of `pos` `[n_groups]`
    ext: Array,
    /// Per-threadgroup `sum x^2 + y^2` of `pos` `[n_groups]`
    norm: Array,
}

/// Relabel the points along a Hilbert curve over the current layout.
///
/// The extent and norm partials stay valid: only their reduction over all
/// points is ever read.
///
/// ### Params
///
/// * `st` - State of the previous epoch
/// * `c` - Constant arrays, replaced
/// * `graph` - The affinity graph, in the input labels
/// * `reference` - Interleaved DREAMS reference in the input labels, or `None`
///
/// ### Returns
///
/// Permutation `order[new] = old`. Call at most once per run: `old` is the
/// input label only the first time.
fn relabel<T: ManifoldsFloat>(
    st: &mut StepState,
    c: &mut Constants,
    graph: &CoordinateList<T>,
    reference: Option<&[f32]>,
) -> Result<Vec<usize>, ManifoldsError> {
    eval_all(&[&st.pos, &st.vel, &st.gains], false)?;
    let order = layout_order(st.pos.as_f32()?);
    for a in [&mut st.pos, &mut st.vel, &mut st.gains] {
        *a = Array::from_f32(
            &permute_pairs(a.as_f32()?, &order),
            &[order.len() as i32, 2],
        );
    }
    let reference = reference.map_or_else(|| vec![0.0; 2], |r| permute_pairs(r, &order));
    *c = Constants::new(&DeviceCsr::from_coo(graph, Some(&order)), &reference);
    Ok(order)
}

/// Queue the repulsion for the current positions: bucketing, splat, FFT
/// convolution and gather.
///
/// ### Params
///
/// * `k` - Kernel set
/// * `grid` - Grid state
/// * `pos` - Positions `[n, 2]`
/// * `n` - Number of points
/// * `ni` - Interpolation nodes per box
/// * `s` - Stream to run on
///
/// ### Returns
///
/// The (lazy) raw repulsion `sum_j q^2 (y_i - y_j)` `[n, 2]` and the
/// partials of `Z = sum_ij q_ij`, self terms included, `[n_zp]`.
fn repulsion(
    k: &Kernels,
    grid: &Grid,
    pos: &Array,
    n: usize,
    ni: usize,
    s: &Stream,
) -> Result<(Array, Array), ManifoldsError> {
    let nf = grid.geom.n_fft;
    let nb2 = grid.geom.n_boxes * grid.geom.n_boxes;
    let ni_t = [("NI", ni as i32)];
    let (nn_i, nw_i) = (n as i32, (n * ni) as i32);

    // bucketing: box id and weights per point, atomic counts and ranks, scan,
    // scatter into box order
    let (g, tg) = launch_1d(n);
    let mut prep = k
        .prep
        .apply(
            &[pos, &grid.gu, &grid.gp],
            &[
                spec(&[nn_i], MLX_UINT32),
                spec(&[nw_i], MLX_FLOAT32),
                spec(&[nw_i], MLX_FLOAT32),
            ],
            g,
            tg,
            &ni_t,
            s,
        )?
        .into_iter();
    let box_id = prep.next().expect("prep has three outputs");
    let wx = prep.next().expect("prep has three outputs");
    let wy = prep.next().expect("prep has three outputs");
    let mut counted = k
        .count
        .apply_zeroed(
            &[&box_id, &grid.gu],
            &[spec(&[nb2 as i32], MLX_UINT32), spec(&[nn_i], MLX_UINT32)],
            g,
            tg,
            &[],
            s,
        )?
        .into_iter();
    let box_count = counted.next().expect("count has two outputs");
    let slot = counted.next().expect("count has two outputs");
    let (sg, stg) = launch_1d(TSNE_MLX_THREADGROUP);
    let box_start = k
        .scan
        .apply(
            &[&box_count, &grid.gu],
            &[spec(&[nb2 as i32 + 1], MLX_UINT32)],
            sg,
            stg,
            &[],
            s,
        )?
        .pop()
        .expect("scan has one output");
    let order = k
        .scatter
        .apply(
            &[&box_id, &slot, &box_start, &grid.gu],
            &[spec(&[nn_i], MLX_UINT32)],
            g,
            tg,
            &[],
            s,
        )?
        .pop()
        .expect("scatter has one output");
    // splat, convolve, gather
    let nfi = nf as i32;
    let (g, tg) = launch_1d(32 * nb2);
    let charges = k
        .splat
        .apply_zeroed(
            &[&order, &box_start, &wx, &wy, &grid.gu],
            &[spec(&[nfi, nfi], MLX_FLOAT32)],
            g,
            tg,
            &ni_t,
            s,
        )?
        .pop()
        .expect("splat has one output");
    let charge_spec = charges.rfft2([nfi, nfi], s)?;
    // Submit everything so far as its own command buffer. Batched with the
    // gather and update, the bucketing slows an epoch down badly at large n; a
    // split after the gather is too late.
    eval_all(&[&charge_spec, &box_id, &wx, &wy], true)?;
    let (zg, ztg) = launch_1d(grid.n_zp * TSNE_MLX_THREADGROUP);
    let zp = k
        .energy
        .apply(
            &[&charge_spec, &grid.qspec, &grid.gu],
            &[spec(&[grid.n_zp as i32], MLX_FLOAT32)],
            zg,
            ztg,
            &[],
            s,
        )?
        .pop()
        .expect("energy has one output");
    let conv = charge_spec
        .multiply(&grid.kspec, s)?
        .irfft2([nfi, nfi], s)?;
    let (g, tg) = launch_1d(n);
    let rep = k
        .gather
        .apply(
            &[&conv, &box_id, &wx, &wy, &grid.gu],
            &[spec(&[nn_i, 2], MLX_FLOAT32)],
            g,
            tg,
            &ni_t,
            s,
        )?
        .pop()
        .expect("gather has one output");
    Ok((rep, zp))
}

/// Repulsion variant with its grid-dependent state.
enum Repulsion {
    /// Three kernels, box-wise Lagrange interpolation
    ThreeKernel(Grid),
    /// One potential on a spline mesh
    Spline(SplineKernels, SplineGrid),
}

impl Repulsion {
    /// Boxes per dimension and half-width of the current grid.
    ///
    /// ### Returns
    ///
    /// `(n_boxes, half)` as [`fft_grid_is_stale`] takes them.
    fn geometry(&self) -> (usize, f64) {
        match self {
            Self::ThreeKernel(grid) => (grid.geom.n_boxes, grid.geom.half),
            Self::Spline(_, grid) => (grid.n_boxes, grid.half),
        }
    }

    /// Replace the grid by one for a new extent.
    ///
    /// ### Params
    ///
    /// * `half_span` - Largest absolute coordinate to cover
    /// * `n` - Number of points
    /// * `ni` - Interpolation nodes per box of the three-kernel variant
    /// * `s` - Stream to run on
    fn rebuild(
        &mut self,
        half_span: f64,
        n: usize,
        ni: usize,
        s: &Stream,
    ) -> Result<(), ManifoldsError> {
        match self {
            Self::ThreeKernel(grid) => {
                *grid = Grid::new(GridGeometry::for_extent(half_span, ni), n, ni, s)?
            }
            Self::Spline(_, grid) => *grid = SplineGrid::new(half_span, n, s)?,
        }
        Ok(())
    }

    /// Queue the repulsion for the current positions.
    ///
    /// ### Params
    ///
    /// * `k` - Shared kernel set
    /// * `pos` - Positions `[n, 2]`
    /// * `n` - Number of points
    /// * `ni` - Interpolation nodes per box of the three-kernel variant
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) raw repulsion `[n, 2]` and the partials of `Z`, self terms
    /// included.
    fn queue(
        &self,
        k: &Kernels,
        pos: &Array,
        n: usize,
        ni: usize,
        s: &Stream,
    ) -> Result<(Array, Array), ManifoldsError> {
        match self {
            Self::ThreeKernel(grid) => repulsion(k, grid, pos, n, ni, s),
            Self::Spline(kernels, grid) => spline_repulsion(kernels, &k.energy, grid, pos, n, s),
        }
    }

    /// Integer parameters of the update and recentre kernels.
    ///
    /// ### Returns
    ///
    /// `[n, _, nf, n_groups, n_zp]`
    fn gu(&self) -> &Array {
        match self {
            Self::ThreeKernel(grid) => &grid.gu,
            Self::Spline(_, grid) => &grid.gu,
        }
    }
}

/// Queue one full epoch: repulsion, the fused step and the recentring.
///
/// ### Params
///
/// * `k` - Kernel set
/// * `rep` - Repulsion variant and its grid
/// * `c` - Constant arrays
/// * `st` - State of the previous epoch
/// * `n` - Number of points
/// * `ni` - Interpolation nodes per box
/// * `dreams` - Compile in the DREAMS step
/// * `fp` - Per-epoch parameters, see [`UPDATE_SOURCE`]
/// * `lmc` - Distance-correlation term and its weight, or `None` if it is off
///   this epoch
/// * `s` - Stream to run on
///
/// ### Returns
///
/// The (lazy) state of the next epoch
#[allow(clippy::too_many_arguments)]
fn epoch(
    k: &Kernels,
    rep: &Repulsion,
    c: &Constants,
    st: &StepState,
    n: usize,
    ni: usize,
    dreams: bool,
    fp: &Array,
    lmc: Option<(&mut LmcMlx, f64)>,
    s: &Stream,
) -> Result<StepState, ManifoldsError> {
    let gu = rep.gu();
    let (rep, zp) = rep.queue(k, &st.pos, n, ni, s)?;

    let nn_i = n as i32;
    let ng_i = n_groups(n) as i32;
    let (g, tg) = launch_groups(n);
    let mut out = k
        .update
        .apply(
            &[
                &st.pos,
                &st.vel,
                &st.gains,
                &rep,
                &zp,
                &c.indptr,
                &c.indices,
                &c.values,
                &c.reference,
                &st.norm,
                gu,
                fp,
            ],
            &[
                spec(&[nn_i, 2], MLX_FLOAT32),
                spec(&[nn_i, 2], MLX_FLOAT32),
                spec(&[nn_i, 2], MLX_FLOAT32),
                spec(&[2 * ng_i], MLX_FLOAT32),
            ],
            g,
            tg,
            &[("DREAMS", dreams as i32)],
            s,
        )?
        .into_iter();
    let mut pos = out.next().expect("update has four outputs");
    let vel = out.next().expect("update has four outputs");
    let gains = out.next().expect("update has four outputs");
    let mut mp = out.next().expect("update has four outputs");
    if let Some((lmc, weight)) = lmc {
        (pos, mp) = lmc.step(&st.pos, &pos, &mp, false, weight, s)?;
    }
    let mut out = k
        .recentre
        .apply(
            &[&pos, &mp, gu],
            &[
                spec(&[nn_i, 2], MLX_FLOAT32),
                spec(&[ng_i], MLX_FLOAT32),
                spec(&[ng_i], MLX_FLOAT32),
            ],
            g,
            tg,
            &[],
            s,
        )?
        .into_iter();
    Ok(StepState {
        pos: out.next().expect("recentre has three outputs"),
        vel,
        gains,
        ext: out.next().expect("recentre has three outputs"),
        norm: out.next().expect("recentre has three outputs"),
    })
}

//////////
// Main //
//////////

/// Optimise a 2D embedding with three-kernel FFT t-SNE on MLX.
///
/// Same schedule and update rule as `optimise_fft3k_tsne_gpu` (momentum
/// switch, early / late exaggeration, Jacobs gains, step cap, recentring,
/// optional DREAMS step), one extent readback every `GRID_CHECK_INTERVAL`
/// epochs, and the embedding read back once at the end. Computes in `f32`
/// whatever `T` is.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters
/// * `graph` - Symmetric t-SNE affinities
/// * `dreams` - DREAMS regulariser state, or `None` for plain t-SNE
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; `NoData` if the embedding is empty, `IncorrectDim` if
/// it is not 2D, `GraphSizeMismatch` if the graph covers a different number
/// of points, `MlxError` if an mlx-c call fails.
///
/// ### References
///
/// Linderman et al., Nature Methods, 2019 (FIt-SNE).
pub fn optimise_fft3k_tsne_mlx<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    dreams: Option<&DreamsState<T>>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    optimise_fft_tsne_mlx_impl(embd, params, graph, dreams, None, verbose, false)
}

/// Optimise a 2D embedding with spline FFT t-SNE on MLX.
///
/// Same loop as [`optimise_fft3k_tsne_mlx`] with the repulsion of
/// `optimise_fft_spline_tsne`.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters. `n_interp_points` is not used
/// * `graph` - Symmetric t-SNE affinities
/// * `dreams` - DREAMS regulariser state, or `None` for plain t-SNE
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; errors as [`optimise_fft3k_tsne_mlx`].
///
/// ### References
///
/// Essmann et al., Journal of Chemical Physics, 1995 (smooth particle mesh
/// Ewald).
pub fn optimise_fft_spline_tsne_mlx<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    dreams: Option<&DreamsState<T>>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    optimise_fft_tsne_mlx_impl(embd, params, graph, dreams, None, verbose, true)
}

/// Optimise a 2D embedding with FFT t-SNE and the landmark
/// distance-correlation term on MLX.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters. The learning rate defaults to
///   `n.max(200)`, higher than in plain t-SNE
/// * `graph` - Symmetric t-SNE affinities
/// * `lmc` - Distance-correlation state. Active once early exaggeration is
///   over
/// * `opt` - Which of the MLX FFT variants to run
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; `UnsupportedCombination` for any other optimiser,
/// `GraphSizeMismatch` if `lmc` covers a different number of points, further
/// errors as [`optimise_fft3k_tsne_mlx`].
///
/// ### References
///
/// Gildenblat & Pahnke, AnchorMap, 2026.
pub fn optimise_anchor_tsne_mlx<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    lmc: &mut LmcState<T>,
    opt: &TsneOpt,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    let spline = match opt {
        TsneOpt::Fft3KernelMlx => false,
        TsneOpt::FftSplineMlx => true,
        _ => {
            return Err(ManifoldsError::UnsupportedCombination {
                feature: "anchor t-SNE on MLX",
                context: "a t-SNE optimiser other than \"fft_3k_mlx\" and \"fft_spline_mlx\"",
            })
        }
    };
    lmc.check_size(embd.len())?;
    let params = params.with_anchor_lr(embd.len());
    optimise_fft_tsne_mlx_impl(embd, &params, graph, None, Some(lmc), verbose, spline)
}

/// Shared MLX FFT t-SNE loop.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters
/// * `graph` - Symmetric t-SNE affinities
/// * `dreams` - DREAMS regulariser state, or `None`
/// * `lmc` - Distance-correlation state, or `None`
/// * `verbose` - Verbosity level
/// * `spline` - Spline mesh instead of three kernels
///
/// ### Returns
///
/// `Ok(())` on success; errors as [`optimise_fft3k_tsne_mlx`].
fn optimise_fft_tsne_mlx_impl<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    dreams: Option<&DreamsState<T>>,
    mut lmc: Option<&mut LmcState<T>>,
    verbose: usize,
    spline: bool,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    let verbosity = parse_verbosity_level(verbose);
    let n = embd.len();
    if n == 0 {
        return Err(ManifoldsError::NoData);
    }
    let n_dim = embd[0].len();
    if n_dim != 2 {
        return Err(ManifoldsError::IncorrectDim { n_dim });
    }
    if graph.n_samples != n {
        return Err(ManifoldsError::GraphSizeMismatch {
            n_graph: graph.n_samples,
            n_embd: n,
        });
    }
    let ni = params.n_interp_points;
    let f = |x: T| x.to_f32().unwrap();

    let pos: Vec<f32> = embd.iter().flat_map(|p| [f(p[0]), f(p[1])]).collect();
    let half_span = pos.iter().fold(0.0f64, |a, &v| a.max(v.abs() as f64));
    let reference: Vec<f32> = match dreams {
        Some(d) => d.reference().iter().map(|&x| f(x)).collect(),
        None => vec![0.0; 2],
    };

    install_error_handler();
    let s = Stream::default_gpu();
    let k = Kernels::new();
    let nn_i = n as i32;
    let mut c = Constants::new(&DeviceCsr::from_coo(graph, None), &reference);
    // the first epoch reads the norm partials of the initial positions; one
    // full partial plus zeros sums to the same
    let ng = n_groups(n);
    let mut norm = vec![0.0f32; ng];
    norm[0] = pos.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() as f32;
    let mut st = StepState {
        pos: Array::from_f32(&pos, &[nn_i, 2]),
        vel: Array::from_f32(&vec![0.0; 2 * n], &[nn_i, 2]),
        gains: Array::from_f32(&vec![1.0; 2 * n], &[nn_i, 2]),
        ext: Array::from_f32(&vec![half_span as f32; ng], &[ng as i32]),
        norm: Array::from_f32(&norm, &[ng as i32]),
    };
    let mut repulsion = if spline {
        Repulsion::Spline(SplineKernels::new(), SplineGrid::new(half_span, n, &s)?)
    } else {
        Repulsion::ThreeKernel(Grid::new(
            GridGeometry::for_extent(half_span, ni),
            n,
            ni,
            &s,
        )?)
    };

    let mut lmc_mlx = lmc.as_deref().map(|state| LmcMlx::new(state, None));
    let mut lmc_live = false;

    let lr = params.get_lr(n);
    let mut fp = [0.0f32; N_STEP_PARAMS];
    fp[1] = f(lr);
    fp[3] = TSNE_MIN_GAIN as f32;
    fp[4] = f(step_cap_from_lr(lr));
    fp[5] = TSNE_EPS as f32;
    fp[6] = dreams.map_or(1.0, |d| 1.0 / d.ref_norm()) as f32;
    fp[7] = dreams.map_or(1.0, |d| f(d.keep()));

    let mut last_span = half_span;
    let relabel_at = relabel_epoch(n, params);
    let mut order = None;
    for ep in 0..params.n_epochs {
        if ep > 0 && ep % GRID_CHECK_INTERVAL == 0 {
            eval_all(&[&st.ext], false)?;
            let span = st
                .ext
                .as_f32()?
                .iter()
                .fold(0.0f64, |a, &v| a.max(v as f64));
            let ahead = span + GRID_GROWTH_SAFETY * (span - last_span).max(0.0);
            last_span = span;
            let (n_boxes, half) = repulsion.geometry();
            if fft_grid_is_stale(ahead, n_boxes, half) {
                repulsion.rebuild(ahead, n, ni, &s)?;
            }
            if verbosity.normal_verbosity() && ep % 50 == 0 {
                println!(
                    "  Epoch {}/{} | extent = {:.1} | n_boxes = {}",
                    ep,
                    params.n_epochs,
                    span,
                    repulsion.geometry().0
                );
                if let (Some(dev), true) = (lmc_mlx.as_ref(), lmc_live) {
                    let (corr, radius) = dev.read_stats()?;
                    println!("    distance correlation {corr:.4} | RMS radius {radius:.2}");
                }
            }
        }

        if relabel_at == Some(ep) {
            let moved = relabel(&mut st, &mut c, graph, dreams.map(|_| &reference[..]))?;
            if let (Some(state), Some(dev)) = (lmc.as_deref(), lmc_mlx.as_mut()) {
                *dev = LmcMlx::new(state, Some(&moved));
                dev.refresh(state, &s)?;
            }
            order = Some(moved);
        }

        let exag = if ep < params.early_exag_iter {
            params.early_exag_factor
        } else {
            params.get_late_exag_factor()
        };
        fp[0] = f(exag);
        fp[2] = if ep < TSNE_MOMENTUM_SWITCH_ITER {
            TSNE_INITIAL_MOMENTUM
        } else {
            TSNE_FINAL_MOMENTUM
        } as f32;
        fp[8] = dreams.map_or(0.0, |d| f(d.step_coef(exag)));
        let fp_arr = Array::from_f32(&fp, &[N_STEP_PARAMS as i32]);

        let mut lmc_step = None;
        if let (Some(state), Some(dev)) = (lmc.as_deref_mut(), lmc_mlx.as_mut()) {
            // once early exaggeration is over
            let on = if ep < params.early_exag_iter {
                0.0
            } else {
                1.0
            };
            if let Some((weight, redrawn)) = state.next_epoch(ep, params.n_epochs, on) {
                if redrawn {
                    dev.refresh(state, &s)?;
                }
                lmc_step = Some((dev, weight));
            }
        }
        lmc_live = lmc_step.is_some();

        let next = epoch(
            &k,
            &repulsion,
            &c,
            &st,
            n,
            ni,
            dreams.is_some(),
            &fp_arr,
            lmc_step,
            &s,
        )?;
        // stay at most one epoch ahead of the device
        eval_all(
            &[&next.pos, &next.vel, &next.gains, &next.ext, &next.norm],
            true,
        )?;
        eval_all(&[&st.pos], false)?;
        st = next;
    }

    eval_all(&[&st.pos], false)?;
    let out = st.pos.as_f32()?;
    for i in 0..n {
        let p = &mut embd[order.as_ref().map_or(i, |o: &Vec<usize>| o[i])];
        p[0] = T::from(out[2 * i]).unwrap();
        p[1] = T::from(out[2 * i + 1]).unwrap();
    }
    drop(st);
    drop(repulsion);
    drop(lmc_mlx);
    clear_cache()
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten clusters in a square of half-width `radius`, recentred, from a
    /// fixed LCG. Same fixture as the cubecl tests.
    fn clustered(n: usize, radius: f64) -> Vec<f32> {
        let mut state = 7u64;
        let mut unif = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let centres: Vec<(f64, f64)> = (0..10)
            .map(|_| ((unif() * 2.0 - 1.0) * radius, (unif() * 2.0 - 1.0) * radius))
            .collect();
        let mut pts: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let (cx, cy) = centres[i % 10];
                (cx + (unif() - 0.5) * 4.0, cy + (unif() - 0.5) * 4.0)
            })
            .collect();
        let mx = pts.iter().map(|p| p.0).sum::<f64>() / n as f64;
        let my = pts.iter().map(|p| p.1).sum::<f64>() / n as f64;
        pts.iter_mut().for_each(|p| {
            p.0 -= mx;
            p.1 -= my;
        });
        pts.iter()
            .flat_map(|&(x, y)| [x as f32, y as f32])
            .collect()
    }

    /// Graph without edges.
    fn empty_graph(n: usize) -> CoordinateList<f32> {
        CoordinateList {
            row_indices: vec![],
            col_indices: vec![],
            values: vec![],
            n_samples: n,
        }
    }

    /// Every point linked to the ones 7 and 611 labels on, both ways, with
    /// weights that differ per edge.
    fn ring_graph(n: usize) -> CoordinateList<f32> {
        let mut graph = empty_graph(n);
        for i in 0..n {
            for d in [7, 611] {
                let j = (i + d) % n;
                let w = (1 + i % 5) as f32 / (10 * n) as f32;
                graph.row_indices.extend([i, j]);
                graph.col_indices.extend([j, i]);
                graph.values.extend([w, w]);
            }
        }
        graph
    }

    /// Relative errors of `Z` and of the forces against direct sums.
    fn repulsion_errors(spline: bool) -> (f64, f64) {
        let n = 2_000;
        let pos = clustered(n, 30.0);
        let half_span = pos.iter().fold(0.0f64, |a, &v| a.max(v.abs() as f64));
        let s = Stream::default_gpu();
        let k = Kernels::new();
        let repulsion = if spline {
            Repulsion::Spline(
                SplineKernels::new(),
                SplineGrid::new(half_span, n, &s).unwrap(),
            )
        } else {
            let geom = GridGeometry::for_extent(half_span, 3);
            Repulsion::ThreeKernel(Grid::new(geom, n, 3, &s).unwrap())
        };
        let (rep, zp) = repulsion
            .queue(&k, &Array::from_f32(&pos, &[n as i32, 2]), n, 3, &s)
            .unwrap();
        eval_all(&[&rep, &zp], false).unwrap();
        let rep = rep.as_f32().unwrap();
        let z: f64 = zp.as_f32().unwrap().iter().map(|&v| v as f64).sum::<f64>() - n as f64;

        let (mut z_ex, mut num, mut den) = (0.0f64, 0.0f64, 0.0f64);
        let mut f_ex = vec![(0.0f64, 0.0f64); n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let dx = (pos[2 * i] - pos[2 * j]) as f64;
                    let dy = (pos[2 * i + 1] - pos[2 * j + 1]) as f64;
                    let q = 1.0 / (1.0 + dx * dx + dy * dy);
                    z_ex += q;
                    f_ex[i].0 += q * q * dx;
                    f_ex[i].1 += q * q * dy;
                }
            }
        }
        for i in 0..n {
            let (rx, ry) = (f_ex[i].0 / z_ex, f_ex[i].1 / z_ex);
            let (gx, gy) = (rep[2 * i] as f64 / z, rep[2 * i + 1] as f64 / z);
            num += (gx - rx).powi(2) + (gy - ry).powi(2);
            den += rx * rx + ry * ry;
        }
        ((z - z_ex).abs() / z_ex, (num / den).sqrt())
    }

    #[test]
    fn test_mlx_repulsion_matches_direct() {
        for (spline, z_tol, f_tol) in [(false, 1e-2, 0.05), (true, 1e-3, 1e-2)] {
            let (z_err, f_err) = repulsion_errors(spline);
            assert!(z_err < z_tol, "spline {spline}: Z error {z_err:.3e}");
            assert!(f_err < f_tol, "spline {spline}: force error {f_err:.3e}");
        }
    }

    #[test]
    fn test_mlx_relabelled_step_matches_plain() {
        let n = 2_000;
        let pos = clustered(n, 30.0);
        let graph = ring_graph(n);
        let reference: Vec<f32> = pos.iter().rev().map(|v| 0.5 * v).collect();
        let s = Stream::default_gpu();
        let k = Kernels::new();
        let half_span = pos.iter().fold(0.0f64, |a, &v| a.max(v.abs() as f64));
        let rep = Repulsion::Spline(
            SplineKernels::new(),
            SplineGrid::new(half_span, n, &s).unwrap(),
        );
        let fp = [4.0, 50.0, 0.5, 0.01, 5.0, 1e-12, 0.01, 0.8, 0.1];
        let fp = Array::from_f32(&fp, &[N_STEP_PARAMS as i32]);
        let step = |moved: bool| {
            let mut c = Constants::new(&DeviceCsr::from_coo(&graph, None), &reference);
            let mut norm = vec![0.0f32; n_groups(n)];
            norm[0] = pos.iter().map(|v| v * v).sum();
            // distinct per point, so a mixed-up label shows
            let vel: Vec<f32> = (0..2 * n).map(|i| 1e-4 * i as f32).collect();
            let gains: Vec<f32> = (0..2 * n).map(|i| 1.0 + 1e-3 * i as f32).collect();
            let shape = [n as i32, 2];
            let mut st = StepState {
                pos: Array::from_f32(&pos, &shape),
                vel: Array::from_f32(&vel, &shape),
                gains: Array::from_f32(&gains, &shape),
                ext: Array::from_f32(&vec![0.0; n_groups(n)], &[n_groups(n) as i32]),
                norm: Array::from_f32(&norm, &[n_groups(n) as i32]),
            };
            let order = if moved {
                relabel(&mut st, &mut c, &graph, Some(&reference)).unwrap()
            } else {
                (0..n).collect()
            };
            let next = epoch(&k, &rep, &c, &st, n, 3, true, &fp, None, &s).unwrap();
            eval_all(&[&next.pos], false).unwrap();
            let out = next.pos.as_f32().unwrap();
            let mut back = vec![0.0f32; 2 * n];
            for (i, &old) in order.iter().enumerate() {
                back[2 * old] = out[2 * i];
                back[2 * old + 1] = out[2 * i + 1];
            }
            back
        };
        let (plain, moved) = (step(false), step(true));
        let largest_step = plain.iter().zip(&pos).map(|(a, b)| (a - b).abs());
        assert!(largest_step.fold(0.0, f32::max) > 0.1);
        for (a, b) in plain.iter().zip(&moved) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    /// Embedding after a short run, plain or with the term at a weight.
    fn short_run(spline: bool, weight: Option<f32>) -> Vec<Vec<f32>> {
        let n = 2_000;
        let mut embd: Vec<Vec<f32>> = clustered(n, 30.0).chunks(2).map(<[f32]>::to_vec).collect();
        let data = faer::Mat::from_fn(n, 3, |i, k| ((i * (k + 3)) % 101) as f32);
        let graph = ring_graph(n);
        let params = TsneOptimParams::<f32> {
            n_epochs: 60,
            early_exag_iter: 10,
            lr: Some(200.0),
            ..Default::default()
        };
        let opt = if spline {
            TsneOpt::FftSplineMlx
        } else {
            TsneOpt::Fft3KernelMlx
        };
        match weight {
            Some(w) => {
                let p = crate::utils::lmc::LmcParams::new(w, 1.0, 0.2, None, None);
                let mut lmc = LmcState::new(p, data.as_ref(), "euclidean", 1).unwrap();
                optimise_anchor_tsne_mlx(&mut embd, &params, &graph, &mut lmc, &opt, 0)
            }
            None if spline => optimise_fft_spline_tsne_mlx(&mut embd, &params, &graph, None, 0),
            None => optimise_fft3k_tsne_mlx(&mut embd, &params, &graph, None, 0),
        }
        .unwrap();
        embd
    }

    /// Largest coordinate difference between two embeddings.
    fn largest_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn test_mlx_anchor_run() {
        for spline in [false, true] {
            let plain = short_run(spline, None);
            let live = short_run(spline, Some(0.3));
            assert!(largest_diff(&plain, &live) > 1.0);
            // the bucketing of the three-kernel path is not bitwise reproducible
            if spline {
                assert_eq!(plain, short_run(spline, Some(0.0)));
                assert_eq!(live, short_run(spline, Some(0.3)));
            }
            for k in 0..2 {
                let mean = live.iter().map(|p| p[k] as f64).sum::<f64>() / live.len() as f64;
                assert!(mean.abs() < 1e-3, "spline {spline}: centroid {mean:e}");
            }
        }
    }

    #[test]
    fn test_mlx_optimiser_rejects_bad_input() {
        let params = TsneOptimParams::<f32>::default();
        let mut empty: Vec<Vec<f32>> = vec![];
        let res = optimise_fft3k_tsne_mlx(&mut empty, &params, &empty_graph(0), None, 0);
        assert!(matches!(res, Err(ManifoldsError::NoData)));

        let mut three_d = vec![vec![0.0f32; 3]; 4];
        let res = optimise_fft3k_tsne_mlx(&mut three_d, &params, &empty_graph(4), None, 0);
        assert!(matches!(
            res,
            Err(ManifoldsError::IncorrectDim { n_dim: 3 })
        ));

        let mut two_d = vec![vec![0.0f32; 2]; 4];
        let res = optimise_fft3k_tsne_mlx(&mut two_d, &params, &empty_graph(5), None, 0);
        assert!(matches!(
            res,
            Err(ManifoldsError::GraphSizeMismatch {
                n_graph: 5,
                n_embd: 4
            })
        ));
    }
}
