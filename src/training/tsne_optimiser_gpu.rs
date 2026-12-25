//! Device-resident FFT t-SNE optimiser, three-kernel and spline.
//!
//! The GPU twin of `optimise_fft3k_tsne`. Positions, momentum, gains and the
//! affinity graph live on the device; each epoch is a chain of launches with
//! no readback. The three-kernel variant runs the steps below; the spline one
//! replaces steps 1 to 4, see [`super::tsne_spline_gpu`]:
//!
//! 1. bucket points by grid box (`u32` atomics, then a scan and a scatter)
//! 2. splat a unit charge onto the zero-padded grid, one plane per box with
//!    `plane_sum` where the device has a fixed plane size, else one unit per
//!    node
//! 3. forward 2D FFT, multiply by the spectra of `q^2 dx` and `q^2 dy`,
//!    inverse 2D FFT with the two real outputs packed in one complex grid;
//!    `Z` is a sum over the charge spectrum, taken in the same launch
//! 4. gather the repulsive force per point
//! 5. attraction over the CSR graph fused with the gains / momentum update
//! 6. in anchor t-SNE, the distance-correlation step, see [`super::lmc_gpu`]
//! 7. recentre
//!
//! Large runs relabel the points once, see [`super::tsne_relabel`].
//!
//! The grid geometry is the CPU path's (`fft_grid_geometry`), zero-padded to
//! the next power of two, so both backends give comparable embeddings. The
//! embedding extent is read back every `GRID_CHECK_INTERVAL` epochs, and the
//! grid (with its kernel spectra, rebuilt on the device) is sized for the
//! extent expected at the next check, so points do not outrun it in between.
//!
//! Summation order inside a box follows the atomic bucketing, so results are
//! reproducible structurally but not bitwise.

#![allow(missing_docs)] // cubecl weirdness

use cubecl::prelude::*;
use cubecl::Device;
use cubecl_utils_rs::prelude::*;

use crate::data::structures::*;
use crate::prelude::*;
use crate::training::lmc_gpu::LmcGpu;
use crate::training::tsne_optimiser::*;
use crate::training::tsne_relabel::{layout_order, permute_pairs, relabel_epoch, DeviceCsr};
use crate::training::tsne_spline_gpu::SplineGrid;
use crate::utils::dreams::DreamsState;
use crate::utils::fft2d_gpu::{Fft2dPlan, FFT2D_MIN_N};
use crate::utils::lmc::LmcState;

////////////
// Consts //
////////////

/// Preferred workgroup width for the per-point and per-node kernels, before
/// device clamping. Rounded down to a power of two for the tree reductions.
const TSNE_GPU_WORKGROUP_SIZE: u32 = 256;

/// Epochs between extent readbacks.
const GRID_CHECK_INTERVAL: usize = 10;

/// Multiple of the extent growth over the last check interval that the grid
/// is sized ahead for. Sizing only for the current extent (the CPU rule, which
/// checks every epoch) let points outrun the grid between checks and
/// measurably shrank the final embedding.
const GRID_GROWTH_SAFETY: f64 = 1.5;

/////////////
// Helpers //
/////////////

/// Lagrange basis polynomial `k` on `ni` equispaced nodes in `[0, 1]`
/// (node `j` at `(j + 0.5) / ni`), evaluated at `t`.
///
/// ### Params
///
/// * `t` - Position inside the box, in `[0, 1]`
/// * `k` - Basis index
/// * `ni` - Interpolation nodes per box; comptime
///
/// ### Returns
///
/// The weight of node `k`.
#[cube]
fn lagrange_basis<F: Float + CubeElement>(t: F, k: u32, #[comptime] ni: u32) -> F {
    let inv = F::new(1.0_f32) / F::cast_from(ni);
    let half = F::new(0.5_f32);
    let sk = (F::cast_from(k) + half) * inv;
    let mut num = F::new(1.0_f32);
    let mut den = F::new(1.0_f32);
    #[unroll]
    for j in 0..ni {
        if j != k {
            let sj = (F::cast_from(j) + half) * inv;
            num *= t - sj;
            den *= sk - sj;
        }
    }
    num / den
}

/// Tree sum over a workgroup's shared buffer. All units must call it.
///
/// ### Params
///
/// * `sh` - Shared buffer of `wg` values, reduced in place into `sh[0]`
/// * `u` - Unit index
/// * `log2_wg` - `log2(wg)`; comptime, `wg` a power of two
#[cube]
pub(crate) fn workgroup_sum<F: Float + CubeElement>(
    sh: &mut Shared<[F]>,
    u: u32,
    #[comptime] log2_wg: u32,
) {
    sync_cube();
    #[unroll]
    for k in 0..log2_wg {
        let s = (1u32 << log2_wg) >> (k + 1);
        if u < s {
            let v = sh[(u + s) as usize];
            sh[u as usize] += v;
        }
        sync_cube();
    }
}

/// Tree max over a workgroup's shared buffer. All units must call it.
///
/// ### Params
///
/// * `sh` - Shared buffer of `wg` values, reduced in place into `sh[0]`
/// * `u` - Unit index
/// * `log2_wg` - `log2(wg)`; comptime, `wg` a power of two
#[cube]
fn workgroup_max<F: Float + CubeElement>(sh: &mut Shared<[F]>, u: u32, #[comptime] log2_wg: u32) {
    sync_cube();
    #[unroll]
    for k in 0..log2_wg {
        let s = (1u32 << log2_wg) >> (k + 1);
        if u < s {
            let a = sh[u as usize];
            let b = sh[(u + s) as usize];
            sh[u as usize] = F::max(a, b);
        }
        sync_cube();
    }
}

/////////////
// Kernels //
/////////////

/// Box assignment, Lagrange weights and in-box slot for every point.
///
/// ### Params
///
/// * `pos` - Interleaved positions `[2n]`
/// * `box_id` - Output box index `by * nb + bx` `[n]`
/// * `slot` - Output rank of the point inside its box `[n]`
/// * `wx` - Output x weights `[n * ni]`
/// * `wy` - Output y weights `[n * ni]`
/// * `box_count` - Per-box counters `[nb^2]`, zero on entry
/// * `n` - Number of points
/// * `nb` - Boxes per dimension
/// * `coord_min` - Lower grid edge
/// * `box_width` - Box width
/// * `ni` - Interpolation nodes per box; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_prep<F: Float + CubeElement + LaunchArg>(
    pos: &Tensor<F>,
    box_id: &mut Tensor<u32>,
    slot: &mut Tensor<u32>,
    wx: &mut Tensor<F>,
    wy: &mut Tensor<F>,
    box_count: &Tensor<Atomic<u32>>,
    n: u32,
    nb: u32,
    coord_min: F,
    box_width: F,
    #[comptime] ni: u32,
    #[comptime] wg: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if i >= n {
        terminate!();
    }
    let top = F::cast_from(nb - 1u32);
    let zero = F::new(0.0_f32);

    let rx = (pos[(2u32 * i) as usize] - coord_min) / box_width;
    let ry = (pos[(2u32 * i + 1u32) as usize] - coord_min) / box_width;
    let fx = F::max(F::min(F::floor(rx), top), zero);
    let fy = F::max(F::min(F::floor(ry), top), zero);
    // clamped: a point past the grid edge between extent checks snaps to the
    // edge instead of extrapolating the interpolation weights
    let one = F::new(1.0_f32);
    let tx = F::max(F::min(rx - fx, one), zero);
    let ty = F::max(F::min(ry - fy, one), zero);

    #[unroll]
    for k in 0..ni {
        wx[(i * ni + k) as usize] = lagrange_basis::<F>(tx, k, ni);
        wy[(i * ni + k) as usize] = lagrange_basis::<F>(ty, k, ni);
    }

    let b = u32::cast_from(fy) * nb + u32::cast_from(fx);
    box_id[i as usize] = b;
    slot[i as usize] = box_count[b as usize].fetch_add(1u32);
}

/// Exclusive scan of the box counts into box starts, resetting the counts.
///
/// Runs as a single workgroup; each unit owns a contiguous chunk.
///
/// ### Params
///
/// * `box_count` - Per-box counters `[len]`, zeroed on exit
/// * `box_start` - Output exclusive prefix `[len + 1]`
/// * `len` - Number of boxes
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_scan(
    box_count: &Tensor<Atomic<u32>>,
    box_start: &mut Tensor<u32>,
    len: u32,
    #[comptime] wg: u32,
) {
    let mut sh = Shared::<[u32]>::new_slice(wg as usize);
    let u = UNIT_POS_X;
    // spelled out: `div_ceil` is not part of the cubecl expansion
    #[allow(clippy::manual_div_ceil)]
    let chunk = (len + wg - 1u32) / wg;
    let lo = u * chunk;
    let mut hi = lo + chunk;
    if hi > len {
        hi = len;
    }

    let mut acc = 0u32;
    let mut b: u32 = lo;
    while b < hi {
        acc += box_count[b as usize].load();
        b += 1u32;
    }
    sh[u as usize] = acc;
    sync_cube();

    if u == 0u32 {
        let mut run = 0u32;
        for k in 0..wg {
            let v = sh[k as usize];
            sh[k as usize] = run;
            run += v;
        }
        box_start[len as usize] = run;
    }
    sync_cube();

    let mut run: u32 = sh[u as usize];
    let mut b: u32 = lo;
    while b < hi {
        let c = box_count[b as usize].load();
        box_start[b as usize] = run;
        run += c;
        box_count[b as usize].store(0u32);
        b += 1u32;
    }
}

/// Scatter point indices into box order.
///
/// ### Params
///
/// * `box_id` - Box per point `[n]`
/// * `slot` - Rank inside the box `[n]`
/// * `box_start` - Box starts `[nb^2 + 1]`
/// * `order` - Output point indices grouped by box `[n]`
/// * `n` - Number of points
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_scatter(
    box_id: &Tensor<u32>,
    slot: &Tensor<u32>,
    box_start: &Tensor<u32>,
    order: &mut Tensor<u32>,
    n: u32,
    #[comptime] wg: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if i >= n {
        terminate!();
    }
    let b = box_id[i as usize];
    let dst = box_start[b as usize] + slot[i as usize];
    order[dst as usize] = i;
}

/// Unit-charge splat onto the zero-padded FFT grid, one unit per element.
///
/// Node `(gy, gx)` lies in box `(gy / ni, gx / ni)` and sums the weights of
/// that box's points. Elements outside the `m x m` corner are zeroed.
///
/// ### Params
///
/// * `order` - Point indices grouped by box `[n]`
/// * `box_start` - Box starts `[nb^2 + 1]`
/// * `wx` - X weights `[n * ni]`
/// * `wy` - Y weights `[n * ni]`
/// * `g_re` - Output grid, real `[n_fft^2]`
/// * `g_im` - Output grid, imaginary, zeroed `[n_fft^2]`
/// * `nb` - Boxes per dimension
/// * `n_fft` - Grid side; comptime
/// * `ni` - Interpolation nodes per box; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_splat<F: Float + CubeElement>(
    order: &Tensor<u32>,
    box_start: &Tensor<u32>,
    wx: &Tensor<F>,
    wy: &Tensor<F>,
    g_re: &mut Tensor<F>,
    g_im: &mut Tensor<F>,
    nb: u32,
    #[comptime] n_fft: u32,
    #[comptime] ni: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= n_fft * n_fft {
        terminate!();
    }
    let gy = idx / n_fft;
    let gx = idx % n_fft;
    let m = nb * ni;

    let mut acc = F::new(0.0_f32);
    if gy < m && gx < m {
        let b = (gy / ni) * nb + gx / ni;
        let iy = gy % ni;
        let ix = gx % ni;
        let mut p = box_start[b as usize];
        let end = box_start[(b + 1u32) as usize];
        while p < end {
            let pt = order[p as usize];
            acc += wy[(pt * ni + iy) as usize] * wx[(pt * ni + ix) as usize];
            p += 1u32;
        }
    }
    g_re[idx as usize] = acc;
    g_im[idx as usize] = F::new(0.0_f32);
}

/// Zero the parts of the FFT grid the plane splat does not write: the real
/// part outside the `m x m` corner and the whole imaginary part.
///
/// ### Params
///
/// * `g_re` - Grid, real `[n_fft^2]`
/// * `g_im` - Grid, imaginary `[n_fft^2]`
/// * `m` - Grid nodes per dimension inside the corner
/// * `n_fft` - Grid side; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_splat_clear<F: Float + CubeElement>(
    g_re: &mut Tensor<F>,
    g_im: &mut Tensor<F>,
    m: u32,
    #[comptime] n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= n_fft * n_fft {
        terminate!();
    }
    if idx / n_fft >= m || idx % n_fft >= m {
        g_re[idx as usize] = F::new(0.0_f32);
    }
    g_im[idx as usize] = F::new(0.0_f32);
}

/// Unit-charge splat, one plane-wide cube per box. Lanes stride over the
/// box's points, so each point's weights are read once rather than once per
/// grid node, keep all `ni^2` node sums in registers, and reduce them with
/// `plane_sum`. Writes the `m x m` corner of the real grid only, see
/// [`fn@tsne3k_splat_clear`]. The cube must be exactly one plane.
///
/// ### Params
///
/// * `order` - Point indices grouped by box `[n]`
/// * `box_start` - Box starts `[nb^2 + 1]`
/// * `wx` - X weights `[n * ni]`
/// * `wy` - Y weights `[n * ni]`
/// * `g_re` - Output grid, real `[n_fft^2]`
/// * `nb` - Boxes per dimension
/// * `n_fft` - Grid side; comptime
/// * `ni` - Interpolation nodes per box; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_splat_plane<F: Float + CubeElement>(
    order: &Tensor<u32>,
    box_start: &Tensor<u32>,
    wx: &Tensor<F>,
    wy: &Tensor<F>,
    g_re: &mut Tensor<F>,
    nb: u32,
    #[comptime] n_fft: u32,
    #[comptime] ni: u32,
) {
    let b = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    if b >= nb * nb {
        terminate!();
    }
    let lane = UNIT_POS_X;
    let mut acc = Array::<F>::new((ni * ni) as usize);
    #[unroll]
    for k in 0..ni * ni {
        acc[k as usize] = F::new(0.0_f32);
    }
    let end = box_start[(b + 1u32) as usize];
    let mut p = box_start[b as usize] + lane;
    while p < end {
        let pt = order[p as usize];
        #[unroll]
        for iy in 0..ni {
            let w_y = wy[(pt * ni + iy) as usize];
            #[unroll]
            for ix in 0..ni {
                acc[(iy * ni + ix) as usize] += w_y * wx[(pt * ni + ix) as usize];
            }
        }
        p += PLANE_DIM;
    }
    let row0 = (b / nb) * ni;
    let col0 = (b % nb) * ni;
    #[unroll]
    for k in 0..ni * ni {
        let v = plane_sum(acc[k as usize]);
        if lane == 0u32 {
            g_re[((row0 + k / ni) * n_fft + col0 + k % ni) as usize] = v;
        }
    }
}

/// Multiply the charge spectrum by the two force kernels, packed into one
/// complex grid, and sum `Z` over the spectrum.
///
/// Both products have a real inverse, so `W K_x + i W K_y` inverts to
/// `F_x + i F_y`. By Parseval, `Z = sum |W|^2 K_q` with `K_q` the real spectrum
/// of `q` centred on offset zero. Elementwise, so it works the same on the
/// transposed spectra the FFT plan hands over.
///
/// ### Params
///
/// * `g_re` - Charge spectrum, real `[n_fft^2]`
/// * `g_im` - Charge spectrum, imaginary
/// * `k_re` - Kernel spectra, real `[3 * n_fft^2]`
/// * `k_im` - Kernel spectra, imaginary; the part of `q` is zero and not read
/// * `p_re` - Output product, real `[n_fft^2]`
/// * `p_im` - Output product, imaginary
/// * `z_partial` - Output per-cube partial of `Z`, self terms included
///   `[n_cubes]`
/// * `nn` - `n_fft^2`; comptime
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_hadamard<F: Float + CubeElement>(
    g_re: &Tensor<F>,
    g_im: &Tensor<F>,
    k_re: &Tensor<F>,
    k_im: &Tensor<F>,
    p_re: &mut Tensor<F>,
    p_im: &mut Tensor<F>,
    z_partial: &mut Tensor<F>,
    #[comptime] nn: u32,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let idx = cube * wg + u;

    let mut z = F::new(0.0_f32);
    if idx < nn {
        let wr = g_re[idx as usize];
        let wi = g_im[idx as usize];
        let kxr = k_re[(nn + idx) as usize];
        let kxi = k_im[(nn + idx) as usize];
        let kyr = k_re[(2u32 * nn + idx) as usize];
        let kyi = k_im[(2u32 * nn + idx) as usize];

        let ar = wr * kxr - wi * kxi;
        let ai = wr * kxi + wi * kxr;
        let br = wr * kyr - wi * kyi;
        let bi = wr * kyi + wi * kyr;

        // A + i B
        p_re[idx as usize] = ar - bi;
        p_im[idx as usize] = ai + br;
        z = (wr * wr + wi * wi) * k_re[idx as usize];
    }
    sh[u as usize] = z;
    workgroup_sum::<F>(&mut sh, u, log2_wg);
    if u == 0u32 {
        z_partial[cube as usize] = sh[0usize];
    }
}

/// Gather the raw repulsive force per point from the convolved grid.
///
/// ### Params
///
/// * `p_re` - Convolution with `q^2 dx` `[n_fft^2]`
/// * `p_im` - Convolution with `q^2 dy` `[n_fft^2]`
/// * `box_id` - Box per point `[n]`
/// * `wx` - X weights `[n * ni]`
/// * `wy` - Y weights `[n * ni]`
/// * `rep` - Output raw repulsion `sum_j q^2 (y_i - y_j)` `[2n]`
/// * `n` - Number of points
/// * `nb` - Boxes per dimension
/// * `n_fft` - Grid side; comptime
/// * `ni` - Interpolation nodes per box; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_gather<F: Float + CubeElement>(
    p_re: &Tensor<F>,
    p_im: &Tensor<F>,
    box_id: &Tensor<u32>,
    wx: &Tensor<F>,
    wy: &Tensor<F>,
    rep: &mut Tensor<F>,
    n: u32,
    nb: u32,
    #[comptime] n_fft: u32,
    #[comptime] ni: u32,
    #[comptime] wg: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if i >= n {
        terminate!();
    }
    let m = nb * ni;
    let b = box_id[i as usize];
    let by = b / nb;
    let bx = b % nb;
    let mut fx = F::new(0.0_f32);
    let mut fy = F::new(0.0_f32);
    #[unroll]
    for iy in 0..ni {
        let w_y = wy[(i * ni + iy) as usize];
        let row = (m + by * ni + iy) * n_fft + m + bx * ni;
        #[unroll]
        for ix in 0..ni {
            let w = w_y * wx[(i * ni + ix) as usize];
            let o = row + ix;
            fx += w * p_re[o as usize];
            fy += w * p_im[o as usize];
        }
    }
    rep[(2u32 * i) as usize] = fx;
    rep[(2u32 * i + 1u32) as usize] = fy;
}

/// Attraction over the CSR graph fused with the gains / momentum step.
///
/// Every workgroup first reduces the `Z` partials itself, which saves a
/// launch. Positions are ping-ponged because the attraction reads neighbours.
/// Also writes a per-workgroup partial of the new positions for the
/// recentring. With `dreams`, each workgroup also reduces the `||Y||^2`
/// partials into the DREAMS scale `alpha` and applies the DREAMS step after
/// the step cap (see `crate::utils::dreams`).
///
/// ### Params
///
/// * `pos_in` - Positions before the step `[2n]`
/// * `pos_out` - Positions after the step `[2n]`
/// * `vel` - Momentum buffer `[2n]`, updated
/// * `gains` - Adaptive gains `[2n]`, updated
/// * `rep` - Raw repulsion `[2n]`
/// * `z_partial` - Partials of `Z`, self terms included `[n_zp]`
/// * `indptr` - CSR row pointers `[n + 1]`
/// * `indices` - CSR neighbours `[nnz]`
/// * `values` - CSR affinities `[nnz]`
/// * `mean_partial` - Output per-cube position sums `[2 * n_cubes]`
/// * `reference` - Centred DREAMS reference `[2n]`; read only with `dreams`
/// * `norm_partial` - Partials of `||Y||^2` for `pos_in` `[n_np]`; read only
///   with `dreams`
/// * `n` - Number of points
/// * `n_zp` - Number of `Z` partials
/// * `n_np` - Number of norm partials
/// * `exag` - Exaggeration factor
/// * `lr` - Learning rate
/// * `momentum` - Momentum
/// * `min_gain` - Gain floor
/// * `max_step` - Step norm cap
/// * `z_floor` - `Z` below this is replaced by 1
/// * `inv_ref_norm` - `1 / ||Y_e||_F`
/// * `dreams_keep` - `1 - lambda`, the factor on the t-SNE step
/// * `dreams_coef` - Regulariser step coefficient
/// * `dreams` - Apply the DREAMS step; comptime
/// * `plane_rows` - Walk the CSR one row per plane, lanes striding the edges;
///   needs a single device plane size dividing `wg`; comptime
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_update<F: Float + CubeElement + LaunchArg>(
    pos_in: &Tensor<F>,
    pos_out: &mut Tensor<F>,
    vel: &mut Tensor<F>,
    gains: &mut Tensor<F>,
    rep: &Tensor<F>,
    z_partial: &Tensor<F>,
    indptr: &Tensor<u32>,
    indices: &Tensor<u32>,
    values: &Tensor<F>,
    mean_partial: &mut Tensor<F>,
    reference: &Tensor<F>,
    norm_partial: &Tensor<F>,
    n: u32,
    n_zp: u32,
    n_np: u32,
    exag: F,
    lr: F,
    momentum: F,
    min_gain: F,
    max_step: F,
    z_floor: F,
    inv_ref_norm: F,
    dreams_keep: F,
    dreams_coef: F,
    #[comptime] dreams: bool,
    #[comptime] plane_rows: bool,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh = Shared::<[F]>::new_slice(wg as usize);
    let mut sh2 = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let i = cube * wg + u;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut zacc = zero;
    let mut k = u;
    while k < n_zp {
        zacc += z_partial[k as usize];
        k += wg;
    }
    sh[u as usize] = zacc;
    workgroup_sum::<F>(&mut sh, u, log2_wg);
    // drop the self terms q_ii = 1
    let z_raw = sh[0usize] - F::cast_from(n);
    let z = if z_raw > z_floor { z_raw } else { one };
    sync_cube();

    let mut alpha = zero;
    if dreams {
        let mut nacc = zero;
        let mut k = u;
        while k < n_np {
            nacc += norm_partial[k as usize];
            k += wg;
        }
        sh[u as usize] = nacc;
        workgroup_sum::<F>(&mut sh, u, log2_wg);
        alpha = F::sqrt(sh[0usize]) * inv_ref_norm;
        sync_cube();
    }

    let mut px = zero;
    let mut py = zero;
    if i < n {
        px = pos_in[(2u32 * i) as usize];
        py = pos_in[(2u32 * i + 1u32) as usize];
    }

    let mut att_x = zero;
    let mut att_y = zero;
    if plane_rows {
        // one row at a time per plane: the lanes stride the row's edges so
        // the CSR reads are coalesced, and lane r keeps row r
        let lane = UNIT_POS_PLANE;
        let row0 = i - lane;
        for r in 0..PLANE_DIM {
            let row = row0 + r;
            if row >= n {
                break;
            }
            let rx = plane_shuffle(px, r);
            let ry = plane_shuffle(py, r);
            let mut ax = zero;
            let mut ay = zero;
            let end = indptr[(row + 1u32) as usize];
            let mut e = indptr[row as usize] + lane;
            while e < end {
                let j = indices[e as usize];
                let dx = rx - pos_in[(2u32 * j) as usize];
                let dy = ry - pos_in[(2u32 * j + 1u32) as usize];
                let f = values[e as usize] / (one + dx * dx + dy * dy);
                ax += f * dx;
                ay += f * dy;
                e += PLANE_DIM;
            }
            let sx = plane_sum(ax);
            let sy = plane_sum(ay);
            if lane == r {
                att_x = sx;
                att_y = sy;
            }
        }
    } else if i < n {
        // two split accumulators keep two neighbour gathers in flight
        let mut ax0 = zero;
        let mut ay0 = zero;
        let mut ax1 = zero;
        let mut ay1 = zero;
        let start = indptr[i as usize];
        let end = indptr[(i + 1u32) as usize];
        let mut e = start;
        while e + 1u32 < end {
            let j0 = indices[e as usize];
            let j1 = indices[(e + 1u32) as usize];
            let dx0 = px - pos_in[(2u32 * j0) as usize];
            let dy0 = py - pos_in[(2u32 * j0 + 1u32) as usize];
            let dx1 = px - pos_in[(2u32 * j1) as usize];
            let dy1 = py - pos_in[(2u32 * j1 + 1u32) as usize];
            let f0 = values[e as usize] / (one + dx0 * dx0 + dy0 * dy0);
            let f1 = values[(e + 1u32) as usize] / (one + dx1 * dx1 + dy1 * dy1);
            ax0 += f0 * dx0;
            ay0 += f0 * dy0;
            ax1 += f1 * dx1;
            ay1 += f1 * dy1;
            e += 2u32;
        }
        if e < end {
            let j = indices[e as usize];
            let dx = px - pos_in[(2u32 * j) as usize];
            let dy = py - pos_in[(2u32 * j + 1u32) as usize];
            let f = values[e as usize] / (one + dx * dx + dy * dy);
            ax0 += f * dx;
            ay0 += f * dy;
        }
        att_x = ax0 + ax1;
        att_y = ay0 + ay1;
    }

    let mut new_x = zero;
    let mut new_y = zero;
    if i < n {
        let gx = exag * att_x - rep[(2u32 * i) as usize] / z;
        let gy = exag * att_y - rep[(2u32 * i + 1u32) as usize] / z;

        let ix = (2u32 * i) as usize;
        let iy = (2u32 * i + 1u32) as usize;
        let mut ux = vel[ix];
        let mut uy = vel[iy];
        let mut g_x = gains[ix];
        let mut g_y = gains[iy];

        // Jacobs gains: grow when gradient and update disagree in sign. Not
        // written as `bool != bool`, which the MSL backend cannot emit
        let flip_x = select(gx > zero, ux <= zero, ux > zero);
        let flip_y = select(gy > zero, uy <= zero, uy > zero);
        if flip_x {
            g_x += F::new(0.2_f32);
        } else {
            g_x *= F::new(0.8_f32);
        }
        if flip_y {
            g_y += F::new(0.2_f32);
        } else {
            g_y *= F::new(0.8_f32);
        }
        g_x = F::max(g_x, min_gain);
        g_y = F::max(g_y, min_gain);

        ux = momentum * ux - lr * g_x * gx;
        uy = momentum * uy - lr * g_y * gy;
        let step_sq = ux * ux + uy * uy;
        if step_sq > max_step * max_step {
            let scale = max_step / F::sqrt(step_sq);
            ux *= scale;
            uy *= scale;
        }

        vel[ix] = ux;
        vel[iy] = uy;
        gains[ix] = g_x;
        gains[iy] = g_y;
        if dreams {
            new_x = px + dreams_keep * ux - dreams_coef * (px - alpha * reference[ix]);
            new_y = py + dreams_keep * uy - dreams_coef * (py - alpha * reference[iy]);
        } else {
            new_x = px + ux;
            new_y = py + uy;
        }
        pos_out[ix] = new_x;
        pos_out[iy] = new_y;
    }

    sh[u as usize] = new_x;
    sh2[u as usize] = new_y;
    workgroup_sum::<F>(&mut sh, u, log2_wg);
    workgroup_sum::<F>(&mut sh2, u, log2_wg);
    if u == 0u32 {
        mean_partial[(2u32 * cube) as usize] = sh[0usize];
        mean_partial[(2u32 * cube + 1u32) as usize] = sh2[0usize];
    }
}

/// Recentre the embedding on the origin and record the extent and `||Y||^2`.
///
/// Every workgroup reduces the position partials itself, then shifts its own
/// points and writes the largest absolute coordinate it holds and the sum of
/// their squared coordinates (the DREAMS scale for the next epoch).
///
/// ### Params
///
/// * `pos` - Positions `[2n]`, shifted in place
/// * `mean_partial` - Per-cube position sums `[2 * n_mp]`
/// * `extent_partial` - Output per-cube max absolute coordinate `[n_cubes]`
/// * `norm_partial` - Output per-cube sum of `x^2 + y^2` `[n_cubes]`
/// * `n` - Number of points
/// * `n_mp` - Number of position partials
/// * `inv_n` - `1 / n`
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_recentre<F: Float + CubeElement + LaunchArg>(
    pos: &mut Tensor<F>,
    mean_partial: &Tensor<F>,
    extent_partial: &mut Tensor<F>,
    norm_partial: &mut Tensor<F>,
    n: u32,
    n_mp: u32,
    inv_n: F,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh = Shared::<[F]>::new_slice(wg as usize);
    let mut sh2 = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let i = cube * wg + u;
    let zero = F::new(0.0_f32);

    let mut sx = zero;
    let mut sy = zero;
    let mut k = u;
    while k < n_mp {
        sx += mean_partial[(2u32 * k) as usize];
        sy += mean_partial[(2u32 * k + 1u32) as usize];
        k += wg;
    }
    sh[u as usize] = sx;
    sh2[u as usize] = sy;
    workgroup_sum::<F>(&mut sh, u, log2_wg);
    workgroup_sum::<F>(&mut sh2, u, log2_wg);
    let mx = sh[0usize] * inv_n;
    let my = sh2[0usize] * inv_n;
    sync_cube();

    let mut ext = zero;
    let mut sq = zero;
    if i < n {
        let x = pos[(2u32 * i) as usize] - mx;
        let y = pos[(2u32 * i + 1u32) as usize] - my;
        pos[(2u32 * i) as usize] = x;
        pos[(2u32 * i + 1u32) as usize] = y;
        ext = F::max(F::abs(x), F::abs(y));
        sq = x * x + y * y;
    }
    sh[u as usize] = ext;
    sh2[u as usize] = sq;
    workgroup_max::<F>(&mut sh, u, log2_wg);
    workgroup_sum::<F>(&mut sh2, u, log2_wg);
    if u == 0u32 {
        extent_partial[cube as usize] = sh[0usize];
        norm_partial[cube as usize] = sh2[0usize];
    }
}

/// Spatial three-kernel grid for the spectrum rebuild, pre-scaled by
/// `1 / n_fft^2`.
///
/// Element `(r, c)` of the two force kernels holds the kernel at offset
/// `((c - m) h, (r - m) h)` for `1 <= r, c <= 2m - 1`, zero elsewhere. `q` is
/// wrapped around offset zero at `(0, 0)` instead, which makes its spectrum
/// real.
///
/// ### Params
///
/// * `k_re` - Output `[3 * n_fft^2]`
/// * `k_im` - Output, zeroed
/// * `m` - Grid nodes per dimension
/// * `h` - Node spacing
/// * `scale` - `1 / n_fft^2`
/// * `n_fft` - Grid side; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne3k_kernel_fill<F: Float + CubeElement + LaunchArg>(
    k_re: &mut Tensor<F>,
    k_im: &mut Tensor<F>,
    m: u32,
    h: F,
    scale: F,
    #[comptime] n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    let nn = n_fft * n_fft;
    if idx >= 3u32 * nn {
        terminate!();
    }
    let t = idx / nn;
    let rem = idx % nn;
    let mut r = rem / n_fft;
    let mut c = rem % n_fft;
    if t == 0u32 {
        r = (r + m) % n_fft;
        c = (c + m) % n_fft;
    }

    let mut v = F::new(0.0_f32);
    if r >= 1u32 && r < 2u32 * m && c >= 1u32 && c < 2u32 * m {
        let dx = (F::cast_from(c) - F::cast_from(m)) * h;
        let dy = (F::cast_from(r) - F::cast_from(m)) * h;
        let q = F::new(1.0_f32) / (F::new(1.0_f32) + dx * dx + dy * dy);
        if t == 0u32 {
            v = q;
        } else if t == 1u32 {
            v = q * q * dx;
        } else {
            v = q * q * dy;
        }
    }
    k_re[idx as usize] = v * scale;
    k_im[idx as usize] = F::new(0.0_f32);
}

//////////////
// Geometry //
//////////////

/// Grid geometry for the GPU path.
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
    /// Same box count and half-width as the CPU path; the FFT side is the
    /// next power of two that fits the zero-padded `2 m` nodes.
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
            n_fft: (2 * ni * n_boxes).next_power_of_two().max(FFT2D_MIN_N),
            n_boxes,
            half,
        }
    }

    /// Box width in embedding units.
    fn box_width(&self) -> f64 {
        2.0 * self.half / self.n_boxes as f64
    }
}

//////////////////
// Device state //
//////////////////

/// Buffers whose size depends on the FFT grid.
struct GridBuffers<T: ManifoldsFloatGpu> {
    /// Geometry the buffers were built for
    geom: GridGeometry,
    /// Interpolation nodes per box
    ni: usize,
    /// FFT plan for the charges and the packed inverse transform
    plan_1: Fft2dPlan,
    /// Batched FFT plan for the three kernel spectra
    plan_3: Fft2dPlan,
    /// Per-box counters `[nb^2]`
    box_count: GpuTensor<u32>,
    /// Box starts `[nb^2 + 1]`
    box_start: GpuTensor<u32>,
    /// Charge grid, real `[n_fft^2]`; clobbered by the forward transform
    g_re: GpuTensor<T>,
    /// Charge grid, imaginary
    g_im: GpuTensor<T>,
    /// Packed spectrum product, transposed, real `[n_fft^2]`; clobbered by
    /// the inverse transform
    p_re: GpuTensor<T>,
    /// Packed spectrum product, imaginary
    p_im: GpuTensor<T>,
    /// Kernel spectra, transposed, real `[3 * n_fft^2]`
    k_re: GpuTensor<T>,
    /// Kernel spectra, imaginary
    k_im: GpuTensor<T>,
    /// Transform output, real `[3 * n_fft^2]`: the transposed charge
    /// spectrum, then the convolved grid, and the spatial kernels during a
    /// rebuild
    tmp_re: GpuTensor<T>,
    /// Transform output, imaginary
    tmp_im: GpuTensor<T>,
    /// Partials of `Z` `[n_zp]`
    z_partial: GpuTensor<T>,
    /// Number of cubes in `cubes_grid`, one `Z` partial each
    n_zp: usize,
    /// One cube per `wg` grid elements
    cubes_grid: CubeCount,
    /// One plane-wide cube per box and the plane width, when the device has
    /// a fixed plane size for [`tsne3k_splat_plane`]; `None` falls back to
    /// [`tsne3k_splat`]
    splat_plane: Option<(CubeCount, u32)>,
    /// One cube per `wg` elements of the three kernels
    cubes_kernel: CubeCount,
}

/// Plan a 1D-over-2D grid with one unit per element.
///
/// ### Params
///
/// * `kernel` - Kernel name for errors
/// * `total` - Number of elements
/// * `wg` - Workgroup width
/// * `limits` - Device limits
///
/// ### Returns
///
/// The cube count and the number of cubes in it.
pub(crate) fn plan_cubes(
    kernel: &'static str,
    total: usize,
    wg: u32,
    limits: &GpuLimits,
) -> Result<(CubeCount, usize), ManifoldsError> {
    let (gx, gy) = grid_2d((total as u32).div_ceil(wg), limits)?;
    Ok((
        checked_cube_count(kernel, gx, gy, 1, limits)?,
        (gx * gy) as usize,
    ))
}

impl<T: ManifoldsFloatGpu> GridBuffers<T> {
    /// Allocate grid buffers and compute the kernel spectra on the device.
    ///
    /// ### Params
    ///
    /// * `geom` - Grid geometry
    /// * `ni` - Interpolation nodes per box
    /// * `wg` - Workgroup width
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The buffers, spectra ready.
    fn new(
        geom: GridGeometry,
        ni: usize,
        wg: u32,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let nf = geom.n_fft;
        let nn = nf * nf;
        let nb2 = geom.n_boxes * geom.n_boxes;
        let (cubes_grid, n_zp) = plan_cubes("tsne3k_splat", nn, wg, limits)?;
        let (cubes_kernel, _) = plan_cubes("tsne3k_kernel_fill", 3 * nn, wg, limits)?;
        let plane = limits.plane_size_max;
        let splat_plane = if plane_uniform(plane, limits) {
            let (cubes, _) = plan_cubes("tsne3k_splat_plane", nb2 * plane as usize, plane, limits)?;
            Some((cubes, plane))
        } else {
            None
        };

        let bufs = Self {
            geom,
            ni,
            plan_1: Fft2dPlan::new(nf, 1, limits)?,
            plan_3: Fft2dPlan::new(nf, 3, limits)?,
            box_count: GpuTensor::from_slice(&vec![0u32; nb2], vec![nb2], client)?,
            box_start: GpuTensor::empty(vec![nb2 + 1], client)?,
            g_re: GpuTensor::empty(vec![nn], client)?,
            g_im: GpuTensor::empty(vec![nn], client)?,
            p_re: GpuTensor::empty(vec![nn], client)?,
            p_im: GpuTensor::empty(vec![nn], client)?,
            k_re: GpuTensor::empty(vec![3 * nn], client)?,
            k_im: GpuTensor::empty(vec![3 * nn], client)?,
            tmp_re: GpuTensor::empty(vec![3 * nn], client)?,
            tmp_im: GpuTensor::empty(vec![3 * nn], client)?,
            z_partial: GpuTensor::empty(vec![n_zp], client)?,
            n_zp,
            cubes_grid,
            cubes_kernel,
            splat_plane,
        };

        let m = geom.n_boxes * ni;
        let h = geom.box_width() / ni as f64;
        unsafe {
            tsne3k_kernel_fill::launch_unchecked::<T>(
                client,
                bufs.cubes_kernel.clone(),
                CubeDim::new_1d(wg),
                bufs.tmp_re.into_tensor_arg(),
                bufs.tmp_im.into_tensor_arg(),
                m as u32,
                T::from_f64(h).unwrap(),
                T::from_f64(1.0 / nn as f64).unwrap(),
                nf as u32,
                wg,
            );
        }
        bufs.plan_3.forward_transposed(
            client,
            &bufs.tmp_re,
            &bufs.tmp_im,
            &bufs.k_re,
            &bufs.k_im,
            nf,
        );

        Ok(bufs)
    }

    /// Enqueue the repulsion for the positions in `pos_a`: bucketing, splat,
    /// convolution and gather. Leaves the raw forces in `rep` and the `Z`
    /// partials in `z_partial`.
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    /// * `st` - Per-point device state
    /// * `bins` - Per-point bucketing buffers
    fn enqueue_repulsion(&self, client: &Client, st: &TsneGpuState<T>, bins: &PointBins<T>) {
        let g = &self.geom;
        let nb = g.n_boxes as u32;
        let nf = g.n_fft as u32;
        let ni = self.ni as u32;
        let wg = st.wg;
        let dim = CubeDim::new_1d(wg);

        unsafe {
            tsne3k_prep::launch_unchecked::<T>(
                client,
                st.cubes_pts.clone(),
                dim,
                st.pos_a.into_tensor_arg(),
                bins.box_id.into_tensor_arg(),
                bins.slot.into_tensor_arg(),
                bins.wx.into_tensor_arg(),
                bins.wy.into_tensor_arg(),
                self.box_count.into_tensor_arg(),
                st.n as u32,
                nb,
                T::from_f64(-g.half).unwrap(),
                T::from_f64(g.box_width()).unwrap(),
                ni,
                wg,
            );
            tsne3k_scan::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                dim,
                self.box_count.into_tensor_arg(),
                self.box_start.into_tensor_arg(),
                nb * nb,
                wg,
            );
            tsne3k_scatter::launch_unchecked(
                client,
                st.cubes_pts.clone(),
                dim,
                bins.box_id.into_tensor_arg(),
                bins.slot.into_tensor_arg(),
                self.box_start.into_tensor_arg(),
                bins.order.into_tensor_arg(),
                st.n as u32,
                wg,
            );
            match &self.splat_plane {
                Some((cubes_boxes, plane)) => {
                    tsne3k_splat_clear::launch_unchecked::<T>(
                        client,
                        self.cubes_grid.clone(),
                        dim,
                        self.g_re.into_tensor_arg(),
                        self.g_im.into_tensor_arg(),
                        nb * ni,
                        nf,
                        wg,
                    );
                    tsne3k_splat_plane::launch_unchecked::<T>(
                        client,
                        cubes_boxes.clone(),
                        CubeDim::new_1d(*plane),
                        bins.order.into_tensor_arg(),
                        self.box_start.into_tensor_arg(),
                        bins.wx.into_tensor_arg(),
                        bins.wy.into_tensor_arg(),
                        self.g_re.into_tensor_arg(),
                        nb,
                        nf,
                        ni,
                    );
                }
                None => {
                    tsne3k_splat::launch_unchecked::<T>(
                        client,
                        self.cubes_grid.clone(),
                        dim,
                        bins.order.into_tensor_arg(),
                        self.box_start.into_tensor_arg(),
                        bins.wx.into_tensor_arg(),
                        bins.wy.into_tensor_arg(),
                        self.g_re.into_tensor_arg(),
                        self.g_im.into_tensor_arg(),
                        nb,
                        nf,
                        ni,
                        wg,
                    );
                }
            }
        }

        // spectra stay transposed between the two transforms; only the
        // first m rows of charges are nonzero and only rows m..2m of the
        // convolution are read
        let m = g.n_boxes * self.ni;
        self.plan_1.forward_transposed(
            client,
            &self.g_re,
            &self.g_im,
            &self.tmp_re,
            &self.tmp_im,
            m,
        );

        unsafe {
            tsne3k_hadamard::launch_unchecked::<T>(
                client,
                self.cubes_grid.clone(),
                dim,
                self.tmp_re.into_tensor_arg(),
                self.tmp_im.into_tensor_arg(),
                self.k_re.into_tensor_arg(),
                self.k_im.into_tensor_arg(),
                self.p_re.into_tensor_arg(),
                self.p_im.into_tensor_arg(),
                self.z_partial.into_tensor_arg(),
                nf * nf,
                wg,
                st.log2_wg,
            );
        }

        self.plan_1.inverse_from_transposed(
            client,
            &self.p_re,
            &self.p_im,
            &self.tmp_re,
            &self.tmp_im,
            m..2 * m,
        );

        unsafe {
            tsne3k_gather::launch_unchecked::<T>(
                client,
                st.cubes_pts.clone(),
                dim,
                self.tmp_re.into_tensor_arg(),
                self.tmp_im.into_tensor_arg(),
                bins.box_id.into_tensor_arg(),
                bins.wx.into_tensor_arg(),
                bins.wy.into_tensor_arg(),
                st.rep.into_tensor_arg(),
                st.n as u32,
                nb,
                nf,
                ni,
                wg,
            );
        }
    }
}

/// Box assignment and interpolation weights of the three-kernel variant.
struct PointBins<T: ManifoldsFloatGpu> {
    /// Box per point `[n]`
    box_id: GpuTensor<u32>,
    /// Rank inside the box `[n]`
    slot: GpuTensor<u32>,
    /// Points grouped by box `[n]`
    order: GpuTensor<u32>,
    /// X weights `[n * ni]`
    wx: GpuTensor<T>,
    /// Y weights `[n * ni]`
    wy: GpuTensor<T>,
}

impl<T: ManifoldsFloatGpu> PointBins<T> {
    /// Allocate the per-point buffers.
    ///
    /// ### Params
    ///
    /// * `n` - Number of points
    /// * `ni` - Interpolation nodes per box
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The buffers, uninitialised.
    fn new(n: usize, ni: usize, client: &Client) -> Result<Self, ManifoldsError> {
        Ok(Self {
            box_id: GpuTensor::empty(vec![n], client)?,
            slot: GpuTensor::empty(vec![n], client)?,
            order: GpuTensor::empty(vec![n], client)?,
            wx: GpuTensor::empty(vec![n * ni], client)?,
            wy: GpuTensor::empty(vec![n * ni], client)?,
        })
    }
}

/// Repulsion variant with its grid-dependent device state.
// one value per run, so the size difference does not matter
#[allow(clippy::large_enum_variant)]
enum Repulsion<T: ManifoldsFloatGpu> {
    /// Three kernels, box-wise Lagrange interpolation
    ThreeKernel {
        /// Grid buffers and spectra
        grid: GridBuffers<T>,
        /// Per-point buffers, kept across grid rebuilds
        bins: PointBins<T>,
    },
    /// One potential on a spline mesh
    Spline(SplineGrid<T>),
}

impl<T: ManifoldsFloatGpu> Repulsion<T> {
    /// Build the variant for an embedding extent.
    ///
    /// ### Params
    ///
    /// * `spline` - Spline mesh instead of three kernels
    /// * `half_span` - Largest absolute coordinate of the embedding
    /// * `st` - Per-point device state
    /// * `ni` - Interpolation nodes per box of the three-kernel variant
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The variant, kernel spectra ready.
    fn new(
        spline: bool,
        half_span: f64,
        st: &TsneGpuState<T>,
        ni: usize,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        Ok(if spline {
            Self::Spline(SplineGrid::new(half_span, st.wg, limits, client)?)
        } else {
            let geom = GridGeometry::for_extent(half_span, ni);
            Self::ThreeKernel {
                grid: GridBuffers::new(geom, ni, st.wg, limits, client)?,
                bins: PointBins::new(st.n, ni, client)?,
            }
        })
    }

    /// Replace the grid by one for a new extent.
    ///
    /// ### Params
    ///
    /// * `half_span` - Largest absolute coordinate to cover
    /// * `st` - Per-point device state
    /// * `ni` - Interpolation nodes per box of the three-kernel variant
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    fn rebuild(
        &mut self,
        half_span: f64,
        st: &TsneGpuState<T>,
        ni: usize,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<(), ManifoldsError> {
        match self {
            Self::ThreeKernel { grid, .. } => {
                let geom = GridGeometry::for_extent(half_span, ni);
                *grid = GridBuffers::new(geom, ni, st.wg, limits, client)?;
            }
            Self::Spline(grid) => *grid = SplineGrid::new(half_span, st.wg, limits, client)?,
        }
        Ok(())
    }

    /// Boxes per dimension and half-width of the current grid.
    ///
    /// ### Returns
    ///
    /// `(n_boxes, half)` as [`fft_grid_is_stale`] takes them.
    fn geometry(&self) -> (usize, f64) {
        match self {
            Self::ThreeKernel { grid, .. } => (grid.geom.n_boxes, grid.geom.half),
            Self::Spline(grid) => grid.geometry(),
        }
    }

    /// Partials of `Z`, self terms included, and their number.
    ///
    /// ### Returns
    ///
    /// The buffer and the number of partials in it.
    fn z_partial(&self) -> (&GpuTensor<T>, usize) {
        match self {
            Self::ThreeKernel { grid, .. } => (&grid.z_partial, grid.n_zp),
            Self::Spline(grid) => (&grid.z_partial, grid.n_zp),
        }
    }

    /// Enqueue the repulsion for the positions in `pos_a`. Leaves the raw
    /// forces in the state's `rep` and the partials in [`Self::z_partial`].
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    /// * `st` - Per-point device state
    fn enqueue(&self, client: &Client, st: &TsneGpuState<T>) {
        match self {
            Self::ThreeKernel { grid, bins } => grid.enqueue_repulsion(client, st, bins),
            Self::Spline(grid) => grid.enqueue_repulsion(client, st),
        }
    }
}

/// Grid-independent device state.
pub(crate) struct TsneGpuState<T: ManifoldsFloatGpu> {
    /// Positions, current `[2n]`
    pub(crate) pos_a: GpuTensor<T>,
    /// Positions, next `[2n]`
    pos_b: GpuTensor<T>,
    /// Momentum `[2n]`
    vel: GpuTensor<T>,
    /// Gains `[2n]`
    gains: GpuTensor<T>,
    /// CSR row pointers `[n + 1]`
    indptr: GpuTensor<u32>,
    /// CSR neighbours `[nnz]`
    indices: GpuTensor<u32>,
    /// CSR affinities `[nnz]`
    values: GpuTensor<T>,
    /// Raw repulsion `[2n]`
    pub(crate) rep: GpuTensor<T>,
    /// Partials of the position sums `[2 * n_cubes]`
    mean_partial: GpuTensor<T>,
    /// Partials of the extent `[n_cubes]`
    extent_partial: GpuTensor<T>,
    /// Partials of `||Y||^2` `[n_cubes]`
    norm_partial: GpuTensor<T>,
    /// Centred DREAMS reference `[2n]`, or a two-element stub without DREAMS
    reference: GpuTensor<T>,
    /// Whether the DREAMS step is compiled in
    dreams: bool,
    /// Number of points
    pub(crate) n: usize,
    /// Workgroup width, a power of two
    pub(crate) wg: u32,
    /// `log2(wg)`
    pub(crate) log2_wg: u32,
    /// Attraction walks the CSR one row per plane, see [`tsne3k_update`]
    plane_rows: bool,
    /// One cube per `wg` points
    pub(crate) cubes_pts: CubeCount,
    /// Number of cubes in `cubes_pts`
    n_cubes_pts: usize,
}

impl<T: ManifoldsFloatGpu> TsneGpuState<T> {
    /// Upload positions and the affinity graph (as CSR) and allocate the
    /// per-point scratch.
    ///
    /// ### Params
    ///
    /// * `embd` - Embedding `[n][2]`
    /// * `graph` - Symmetric t-SNE affinities over the same `n` points
    /// * `dreams` - DREAMS regulariser state, or `None`
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The state and the largest absolute coordinate of `embd`.
    fn upload(
        embd: &[Vec<T>],
        graph: &CoordinateList<T>,
        dreams: Option<&DreamsState<T>>,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<(Self, f64), ManifoldsError> {
        let n = embd.len();
        if graph.n_samples != n {
            return Err(ManifoldsError::GraphSizeMismatch {
                n_graph: graph.n_samples,
                n_embd: n,
            });
        }

        // power of two for the tree reductions
        let wg = {
            let w = resolve_workgroup_size(TSNE_GPU_WORKGROUP_SIZE, limits);
            1u32 << (31 - w.leading_zeros())
        };

        let csr = DeviceCsr::from_coo(graph, None);

        let mut pos_flat = Vec::with_capacity(2 * n);
        let mut half_span = 0.0f64;
        for p in embd {
            pos_flat.push(p[0]);
            pos_flat.push(p[1]);
            half_span = half_span
                .max(p[0].to_f64().unwrap().abs())
                .max(p[1].to_f64().unwrap().abs());
        }

        let (cubes_pts, n_cubes_pts) = plan_cubes("tsne3k_points", n, wg, limits)?;

        // the update reads the norm of the incoming positions from the last
        // recentre; seed it for the first epoch in slot 0
        let mut norm0 = vec![T::zero(); n_cubes_pts];
        norm0[0] = T::from_f64(
            pos_flat
                .iter()
                .map(|v| {
                    let v = v.to_f64().unwrap();
                    v * v
                })
                .sum::<f64>(),
        )
        .unwrap();
        let reference = match dreams {
            Some(d) => d.reference().to_vec(),
            None => vec![T::zero(); 2],
        };
        let st = Self {
            pos_a: GpuTensor::from_slice(&pos_flat, vec![2 * n], client)?,
            pos_b: GpuTensor::empty(vec![2 * n], client)?,
            vel: GpuTensor::from_slice(&vec![T::zero(); 2 * n], vec![2 * n], client)?,
            gains: GpuTensor::from_slice(&vec![T::one(); 2 * n], vec![2 * n], client)?,
            indptr: GpuTensor::from_slice(&csr.indptr, vec![n + 1], client)?,
            indices: GpuTensor::from_slice(&csr.indices, vec![csr.indices.len()], client)?,
            values: GpuTensor::from_slice(&csr.values, vec![csr.values.len()], client)?,
            rep: GpuTensor::empty(vec![2 * n], client)?,
            mean_partial: GpuTensor::empty(vec![2 * n_cubes_pts], client)?,
            extent_partial: GpuTensor::empty(vec![n_cubes_pts], client)?,
            norm_partial: GpuTensor::from_slice(&norm0, vec![n_cubes_pts], client)?,
            reference: GpuTensor::from_slice(&reference, vec![reference.len()], client)?,
            dreams: dreams.is_some(),
            n,
            wg,
            log2_wg: wg.trailing_zeros(),
            plane_rows: plane_partitions(wg, limits).is_some(),
            cubes_pts,
            n_cubes_pts,
        };
        Ok((st, half_span))
    }

    /// Relabel the points along a Hilbert curve over the current layout.
    ///
    /// The extent and norm partials stay valid: only their reduction over all
    /// points is ever read.
    ///
    /// ### Params
    ///
    /// * `graph` - The affinity graph the state was uploaded with
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// Permutation `order[new] = old`. Call at most once per run: `old` is the
    /// input label only the first time.
    fn relabel(
        &mut self,
        graph: &CoordinateList<T>,
        client: &Client,
    ) -> Result<Vec<usize>, ManifoldsError> {
        let order = layout_order(&self.pos_a.clone().read(client)?);
        let csr = DeviceCsr::from_coo(graph, Some(&order));
        let shape = vec![csr.indices.len()];
        self.indptr = GpuTensor::from_slice(&csr.indptr, vec![self.n + 1], client)?;
        self.indices = GpuTensor::from_slice(&csr.indices, shape.clone(), client)?;
        self.values = GpuTensor::from_slice(&csr.values, shape, client)?;

        let mut pairs = vec![&mut self.pos_a, &mut self.vel, &mut self.gains];
        if self.dreams {
            pairs.push(&mut self.reference);
        }
        for t in pairs {
            let moved = permute_pairs(&t.clone().read(client)?, &order);
            *t = GpuTensor::from_slice(&moved, vec![moved.len()], client)?;
        }
        Ok(order)
    }

    /// Enqueue the attraction, the gains / momentum step from `pos_a` into
    /// `pos_b`, and the recentring of `pos_b`. The caller swaps the buffers.
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    /// * `repulsion` - Supplies the `Z` partials
    /// * `sched` - Per-epoch scalars
    /// * `lmc` - Distance-correlation term and its weight, or `None` if it is
    ///   off this epoch
    fn enqueue_step(
        &self,
        client: &Client,
        repulsion: &Repulsion<T>,
        sched: &StepScalars<T>,
        lmc: Option<(&LmcGpu<T>, f64)>,
    ) {
        let wg = self.wg;
        let dim = CubeDim::new_1d(wg);
        let (z_partial, n_zp) = repulsion.z_partial();
        unsafe {
            tsne3k_update::launch_unchecked::<T>(
                client,
                self.cubes_pts.clone(),
                dim,
                self.pos_a.into_tensor_arg(),
                self.pos_b.into_tensor_arg(),
                self.vel.into_tensor_arg(),
                self.gains.into_tensor_arg(),
                self.rep.into_tensor_arg(),
                z_partial.into_tensor_arg(),
                self.indptr.into_tensor_arg(),
                self.indices.into_tensor_arg(),
                self.values.into_tensor_arg(),
                self.mean_partial.into_tensor_arg(),
                self.reference.into_tensor_arg(),
                self.norm_partial.into_tensor_arg(),
                self.n as u32,
                n_zp as u32,
                self.n_cubes_pts as u32,
                sched.exag,
                sched.lr,
                sched.momentum,
                sched.min_gain,
                sched.max_step,
                sched.z_floor,
                sched.inv_ref_norm,
                sched.dreams_keep,
                sched.dreams_coef,
                self.dreams,
                self.plane_rows,
                wg,
                self.log2_wg,
            );
        }
        if let Some((lmc, weight)) = lmc {
            lmc.enqueue(
                client,
                &self.pos_a,
                &self.pos_b,
                &self.mean_partial,
                false,
                weight,
            );
        }
        unsafe {
            tsne3k_recentre::launch_unchecked::<T>(
                client,
                self.cubes_pts.clone(),
                dim,
                self.pos_b.into_tensor_arg(),
                self.mean_partial.into_tensor_arg(),
                self.extent_partial.into_tensor_arg(),
                self.norm_partial.into_tensor_arg(),
                self.n as u32,
                self.n_cubes_pts as u32,
                T::from_f64(1.0 / self.n as f64).unwrap(),
                wg,
                self.log2_wg,
            );
        }
    }
}

/// Scalars of one optimisation step.
struct StepScalars<T> {
    /// Exaggeration factor
    exag: T,
    /// Learning rate
    lr: T,
    /// Momentum
    momentum: T,
    /// Gain floor
    min_gain: T,
    /// Step norm cap
    max_step: T,
    /// `Z` below this is replaced by 1
    z_floor: T,
    /// `1 / ||Y_e||_F`; unused without DREAMS
    inv_ref_norm: T,
    /// `1 - lambda`; unused without DREAMS
    dreams_keep: T,
    /// DREAMS regulariser step coefficient; unused without DREAMS
    dreams_coef: T,
}

//////////
// Main //
//////////

/// Optimise a 2D embedding with device-resident three-kernel FFT t-SNE.
///
/// Same schedule and update rule as `optimise_fft3k_tsne` (momentum switch,
/// early / late exaggeration, Jacobs gains, step cap, recentring), with every
/// stage on the GPU, one small extent readback every `GRID_CHECK_INTERVAL`
/// epochs, and the embedding read back once at the end.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters
/// * `graph` - Symmetric t-SNE affinities
/// * `dreams` - DREAMS regulariser state, or `None` for plain t-SNE. When
///   set, active in every epoch, early exaggeration included
/// * `device` - CubeCL device
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; `NoData` if the embedding is empty, `IncorrectDim` if
/// it is not 2D, `GraphSizeMismatch` if the graph covers a different number
/// of points, or a device limit or allocation error.
///
/// ### References
///
/// Linderman et al., Nature Methods, 2019 (FIt-SNE).
pub fn optimise_fft3k_tsne_gpu<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    dreams: Option<&DreamsState<T>>,
    device: Device,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    optimise_fft_tsne_gpu_impl(embd, params, graph, dreams, None, device, verbose, false)
}

/// Optimise a 2D embedding with device-resident spline FFT t-SNE.
///
/// Same loop as [`optimise_fft3k_tsne_gpu`] with the repulsion of
/// `optimise_fft_spline_tsne`.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters. `n_interp_points` is not used
/// * `graph` - Symmetric t-SNE affinities
/// * `dreams` - DREAMS regulariser state, or `None` for plain t-SNE. When
///   set, active in every epoch, early exaggeration included
/// * `device` - CubeCL device
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; errors as [`optimise_fft3k_tsne_gpu`].
///
/// ### References
///
/// Essmann et al., Journal of Chemical Physics, 1995 (smooth particle mesh
/// Ewald).
pub fn optimise_fft_spline_tsne_gpu<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    dreams: Option<&DreamsState<T>>,
    device: Device,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    optimise_fft_tsne_gpu_impl(embd, params, graph, dreams, None, device, verbose, true)
}

/// Optimise a 2D embedding with device-resident FFT t-SNE and the landmark
/// distance-correlation term.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters. The learning rate defaults to
///   `n.max(200)`, higher than in plain t-SNE
/// * `graph` - Symmetric t-SNE affinities
/// * `lmc` - Distance-correlation state. Active once early exaggeration is
///   over
/// * `opt` - Which of the wgpu FFT variants to run
/// * `device` - CubeCL device
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; `UnsupportedCombination` for any other optimiser,
/// `GraphSizeMismatch` if `lmc` covers a different number of points, further
/// errors as [`optimise_fft3k_tsne_gpu`].
///
/// ### References
///
/// Gildenblat & Pahnke, AnchorMap, 2026.
pub fn optimise_anchor_tsne_gpu<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    lmc: &mut LmcState<T>,
    opt: &TsneOpt,
    device: Device,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    let spline = match opt {
        TsneOpt::Fft3KernelGpu => false,
        TsneOpt::FftSplineGpu => true,
        _ => {
            return Err(ManifoldsError::UnsupportedCombination {
                feature: "anchor t-SNE on the GPU",
                context: "a t-SNE optimiser other than \"fft_3k_gpu\" and \"fft_spline_gpu\"",
            })
        }
    };
    if lmc.data.nrows() != embd.len() {
        return Err(ManifoldsError::GraphSizeMismatch {
            n_graph: lmc.data.nrows(),
            n_embd: embd.len(),
        });
    }
    let params = params.with_anchor_lr(embd.len());
    optimise_fft_tsne_gpu_impl(
        embd,
        &params,
        graph,
        None,
        Some(lmc),
        device,
        verbose,
        spline,
    )
}

/// Shared device-resident FFT t-SNE loop.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `params` - Optimisation hyperparameters
/// * `graph` - Symmetric t-SNE affinities
/// * `dreams` - DREAMS regulariser state, or `None`
/// * `lmc` - Distance-correlation state, or `None`
/// * `device` - CubeCL device
/// * `verbose` - Verbosity level
/// * `spline` - Spline mesh instead of three kernels
///
/// ### Returns
///
/// `Ok(())` on success; errors as [`optimise_fft3k_tsne_gpu`].
#[allow(clippy::too_many_arguments)]
fn optimise_fft_tsne_gpu_impl<T>(
    embd: &mut [Vec<T>],
    params: &TsneOptimParams<T>,
    graph: &CoordinateList<T>,
    dreams: Option<&DreamsState<T>>,
    mut lmc: Option<&mut LmcState<T>>,
    device: Device,
    verbose: usize,
    spline: bool,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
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
    let ni = params.n_interp_points;

    let client = device.client();
    let limits = GpuLimits::from_client(&client);
    let (mut st, half_span) = TsneGpuState::<T>::upload(embd, graph, dreams, &limits, &client)?;
    let mut repulsion = Repulsion::<T>::new(spline, half_span, &st, ni, &limits, &client)?;

    let mut lmc_gpu = match lmc.as_deref() {
        Some(state) => Some(LmcGpu::new(state, None, st.wg, &limits, &client)?),
        None => None,
    };

    let lr = params.get_lr(n);
    let mut sched = StepScalars {
        exag: params.early_exag_factor,
        lr,
        momentum: T::from_f64(TSNE_INITIAL_MOMENTUM).unwrap(),
        min_gain: T::from_f64(TSNE_MIN_GAIN).unwrap(),
        max_step: step_cap_from_lr(lr),
        z_floor: T::from_f64(TSNE_EPS).unwrap(),
        inv_ref_norm: T::from_f64(dreams.map_or(1.0, |d| 1.0 / d.ref_norm())).unwrap(),
        dreams_keep: dreams.map_or(T::one(), |d| d.keep()),
        dreams_coef: T::zero(),
    };

    let mut last_span = half_span;
    let relabel_at = relabel_epoch(n, params);
    let mut order = None;
    let mut lmc_live = false;

    for epoch in 0..params.n_epochs {
        if epoch > 0 && epoch % GRID_CHECK_INTERVAL == 0 {
            let ext = st.extent_partial.clone().read(&client)?;
            let span = ext.iter().fold(0.0f64, |a, v| a.max(v.to_f64().unwrap()));
            let ahead = span + GRID_GROWTH_SAFETY * (span - last_span).max(0.0);
            last_span = span;
            let (n_boxes, half) = repulsion.geometry();
            if fft_grid_is_stale(ahead, n_boxes, half) {
                repulsion.rebuild(ahead, &st, ni, &limits, &client)?;
            }
            if verbosity.normal_verbosity() && epoch % 50 == 0 {
                println!(
                    "  Epoch {}/{} | extent = {:.1} | n_boxes = {}",
                    epoch,
                    params.n_epochs,
                    span,
                    repulsion.geometry().0
                );
                if let (Some(dev), true) = (lmc_gpu.as_ref(), lmc_live) {
                    let (corr, radius) = dev.read_stats(&client)?;
                    println!("    distance correlation {corr:.4} | RMS radius {radius:.2}");
                }
            }
        }

        if relabel_at == Some(epoch) {
            let moved = st.relabel(graph, &client)?;
            if let (Some(state), Some(dev)) = (lmc.as_deref(), lmc_gpu.as_mut()) {
                *dev = LmcGpu::new(state, Some(&moved), st.wg, &limits, &client)?;
                dev.refresh(state, &client)?;
            }
            order = Some(moved);
        }

        sched.momentum = T::from_f64(if epoch < TSNE_MOMENTUM_SWITCH_ITER {
            TSNE_INITIAL_MOMENTUM
        } else {
            TSNE_FINAL_MOMENTUM
        })
        .unwrap();
        sched.exag = if epoch < params.early_exag_iter {
            params.early_exag_factor
        } else {
            params.get_late_exag_factor()
        };
        if let Some(d) = dreams {
            sched.dreams_coef = d.step_coef(sched.exag);
        }

        let mut lmc_step = None;
        if let (Some(state), Some(dev)) = (lmc.as_deref_mut(), lmc_gpu.as_mut()) {
            // once early exaggeration is over
            let on = if epoch < params.early_exag_iter {
                0.0
            } else {
                1.0
            };
            if let Some((weight, redrawn)) = state.next_epoch(epoch, params.n_epochs, on) {
                if redrawn {
                    dev.refresh(state, &client)?;
                }
                lmc_step = Some((&*dev, weight));
            }
        }

        lmc_live = lmc_step.is_some();

        repulsion.enqueue(&client, &st);
        st.enqueue_step(&client, &repulsion, &sched, lmc_step);
        std::mem::swap(&mut st.pos_a, &mut st.pos_b);
    }

    let out = st.pos_a.read(&client)?;
    for i in 0..n {
        let p = &mut embd[order.as_ref().map_or(i, |o| o[i])];
        p[0] = out[2 * i];
        p[1] = out[2 * i + 1];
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

    /// Ten clusters in a square of half-width `radius`, recentred, from a
    /// fixed LCG.
    fn clustered(n: usize, radius: f64) -> Vec<Vec<f32>> {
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
        pts.iter().map(|&(x, y)| vec![x as f32, y as f32]).collect()
    }

    fn empty_graph(n: usize) -> CoordinateList<f32> {
        CoordinateList {
            row_indices: vec![],
            col_indices: vec![],
            values: vec![],
            n_samples: n,
        }
    }

    #[test]
    fn test_grid_geometry_mirrors_cpu() {
        for half_span in [0.5, 12.0, 40.0, 69.0, 150.0] {
            let g = GridGeometry::for_extent(half_span, 3);
            let (nb, half) = fft_grid_geometry(half_span);
            assert_eq!(g.n_boxes, nb);
            assert!((g.half - half).abs() < 1e-12);
            assert!(g.n_fft.is_power_of_two() && g.n_fft >= 2 * 3 * nb);
            assert!(
                !fft_grid_is_stale(half_span, g.n_boxes, g.half),
                "fresh grid should fit {half_span}"
            );
            assert!(
                fft_grid_is_stale(g.half, g.n_boxes, g.half),
                "extent at the edge must rebuild"
            );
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
        let embd = clustered(n, 30.0);
        let client = <WgpuRuntime>::client(&WgpuDevice::default());
        let limits = GpuLimits::from_client(&client);
        let (st, half_span) =
            TsneGpuState::<f32>::upload(&embd, &empty_graph(n), None, &limits, &client).unwrap();
        let repulsion = Repulsion::<f32>::new(spline, half_span, &st, 3, &limits, &client).unwrap();
        // twice: the spline mesh must come back zeroed
        repulsion.enqueue(&client, &st);
        repulsion.enqueue(&client, &st);
        let rep = st.rep.clone().read(&client).unwrap();
        let partials = repulsion.z_partial().0.clone().read(&client).unwrap();
        let z = partials.iter().map(|&v| v as f64).sum::<f64>() - n as f64;

        let (mut z_ex, mut num, mut den) = (0.0f64, 0.0f64, 0.0f64);
        let mut f_ex = vec![(0.0f64, 0.0f64); n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let dx = (embd[i][0] - embd[j][0]) as f64;
                    let dy = (embd[i][1] - embd[j][1]) as f64;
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
    fn test_gpu_repulsion_matches_direct() {
        for (spline, z_tol, f_tol) in [(false, 1e-2, 0.05), (true, 1e-3, 1e-2)] {
            let (z_err, f_err) = repulsion_errors(spline);
            assert!(z_err < z_tol, "spline {spline}: Z error {z_err:.3e}");
            assert!(f_err < f_tol, "spline {spline}: force error {f_err:.3e}");
        }
    }

    #[test]
    fn test_gpu_relabelled_step_matches_plain() {
        let n = 2_000;
        let embd = clustered(n, 30.0);
        let graph = ring_graph(n);
        let reference: Vec<Vec<f32>> = embd.iter().rev().cloned().collect();
        let dreams = DreamsState::new(0.2f32, &reference).unwrap();
        let client = <WgpuRuntime>::client(&WgpuDevice::default());
        let limits = GpuLimits::from_client(&client);
        let sched = StepScalars {
            exag: 4.0f32,
            lr: 50.0,
            momentum: 0.5,
            min_gain: 0.01,
            max_step: 5.0,
            z_floor: 1e-12,
            inv_ref_norm: (1.0 / dreams.ref_norm()) as f32,
            dreams_keep: 0.8,
            dreams_coef: 0.1,
        };
        let step = |moved: bool| {
            let (mut st, half_span) =
                TsneGpuState::upload(&embd, &graph, Some(&dreams), &limits, &client).unwrap();
            // distinct per point, so a mixed-up label shows
            let vel: Vec<f32> = (0..2 * n).map(|i| 1e-4 * i as f32).collect();
            let gains: Vec<f32> = (0..2 * n).map(|i| 1.0 + 1e-3 * i as f32).collect();
            st.vel = GpuTensor::from_slice(&vel, vec![2 * n], &client).unwrap();
            st.gains = GpuTensor::from_slice(&gains, vec![2 * n], &client).unwrap();
            let rep = Repulsion::new(true, half_span, &st, 3, &limits, &client).unwrap();
            let order = if moved {
                st.relabel(&graph, &client).unwrap()
            } else {
                (0..n).collect()
            };
            rep.enqueue(&client, &st);
            st.enqueue_step(&client, &rep, &sched, None);
            let out = st.pos_b.clone().read(&client).unwrap();
            let mut back = vec![[0.0f32; 2]; n];
            for (i, &old) in order.iter().enumerate() {
                back[old] = [out[2 * i], out[2 * i + 1]];
            }
            back
        };
        let (plain, moved) = (step(false), step(true));
        let mut largest_step = 0.0f32;
        for ((a, b), p) in plain.iter().zip(&moved).zip(&embd) {
            for d in 0..2 {
                largest_step = largest_step.max((a[d] - p[d]).abs());
                assert!((a[d] - b[d]).abs() < 1e-3, "{a:?} vs {b:?}");
            }
        }
        assert!(largest_step > 0.1);
    }

    /// Embedding after a short run, plain or with the term at a weight.
    fn short_run(spline: bool, weight: Option<f32>) -> Vec<Vec<f32>> {
        let n = 2_000;
        let mut embd = clustered(n, 30.0);
        let data = faer::Mat::from_fn(n, 3, |i, k| ((i * (k + 3)) % 101) as f32);
        let graph = ring_graph(n);
        let params = TsneOptimParams::<f32> {
            n_epochs: 60,
            early_exag_iter: 10,
            lr: Some(200.0),
            ..Default::default()
        };
        let device: Device = WgpuDevice::default().into();
        let opt = if spline {
            TsneOpt::FftSplineGpu
        } else {
            TsneOpt::Fft3KernelGpu
        };
        match weight {
            Some(w) => {
                let p = crate::utils::lmc::LmcParams::new(w, 1.0, 0.2, None, None);
                let mut lmc = LmcState::new(p, data.as_ref(), "euclidean", 1).unwrap();
                optimise_anchor_tsne_gpu(&mut embd, &params, &graph, &mut lmc, &opt, device, 0)
            }
            None if spline => {
                optimise_fft_spline_tsne_gpu(&mut embd, &params, &graph, None, device, 0)
            }
            None => optimise_fft3k_tsne_gpu(&mut embd, &params, &graph, None, device, 0),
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
    fn test_gpu_anchor_run() {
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
    fn test_gpu_optimiser_rejects_bad_input() {
        let params = TsneOptimParams::<f32>::default();
        let dev = WgpuDevice::default;

        let mut empty: Vec<Vec<f32>> = vec![];
        let res = optimise_fft3k_tsne_gpu::<f32>(
            &mut empty,
            &params,
            &empty_graph(0),
            None,
            dev().clone().into(),
            0,
        );
        assert!(matches!(res, Err(ManifoldsError::NoData)));

        let mut three_d = vec![vec![0.0f32; 3]; 4];
        let res = optimise_fft3k_tsne_gpu::<f32>(
            &mut three_d,
            &params,
            &empty_graph(4),
            None,
            dev().clone().into(),
            0,
        );
        assert!(matches!(
            res,
            Err(ManifoldsError::IncorrectDim { n_dim: 3 })
        ));

        let mut two_d = vec![vec![0.0f32; 2]; 4];
        let res = optimise_fft3k_tsne_gpu::<f32>(
            &mut two_d,
            &params,
            &empty_graph(5),
            None,
            dev().clone().into(),
            0,
        );
        assert!(matches!(
            res,
            Err(ManifoldsError::GraphSizeMismatch {
                n_graph: 5,
                n_embd: 4
            })
        ));
    }
}
