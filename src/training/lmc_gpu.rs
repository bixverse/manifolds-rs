//! Device side of the landmark distance-correlation term, see
//! [`crate::utils::lmc`].
//!
//! The host draws the landmarks, so a seed picks the same ones on every
//! backend. All else runs on the device, without a readback:
//!
//! 1. when the landmarks change, rank the data distance of every point to them
//! 2. RMS radius and correlation statistics over the sampled rows
//! 3. one displacement per point, added to the positions after the update
//!
//! WGSL has no `f64`, so the statistics are summed as offsets from fixed
//! centres on a map scaled to unit radius, which keeps the variances from
//! being small differences of large sums.
//!
//! Data and targets are stored in tiles of one workgroup, contiguous over the
//! units, and split into chunks of rows that fit a buffer binding.

#![allow(missing_docs)] // cubecl weirdness

use cubecl::prelude::*;
use cubecl_utils_rs::prelude::*;

use crate::prelude::*;
use crate::training::tsne_optimiser_gpu::{plan_cubes, workgroup_sum};
use crate::utils::lmc::{DeviceLabels, LmcState, LMC_SOFTENING, LMC_STEP_CAP};

////////////
// Consts //
////////////

/// Position moments per cube: the sums of `x`, `y` and `x^2 + y^2`.
const N_MOMENTS: usize = 3;

/// Correlation sums per cube: `A`, `B`, `A^2`, `B^2` and `AB`.
const N_SUMS: usize = 5;

/// Length of the buffer of epoch constants, see [`lmc_consts`].
const N_CONSTS: usize = 8;

/// Landmarks [`lmc_rank`] accumulates per pass over a row's data. Limited by
/// the registers; not tuned.
const LANDMARK_BLOCK: u32 = 8;

/////////////
// Kernels //
/////////////

/// Rank the data distance of every row to every landmark.
///
/// Euclidean distances are summed from coordinate differences, so nothing
/// cancels between near duplicates. Several landmarks at a time, so a row's
/// data is read less often.
///
/// ### Params
///
/// * `data` - Data in tiles, `[tile][feature][unit]`; unit rows for `cosine`
/// * `lm_data` - Landmark rows `[l * d]`, row-major, scaled as `data`
/// * `ranks` - Rank at the bin edges `[n_bins + 1]`
/// * `target` - Output ranks in tiles, `[tile][landmark][unit]`
/// * `lo` - Distance at the first bin edge
/// * `inv_width` - Bins per unit of distance
/// * `rows` - Number of rows
/// * `l` - Number of landmarks
/// * `d` - Number of features
/// * `n_bins` - Number of bins
/// * `cosine` - Cosine rather than Euclidean distance; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn lmc_rank<F: Float + CubeElement + LaunchArg>(
    data: &Tensor<F>,
    lm_data: &Tensor<F>,
    ranks: &Tensor<F>,
    target: &mut Tensor<F>,
    lo: F,
    inv_width: F,
    rows: u32,
    l: u32,
    d: u32,
    n_bins: u32,
    #[comptime] cosine: bool,
    #[comptime] wg: u32,
) {
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    if cube * wg + u >= rows {
        terminate!();
    }
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let data0 = cube * wg * d + u;
    let target0 = cube * wg * l + u;

    let mut acc = Array::<F>::new(LANDMARK_BLOCK as usize);
    let mut j0 = 0u32;
    while j0 < l {
        #[unroll]
        for c in 0..LANDMARK_BLOCK {
            acc[c as usize] = zero;
        }
        for k in 0..d {
            let a = data[(data0 + k * wg) as usize];
            #[unroll]
            for c in 0..LANDMARK_BLOCK {
                let j = u32::min(j0 + c, l - 1u32);
                let b = lm_data[(j * d + k) as usize];
                if cosine {
                    acc[c as usize] += a * b;
                } else {
                    let diff = a - b;
                    acc[c as usize] += diff * diff;
                }
            }
        }
        #[unroll]
        for c in 0..LANDMARK_BLOCK {
            let j = j0 + c;
            if j < l {
                let dist = if cosine {
                    F::max(one - acc[c as usize], zero)
                } else {
                    F::sqrt(acc[c as usize])
                };
                let pos = F::max(F::min((dist - lo) * inv_width, F::cast_from(n_bins)), zero);
                let bin = u32::min(u32::cast_from(pos), n_bins - 1u32);
                let r0 = ranks[bin as usize];
                let r1 = ranks[(bin + 1u32) as usize];
                target[(target0 + j * wg) as usize] = r0 + (pos - F::cast_from(bin)) * (r1 - r0);
            }
        }
        j0 += LANDMARK_BLOCK;
    }
}

/// Copy the ranks of the sampled rows that lie in one chunk into tiles of
/// their own, so the statistics read them contiguously.
///
/// ### Params
///
/// * `target` - Ranks of the chunk in tiles, see [`lmc_rank`]
/// * `stat_rows` - Sampled rows `[n_stat]`
/// * `stat_target` - Output ranks in tiles, `[tile][landmark][unit]`
/// * `n_stat` - Number of sampled rows
/// * `first` - First row of the chunk
/// * `rows` - Rows in the chunk
/// * `l` - Number of landmarks
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn lmc_sample<F: Float + CubeElement>(
    target: &Tensor<F>,
    stat_rows: &Tensor<u32>,
    stat_target: &mut Tensor<F>,
    n_stat: u32,
    first: u32,
    rows: u32,
    l: u32,
    #[comptime] wg: u32,
) {
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let i = cube * wg + u;
    if i < n_stat {
        let row = stat_rows[i as usize];
        if row >= first && row < first + rows {
            let r = row - first;
            let from = r / wg * wg * l + r % wg;
            let to = cube * wg * l + u;
            for j in 0..l {
                stat_target[(to + j * wg) as usize] = target[(from + j * wg) as usize];
            }
        }
    }
}

/// Collect the landmark positions and sum the position moments over the
/// sampled rows.
///
/// ### Params
///
/// * `pos` - Interleaved positions `[2n]`
/// * `stat_rows` - Sampled rows `[n_stat]`
/// * `lm_rows` - Landmark rows `[l]`
/// * `lm_pos` - Output landmark positions `[2l]`
/// * `moments` - Output per-cube sums `[N_MOMENTS * n_cubes]`
/// * `n_stat` - Number of sampled rows
/// * `l` - Number of landmarks
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn lmc_moments<F: Float + CubeElement>(
    pos: &Tensor<F>,
    stat_rows: &Tensor<u32>,
    lm_rows: &Tensor<u32>,
    lm_pos: &mut Tensor<F>,
    moments: &mut Tensor<F>,
    n_stat: u32,
    l: u32,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh_x = Shared::<[F]>::new_slice(wg as usize);
    let mut sh_y = Shared::<[F]>::new_slice(wg as usize);
    let mut sh_sq = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let i = cube * wg + u;

    if i < l {
        let row = lm_rows[i as usize];
        lm_pos[(2u32 * i) as usize] = pos[(2u32 * row) as usize];
        lm_pos[(2u32 * i + 1u32) as usize] = pos[(2u32 * row + 1u32) as usize];
    }

    let mut x = F::new(0.0_f32);
    let mut y = F::new(0.0_f32);
    if i < n_stat {
        let row = stat_rows[i as usize];
        x = pos[(2u32 * row) as usize];
        y = pos[(2u32 * row + 1u32) as usize];
    }
    sh_x[u as usize] = x;
    sh_y[u as usize] = y;
    sh_sq[u as usize] = x * x + y * y;
    workgroup_sum::<F>(&mut sh_x, u, log2_wg);
    workgroup_sum::<F>(&mut sh_y, u, log2_wg);
    workgroup_sum::<F>(&mut sh_sq, u, log2_wg);
    if u == 0u32 {
        moments[(3u32 * cube) as usize] = sh_x[0usize];
        moments[(3u32 * cube + 1u32) as usize] = sh_y[0usize];
        moments[(3u32 * cube + 2u32) as usize] = sh_sq[0usize];
    }
}

/// Squared RMS radius from the position moments. All units must call it.
///
/// ### Params
///
/// * `moments` - Per-cube sums `[N_MOMENTS * n_parts]`
/// * `sh` - Shared scratch of `wg` values
/// * `n_parts` - Number of partials
/// * `inv_n` - `1 / n_stat`
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
///
/// ### Returns
///
/// The squared radius, the same on every unit.
#[cube]
fn radius_sq<F: Float + CubeElement>(
    moments: &Tensor<F>,
    sh: &mut Shared<[F]>,
    n_parts: u32,
    inv_n: F,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) -> F {
    let mx = reduce_partials::<F>(moments, sh, 3u32, 0u32, n_parts, wg, log2_wg) * inv_n;
    let my = reduce_partials::<F>(moments, sh, 3u32, 1u32, n_parts, wg, log2_wg) * inv_n;
    let sq = reduce_partials::<F>(moments, sh, 3u32, 2u32, n_parts, wg, log2_wg) * inv_n;
    sq - mx * mx - my * my
}

/// Sum one field over interleaved per-cube partials. All units must call it.
///
/// ### Params
///
/// * `partials` - Partials `[stride * n_parts]`
/// * `sh` - Shared scratch of `wg` values
/// * `stride` - Fields per partial
/// * `field` - Field to sum
/// * `n_parts` - Number of partials
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
///
/// ### Returns
///
/// The sum, the same on every unit.
#[cube]
fn reduce_partials<F: Float + CubeElement>(
    partials: &Tensor<F>,
    sh: &mut Shared<[F]>,
    stride: u32,
    field: u32,
    n_parts: u32,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) -> F {
    let u = UNIT_POS_X;
    let mut acc = F::new(0.0_f32);
    let mut p = u;
    while p < n_parts {
        acc += partials[(stride * p + field) as usize];
        p += wg;
    }
    sh[u as usize] = acc;
    workgroup_sum::<F>(sh, u, log2_wg);
    let total = sh[0usize];
    sync_cube();
    total
}

/// Sum the correlation statistics over the sampled rows and all landmarks.
///
/// Sums `a = A / sqrt(radius) - 1` and `b = B - 0.5` in place of `A` and `B`.
///
/// ### Params
///
/// * `pos` - Interleaved positions `[2n]`
/// * `stat_rows` - Sampled rows `[n_stat]`
/// * `target` - Ranks of the sampled rows in tiles, see [`lmc_rank`]
/// * `lm_pos` - Landmark positions `[2l]`
/// * `moments` - Partials of [`lmc_moments`]
/// * `sums` - Output per-cube sums `[N_SUMS * n_cubes]`
/// * `n_stat` - Number of sampled rows
/// * `l` - Number of landmarks
/// * `n_parts` - Number of partials in `moments`
/// * `inv_n` - `1 / n_stat`
/// * `soft` - Squared softening length over the squared radius
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn lmc_sums<F: Float + CubeElement + LaunchArg>(
    pos: &Tensor<F>,
    stat_rows: &Tensor<u32>,
    target: &Tensor<F>,
    lm_pos: &Tensor<F>,
    moments: &Tensor<F>,
    sums: &mut Tensor<F>,
    n_stat: u32,
    l: u32,
    n_parts: u32,
    inv_n: F,
    soft: F,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let i = cube * wg + u;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let half = F::new(0.5_f32);

    let r_sq = radius_sq::<F>(moments, &mut sh, n_parts, inv_n, wg, log2_wg);

    let mut sa = zero;
    let mut sb = zero;
    let mut saa = zero;
    let mut sbb = zero;
    let mut sab = zero;
    if i < n_stat && r_sq > zero {
        let inv_r_sq = one / r_sq;
        let row = stat_rows[i as usize];
        let x = pos[(2u32 * row) as usize];
        let y = pos[(2u32 * row + 1u32) as usize];
        let target0 = cube * wg * l + u;
        for j in 0..l {
            let dx = x - lm_pos[(2u32 * j) as usize];
            let dy = y - lm_pos[(2u32 * j + 1u32) as usize];
            let a = F::sqrt(F::sqrt((dx * dx + dy * dy) * inv_r_sq + soft)) - one;
            let b = target[(target0 + j * wg) as usize] - half;
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
        }
    }

    let base = 5u32 * cube;
    let ta = unit_sum::<F>(&mut sh, sa, log2_wg);
    let tb = unit_sum::<F>(&mut sh, sb, log2_wg);
    let taa = unit_sum::<F>(&mut sh, saa, log2_wg);
    let tbb = unit_sum::<F>(&mut sh, sbb, log2_wg);
    let tab = unit_sum::<F>(&mut sh, sab, log2_wg);
    if u == 0u32 {
        sums[base as usize] = ta;
        sums[(base + 1u32) as usize] = tb;
        sums[(base + 2u32) as usize] = taa;
        sums[(base + 3u32) as usize] = tbb;
        sums[(base + 4u32) as usize] = tab;
    }
}

/// Sum one value per unit over the workgroup. All units must call it.
///
/// ### Params
///
/// * `sh` - Shared scratch of one value per unit
/// * `v` - Value of this unit
/// * `log2_wg` - `log2` of the workgroup width; comptime
///
/// ### Returns
///
/// The sum, the same on every unit.
#[cube]
fn unit_sum<F: Float + CubeElement>(sh: &mut Shared<[F]>, v: F, #[comptime] log2_wg: u32) -> F {
    let u = UNIT_POS_X;
    sh[u as usize] = v;
    workgroup_sum::<F>(sh, u, log2_wg);
    let total = sh[0usize];
    sync_cube();
    total
}

/// Largest of one value per unit over the workgroup. All units must call it.
///
/// ### Params
///
/// * `sh` - Shared scratch of one value per unit
/// * `v` - Value of this unit
/// * `log2_wg` - `log2` of the workgroup width; comptime
///
/// ### Returns
///
/// The maximum, the same on every unit.
#[cube]
fn unit_max<F: Float + CubeElement>(sh: &mut Shared<[F]>, v: F, #[comptime] log2_wg: u32) -> F {
    let u = UNIT_POS_X;
    sh[u as usize] = v;
    sync_cube();
    #[unroll]
    for k in 0..log2_wg {
        let s = (1u32 << log2_wg) >> (k + 1);
        if u < s {
            let other = sh[(u + s) as usize];
            sh[u as usize] = F::max(sh[u as usize], other);
        }
        sync_cube();
    }
    let top = sh[0usize];
    sync_cube();
    top
}

/// Turn the partials into the constants of the epoch. One cube.
///
/// Writes `mean_a`, `mean_b`, `1 / (sd_a sd_b)`, `r / sd_a^2`, the squared
/// softening length, the squared radius, the longest displacement at full
/// weight and the correlation `r`. If the correlation is undefined all are
/// zero bar the softening, which gives zero displacements.
///
/// ### Params
///
/// * `moments` - Partials of [`lmc_moments`]
/// * `sums` - Partials of [`lmc_sums`]
/// * `consts` - Output `[N_CONSTS]`
/// * `n_parts` - Number of partials in `moments` and in `sums`
/// * `inv_n` - `1 / n_stat`
/// * `inv_pairs` - `1 / (n_stat * l)`
/// * `soft` - Squared softening length over the squared radius
/// * `cap` - Longest displacement over the radius
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn lmc_consts<F: Float + CubeElement + LaunchArg>(
    moments: &Tensor<F>,
    sums: &Tensor<F>,
    consts: &mut Tensor<F>,
    n_parts: u32,
    inv_n: F,
    inv_pairs: F,
    soft: F,
    cap: F,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh = Shared::<[F]>::new_slice(wg as usize);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let r_sq = radius_sq::<F>(moments, &mut sh, n_parts, inv_n, wg, log2_wg);
    let ma = reduce_partials::<F>(sums, &mut sh, 5u32, 0u32, n_parts, wg, log2_wg) * inv_pairs;
    let mb = reduce_partials::<F>(sums, &mut sh, 5u32, 1u32, n_parts, wg, log2_wg) * inv_pairs;
    let maa = reduce_partials::<F>(sums, &mut sh, 5u32, 2u32, n_parts, wg, log2_wg) * inv_pairs;
    let mbb = reduce_partials::<F>(sums, &mut sh, 5u32, 3u32, n_parts, wg, log2_wg) * inv_pairs;
    let mab = reduce_partials::<F>(sums, &mut sh, 5u32, 4u32, n_parts, wg, log2_wg) * inv_pairs;

    if UNIT_POS_X == 0u32 {
        let var_a = maa - ma * ma;
        let var_b = mbb - mb * mb;
        if r_sq > zero && var_a > zero && var_b > zero {
            let radius = F::sqrt(r_sq);
            // A = scale * (a + 1)
            let scale = F::sqrt(radius);
            let inv_sd = one / (F::sqrt(var_a) * F::sqrt(var_b));
            let corr = (mab - ma * mb) * inv_sd;
            consts[0usize] = scale * (ma + one);
            consts[1usize] = mb + F::new(0.5_f32);
            consts[2usize] = inv_sd / scale;
            consts[3usize] = corr / (radius * var_a);
            consts[4usize] = soft * r_sq;
            consts[5usize] = r_sq;
            consts[6usize] = cap * radius;
            consts[7usize] = corr;
        } else {
            for c in 0..8u32 {
                consts[c as usize] = zero;
            }
            consts[4usize] = one;
        }
    }
}

/// Move every point along the gradient of the correlation.
///
/// Read at the positions before the optimiser's update, added to the ones
/// after it. The optimiser's per-cube partials of the new positions are brought
/// up to date: position sums are corrected by what was added, so a recentring
/// that reads them stays exact, and extents are written anew.
///
/// ### Params
///
/// * `pos` - Positions before the update `[2n]`
/// * `pos_out` - Positions after the update `[2n]`, moved
/// * `target` - Ranks of this chunk in tiles, see [`lmc_rank`]
/// * `lm_pos` - Landmark positions `[2l]`
/// * `consts` - Epoch constants, see [`lmc_consts`]
/// * `partial` - Per `wg` points of `pos_out`, the sums of `x` and `y`, or the
///   smallest and largest coordinate `[2 * n_cubes]`
/// * `first_cube` - First row of the chunk, over `wg`
/// * `rows` - Rows in the chunk
/// * `l` - Number of landmarks
/// * `weight` - Weight of the term
/// * `extent` - `partial` holds extents rather than sums; comptime
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn lmc_displace<F: Float + CubeElement + LaunchArg>(
    pos: &Tensor<F>,
    pos_out: &mut Tensor<F>,
    target: &Tensor<F>,
    lm_pos: &Tensor<F>,
    consts: &Tensor<F>,
    partial: &mut Tensor<F>,
    first_cube: u32,
    rows: u32,
    l: u32,
    weight: F,
    #[comptime] extent: bool,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
) {
    let mut sh = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let zero = F::new(0.0_f32);

    let mut sx = zero;
    let mut sy = zero;
    // neutral elements; f32 range covers any embedding
    let mut lo = F::new(3.0e38_f32);
    let mut hi = F::new(-3.0e38_f32);
    if cube * wg + u < rows {
        let i = (first_cube + cube) * wg + u;
        let ix = (2u32 * i) as usize;
        let iy = (2u32 * i + 1u32) as usize;
        let x = pos[ix];
        let y = pos[iy];
        let mean_a = consts[0usize];
        let mean_b = consts[1usize];
        let inv_ab = consts[2usize];
        let r_aa = consts[3usize];
        let soft_sq = consts[4usize];
        let r_sq = consts[5usize];
        let cap = consts[6usize];
        let target0 = cube * wg * l + u;

        let mut gx = zero;
        let mut gy = zero;
        for j in 0..l {
            let dx = x - lm_pos[(2u32 * j) as usize];
            let dy = y - lm_pos[(2u32 * j + 1u32) as usize];
            let dist = F::sqrt(dx * dx + dy * dy + soft_sq);
            let a = F::sqrt(dist);
            let b = target[(target0 + j * wg) as usize];
            let coef = ((b - mean_b) * inv_ab - (a - mean_a) * r_aa) / (a * dist);
            gx += coef * dx;
            gy += coef * dy;
        }
        // minus the gradient, whose factor is -1 / (2 l)
        let scale = weight * r_sq * F::new(0.5_f32) / F::cast_from(l);
        sx = scale * gx;
        sy = scale * gy;
        let norm = F::sqrt(sx * sx + sy * sy);
        if norm > cap {
            sx *= cap / norm;
            sy *= cap / norm;
        }
        let nx = pos_out[ix] + sx;
        let ny = pos_out[iy] + sy;
        pos_out[ix] = nx;
        pos_out[iy] = ny;
        lo = F::min(nx, ny);
        hi = F::max(nx, ny);
    }

    let c = first_cube + cube;
    let at_x = (2u32 * c) as usize;
    let at_y = (2u32 * c + 1u32) as usize;
    if extent {
        let tl = -unit_max::<F>(&mut sh, -lo, log2_wg);
        let th = unit_max::<F>(&mut sh, hi, log2_wg);
        if u == 0u32 && cube * wg < rows {
            partial[at_x] = tl;
            partial[at_y] = th;
        }
    } else {
        let tx = unit_sum::<F>(&mut sh, sx, log2_wg);
        let ty = unit_sum::<F>(&mut sh, sy, log2_wg);
        if u == 0u32 && cube * wg < rows {
            partial[at_x] += tx;
            partial[at_y] += ty;
        }
    }
}

///////////
// State //
///////////

/// A chunk of rows with their data and targets on the device.
struct LmcRows<T: ManifoldsFloatGpu> {
    /// Number of rows
    rows: usize,
    /// Data in tiles, `[tile][feature][unit]`
    data: GpuTensor<T>,
    /// Ranks in tiles, `[tile][landmark][unit]`
    target: GpuTensor<T>,
    /// One cube per tile
    cubes: CubeCount,
}

/// Device state of the distance-correlation term.
pub(crate) struct LmcGpu<T: ManifoldsFloatGpu> {
    /// All points, in chunks that fit a binding
    chunks: Vec<LmcRows<T>>,
    /// Rows per chunk, a multiple of `wg`; the last may hold fewer
    chunk_rows: usize,
    /// Number of sampled rows
    n_stat: usize,
    /// Ranks of the sampled rows in tiles, `[tile][landmark][unit]`
    stat_target: GpuTensor<T>,
    /// Device label of each sampled row `[n_stat]`
    stat_rows: GpuTensor<u32>,
    /// Device label of each landmark `[l]`
    lm_rows: GpuTensor<u32>,
    /// Landmark data `[l * d]`
    lm_data: GpuTensor<T>,
    /// Landmark positions `[2l]`
    lm_pos: GpuTensor<T>,
    /// Rank at the bin edges
    ranks: GpuTensor<T>,
    /// Partials of the position moments
    moments: GpuTensor<T>,
    /// Partials of the correlation sums
    sums: GpuTensor<T>,
    /// Epoch constants, see [`lmc_consts`]
    consts: GpuTensor<T>,
    /// Cubes over the sampled rows, or the landmarks if there are more
    cubes_stat: CubeCount,
    /// Number of cubes in `cubes_stat`
    n_parts: usize,
    /// Labels of the points on the device
    labels: DeviceLabels,
    /// Number of landmarks
    l: usize,
    /// Workgroup width, a power of two
    wg: u32,
}

impl<T: ManifoldsFloatGpu> LmcRows<T> {
    /// Upload the data of a set of rows.
    ///
    /// ### Params
    ///
    /// * `state` - Host state of the term
    /// * `rows` - Number of rows
    /// * `row` - Input label of a row
    /// * `wg` - Workgroup width
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The rows, their targets not yet filled.
    fn upload<S: ManifoldsFloat>(
        state: &LmcState<S>,
        rows: usize,
        row: impl Fn(usize) -> usize + Sync,
        wg: u32,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let tiles = state.tiles::<T>(rows, row, wg as usize);
        let padded = rows.next_multiple_of(wg as usize);
        Ok(Self {
            rows,
            data: GpuTensor::from_slice(&tiles, vec![tiles.len()], client)?,
            target: GpuTensor::empty(vec![padded * state.n_landmarks()], client)?,
            cubes: plan_cubes("lmc_rows", rows, wg, limits)?.0,
        })
    }
}

impl<T: ManifoldsFloatGpu> LmcGpu<T> {
    /// Upload the data and allocate the scratch.
    ///
    /// ### Params
    ///
    /// * `state` - Host state of the term
    /// * `order` - Permutation `order[device] = input` of the points on the
    ///   device, or `None` if they are in input order
    /// * `wg` - Workgroup width, a power of two
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The device state. Call [`LmcGpu::refresh`] before the first epoch.
    pub(crate) fn new<S: ManifoldsFloat>(
        state: &LmcState<S>,
        order: Option<&[usize]>,
        wg: u32,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let (n, d, l) = (state.data.nrows(), state.data.ncols(), state.n_landmarks());
        let w = wg as usize;

        let widest = (d.max(l) * std::mem::size_of::<T>()) as u64;
        let fits = (limits.max_binding_bytes / widest) as usize;
        let chunk_rows = (fits / w * w).clamp(w, n.next_multiple_of(w));
        let chunks = (0..n)
            .step_by(chunk_rows)
            .map(|first| {
                let row = |r: usize| order.map_or(first + r, |o| o[first + r]);
                LmcRows::upload(state, chunk_rows.min(n - first), row, wg, limits, client)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let labels = DeviceLabels::new(order);
        let n_stat = state.stat_rows.len();
        let stat_rows = labels.of(&state.stat_rows);
        let ranks: Vec<T> = state
            .table
            .ranks
            .iter()
            .map(|&r| T::from_f32(r).unwrap())
            .collect();
        let (cubes_stat, n_parts) = plan_cubes("lmc_stat", n_stat.max(l), wg, limits)?;

        Ok(Self {
            chunks,
            chunk_rows,
            n_stat,
            stat_target: GpuTensor::empty(vec![n_stat.next_multiple_of(w) * l], client)?,
            stat_rows: GpuTensor::from_slice(&stat_rows, vec![n_stat], client)?,
            lm_rows: GpuTensor::empty(vec![l], client)?,
            lm_data: GpuTensor::empty(vec![l * d], client)?,
            lm_pos: GpuTensor::empty(vec![2 * l], client)?,
            ranks: GpuTensor::from_slice(&ranks, vec![ranks.len()], client)?,
            moments: GpuTensor::empty(vec![N_MOMENTS * n_parts], client)?,
            sums: GpuTensor::empty(vec![N_SUMS * n_parts], client)?,
            consts: GpuTensor::empty(vec![N_CONSTS], client)?,
            cubes_stat,
            n_parts,
            labels,
            l,
            wg,
        })
    }

    /// Rank the data distance of every point to the host's current landmarks.
    ///
    /// Does nothing before the first draw.
    ///
    /// ### Params
    ///
    /// * `state` - Host state of the term
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// `Ok(())`, or an allocation error.
    pub(crate) fn refresh<S: ManifoldsFloat>(
        &mut self,
        state: &LmcState<S>,
        client: &Client,
    ) -> Result<(), ManifoldsError> {
        if state.landmarks.is_empty() {
            return Ok(());
        }
        let d = state.data.ncols();
        let lm_rows = self.labels.of(&state.landmarks);
        let lm_data = state.landmark_data::<T>();
        self.lm_rows = GpuTensor::from_slice(&lm_rows, vec![self.l], client)?;
        self.lm_data = GpuTensor::from_slice(&lm_data, vec![self.l * d], client)?;

        for (i, rows) in self.chunks.iter().enumerate() {
            unsafe {
                lmc_rank::launch_unchecked::<T>(
                    client,
                    rows.cubes.clone(),
                    CubeDim::new_1d(self.wg),
                    rows.data.into_tensor_arg(),
                    self.lm_data.into_tensor_arg(),
                    self.ranks.into_tensor_arg(),
                    rows.target.into_tensor_arg(),
                    T::from_f32(state.table.lo).unwrap(),
                    T::from_f32(state.table.inv_width).unwrap(),
                    rows.rows as u32,
                    self.l as u32,
                    d as u32,
                    (state.table.ranks.len() - 1) as u32,
                    state.cosine,
                    self.wg,
                );
                lmc_sample::launch_unchecked::<T>(
                    client,
                    self.cubes_stat.clone(),
                    CubeDim::new_1d(self.wg),
                    rows.target.into_tensor_arg(),
                    self.stat_rows.into_tensor_arg(),
                    self.stat_target.into_tensor_arg(),
                    self.n_stat as u32,
                    (i * self.chunk_rows) as u32,
                    rows.rows as u32,
                    self.l as u32,
                    self.wg,
                );
            }
        }
        Ok(())
    }

    /// Enqueue the statistics and the displacement of one epoch.
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    /// * `pos` - Positions before the optimiser's update `[2n]`
    /// * `pos_out` - Positions after it `[2n]`, moved
    /// * `partial` - Partials of `pos_out` per `wg` points, brought up to date
    /// * `extent` - `partial` holds extents rather than sums, see
    ///   [`lmc_displace`]
    /// * `weight` - Weight of the term this epoch
    pub(crate) fn enqueue(
        &self,
        client: &Client,
        pos: &GpuTensor<T>,
        pos_out: &GpuTensor<T>,
        partial: &GpuTensor<T>,
        extent: bool,
        weight: f64,
    ) {
        let c = |v: f64| T::from_f64(v).unwrap();
        let (wg, log2_wg) = (self.wg, self.wg.trailing_zeros());
        let dim = CubeDim::new_1d(wg);
        let (n_stat, l) = (self.n_stat, self.l);
        let inv_n = c(1.0 / n_stat as f64);
        let soft = c(LMC_SOFTENING * LMC_SOFTENING);
        unsafe {
            lmc_moments::launch_unchecked::<T>(
                client,
                self.cubes_stat.clone(),
                dim,
                pos.into_tensor_arg(),
                self.stat_rows.into_tensor_arg(),
                self.lm_rows.into_tensor_arg(),
                self.lm_pos.into_tensor_arg(),
                self.moments.into_tensor_arg(),
                n_stat as u32,
                l as u32,
                wg,
                log2_wg,
            );
            lmc_sums::launch_unchecked::<T>(
                client,
                self.cubes_stat.clone(),
                dim,
                pos.into_tensor_arg(),
                self.stat_rows.into_tensor_arg(),
                self.stat_target.into_tensor_arg(),
                self.lm_pos.into_tensor_arg(),
                self.moments.into_tensor_arg(),
                self.sums.into_tensor_arg(),
                n_stat as u32,
                l as u32,
                self.n_parts as u32,
                inv_n,
                soft,
                wg,
                log2_wg,
            );
            lmc_consts::launch_unchecked::<T>(
                client,
                CubeCount::new_single(),
                dim,
                self.moments.into_tensor_arg(),
                self.sums.into_tensor_arg(),
                self.consts.into_tensor_arg(),
                self.n_parts as u32,
                inv_n,
                c(1.0 / (n_stat * l) as f64),
                soft,
                c(LMC_STEP_CAP),
                wg,
                log2_wg,
            );
            for (i, rows) in self.chunks.iter().enumerate() {
                lmc_displace::launch_unchecked::<T>(
                    client,
                    rows.cubes.clone(),
                    dim,
                    pos.into_tensor_arg(),
                    pos_out.into_tensor_arg(),
                    rows.target.into_tensor_arg(),
                    self.lm_pos.into_tensor_arg(),
                    self.consts.into_tensor_arg(),
                    partial.into_tensor_arg(),
                    (i * self.chunk_rows) as u32 / wg,
                    rows.rows as u32,
                    l as u32,
                    c(weight),
                    extent,
                    wg,
                    log2_wg,
                );
            }
        }
    }

    /// Read the correlation and the RMS radius of the last epoch back.
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// `(correlation, radius)`.
    pub(crate) fn read_stats(&self, client: &Client) -> Result<(f64, f64), ManifoldsError> {
        let v = self.consts.clone().read(client)?;
        Ok((v[7].to_f64().unwrap(), v[5].to_f64().unwrap().sqrt()))
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::lmc::LmcParams;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use faer::Mat;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// Values of all rows of a set in row-major order.
    fn untile(rows: &LmcRows<f32>, l: usize, wg: usize, client: &Client) -> Vec<f32> {
        let v = rows.target.clone().read(client).unwrap();
        (0..rows.rows)
            .flat_map(|i| (0..l).map(move |j| (i / wg * wg * l) + j * wg + i % wg))
            .map(|at| v[at])
            .collect()
    }

    /// Target, constants and displacements against the CPU term.
    fn check_against_cpu(metric: &str, moved: bool, several_chunks: bool) {
        let what = format!("{metric}, moved {moved}, several chunks {several_chunks}");
        let (n, d) = (3_000, 7);
        let mut rng = StdRng::seed_from_u64(5);
        let mut data = Mat::<f32>::from_fn(n, d, |_, k| {
            3.0 + rng.random_range(-1.0f32..1.0) / (k + 1) as f32
        });
        // an exact duplicate and a zero row
        for k in 0..d {
            data[(1, k)] = data[(0, k)];
            data[(2, k)] = 0.0;
        }
        let pos: Vec<[f64; 2]> = (0..n)
            .map(|_| [rng.random_range(-40.0..40.0), rng.random_range(-20.0..20.0)])
            .map(|p: [f64; 2]| p.map(|v| v as f32 as f64))
            .collect();
        let params = LmcParams::new(0.5f32, 1.0, 0.2, None, None);
        let new_state = || LmcState::new(params, data.as_ref(), metric, 3).unwrap();

        let mut cpu = new_state();
        let ep = cpu.begin_epoch(|i| pos[i], 0, 100, 1.0).unwrap();

        let client = <WgpuRuntime>::client(&WgpuDevice::default());
        let mut limits = GpuLimits::from_client(&client);
        if several_chunks {
            limits.max_binding_bytes = 1_024 * 64 * 4;
        }
        let wg = 256usize;
        // 7 is coprime to n
        let order: Vec<usize> = (0..n).map(|i| if moved { i * 7 % n } else { i }).collect();
        let mut state = new_state();
        let (weight, redrawn) = state.next_epoch(0, 100, 1.0).unwrap();
        assert!(redrawn);
        assert_eq!(state.landmarks, cpu.landmarks);
        let given = moved.then_some(order.as_slice());
        let mut dev = LmcGpu::new(&state, given, wg as u32, &limits, &client).unwrap();
        assert_eq!(dev.chunks.len(), if several_chunks { 3 } else { 1 });
        dev.refresh(&state, &client).unwrap();

        let l = dev.l;
        let target: Vec<f32> = dev
            .chunks
            .iter()
            .flat_map(|c| untile(c, l, wg, &client))
            .collect();
        for (i, &old) in order.iter().enumerate() {
            for j in 0..l {
                let (a, b) = (target[i * l + j], cpu.target[old * l + j]);
                assert!((a - b).abs() < 1e-3, "{what}: rank {a} vs {b}");
            }
        }

        let flat: Vec<f32> = order
            .iter()
            .flat_map(|&old| pos[old].map(|v| v as f32))
            .collect();
        let tensor = |v: &[f32]| GpuTensor::from_slice(v, vec![v.len()], &client).unwrap();
        let n_cubes = n.div_ceil(wg);
        let pos_in = tensor(&flat);
        let out = tensor(&vec![0.0; 2 * n]);
        let mean = tensor(&vec![1.0; 2 * n_cubes]);
        dev.enqueue(&client, &pos_in, &out, &mean, false, weight);

        let c = dev.consts.clone().read(&client).unwrap();
        let want = [
            ep.mean_a,
            ep.mean_b,
            ep.inv_ab,
            ep.r_aa,
            ep.soft_sq,
            ep.radius * ep.radius,
            LMC_STEP_CAP * ep.radius,
            ep.corr,
        ];
        for (k, (&got, want)) in c.iter().zip(want).enumerate() {
            // the correlation is near zero, and r / sd_a^2 with it
            let tol = if k == 3 || k == 7 {
                1e-5
            } else {
                1e-4 * want.abs()
            };
            assert!(
                (got as f64 - want).abs() < tol,
                "{what}: {k}: {got} vs {want}"
            );
        }

        let out = out.read(&client).unwrap();
        let (mut largest, mut sums) = (0.0f64, [0.0f64; 2]);
        for (i, &old) in order.iter().enumerate() {
            let want = cpu.step(old, pos[old], &ep);
            for k in 0..2 {
                let got = out[2 * i + k] as f64;
                largest = largest.max(want[k].abs());
                sums[k] += got;
                assert!(
                    (got - want[k]).abs() < 1e-4 * ep.radius,
                    "{what}: {got} vs {}",
                    want[k]
                );
            }
        }
        assert!(
            largest > 0.01 * ep.radius,
            "{what}: steps too small to test"
        );
        let mean = mean.read(&client).unwrap();
        for k in 0..2 {
            let total: f64 = (0..n_cubes).map(|c| mean[2 * c + k] as f64 - 1.0).sum();
            assert!(
                (total - sums[k]).abs() < 1e-2,
                "{what}: {total} vs {}",
                sums[k]
            );
        }

        // the same step, asking for the extent; the partials start out stale
        let moved_out = tensor(&vec![0.0; 2 * n]);
        let ext = tensor(&vec![1e6; 2 * n_cubes]);
        dev.enqueue(&client, &pos_in, &moved_out, &ext, true, weight);
        assert_eq!(moved_out.read(&client).unwrap(), out, "{what}");
        let ext = ext.read(&client).unwrap();
        for (c, part) in out.chunks(2 * wg).enumerate() {
            let lo = part.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = part.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!([ext[2 * c], ext[2 * c + 1]], [lo, hi], "{what}: cube {c}");
        }
    }

    #[test]
    fn test_lmc_gpu_matches_cpu() {
        for metric in ["euclidean", "cosine"] {
            for (moved, several_chunks) in [(false, false), (true, false), (true, true)] {
                check_against_cpu(metric, moved, several_chunks);
            }
        }
    }
}
