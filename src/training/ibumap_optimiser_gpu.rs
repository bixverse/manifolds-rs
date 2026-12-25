//! Device-resident ibUMAP: UMAP attraction over the sampled edges plus a
//! dense repulsive field on an FFT grid, the GPU twin of the CPU
//! [`IbumapField::Displacement`](crate::training::ibumap_optimiser) path.
//!
//! The grid has one node per box, so the charge grid is the box occupancy:
//! one atomic count per point replaces the splat, and the field of a point is
//! the value at its box node. Per epoch:
//!
//! 1. count points per box
//! 2. write the counts into the zero-padded grid and forward 2D FFT
//! 3. multiply by the spectra of `K dx` and `K dy`, packed as one complex
//!    product, and inverse 2D FFT
//! 4. one thread per point: attraction over the edges the schedule fires,
//!    hub damping, the field at its box with the norm clip, the SGD step,
//!    and per-workgroup partials of the new extent
//! 5. in anchor UMAP, the distance-correlation step, see [`super::lmc_gpu`],
//!    which rewrites the extent partials
//! 6. advance the edge schedule
//!
//! The extent is read back every epoch to place the grid, as ibUMAP does.
//! The box count is capped at [`IBFFT_MAX_BOXES_GPU`] so the padded grid fits
//! the GPU FFT.

#![allow(missing_docs)] // cubecl weirdness

use cubecl::prelude::*;
use cubecl::Device;
use cubecl_utils_rs::prelude::*;
use rayon::prelude::*;

use crate::prelude::*;
use crate::training::ibumap_optimiser::*;
use crate::training::lmc_gpu::LmcGpu;
use crate::training::umap_csr::{check_graph_size, UmapCsrGraph, GRAD_CLIP_VAL, GRAD_REP_EPS};
use crate::training::umap_optimiser_gpu::{umap_edge_schedule_update, HILBERT_MIN_N};
use crate::training::umap_optimisers::UmapOptimParams;
use crate::utils::fft2d_gpu::{Fft2dPlan, FFT2D_MAX_N, FFT2D_MIN_N};
use crate::utils::lmc::LmcState;
use crate::utils::math::hilbert_order;

////////////
// Consts //
////////////

const _: () = assert!(2 * IBFFT_MAX_BOXES_GPU <= FFT2D_MAX_N);

/// Preferred workgroup width before device clamping. Rounded down to a power
/// of two for the extent reductions. Not tuned.
const IBUMAP_GPU_WORKGROUP_SIZE: u32 = 256;

/// Epochs between progress lines at normal verbosity.
const PRINT_EVERY: usize = 50;

/////////////
// Kernels //
/////////////

/// Box of every point, and the occupancy count per box.
///
/// ### Params
///
/// * `pos` - Interleaved positions `[2n]`
/// * `box_id` - Output box index `by * nb + bx` `[n]`
/// * `box_count` - Per-box counters `[nb^2]`, zero on entry
/// * `n` - Number of points
/// * `nb` - Boxes per side
/// * `coord_min` - Lower grid edge, the same on both axes
/// * `box_width` - Box width
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn ibumap_bin<F: Float + CubeElement + LaunchArg>(
    pos: &Tensor<F>,
    box_id: &mut Tensor<u32>,
    box_count: &Tensor<Atomic<u32>>,
    n: u32,
    nb: u32,
    coord_min: F,
    box_width: F,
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
    let b = u32::cast_from(fy) * nb + u32::cast_from(fx);
    box_id[i as usize] = b;
    box_count[b as usize].fetch_add(1u32);
}

/// Box counts into the zero-padded charge grid, resetting the counts.
///
/// ### Params
///
/// * `box_count` - Per-box counters `[nb^2]`, zeroed on exit
/// * `g_re` - Output grid, real `[n_fft^2]`
/// * `g_im` - Output grid, imaginary, zeroed `[n_fft^2]`
/// * `nb` - Boxes per side
/// * `n_fft` - Grid side
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn ibumap_charge_grid<F: Float + CubeElement + LaunchArg>(
    box_count: &Tensor<Atomic<u32>>,
    g_re: &mut Tensor<F>,
    g_im: &mut Tensor<F>,
    nb: u32,
    n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= n_fft * n_fft {
        terminate!();
    }
    let gy = idx / n_fft;
    let gx = idx % n_fft;
    let mut v = F::new(0.0_f32);
    if gy < nb && gx < nb {
        let b = gy * nb + gx;
        v = F::cast_from(box_count[b as usize].load());
        box_count[b as usize].store(0u32);
    }
    g_re[idx as usize] = v;
    g_im[idx as usize] = F::new(0.0_f32);
}

/// Spatial kernels `K dx` and `K dy` for the spectrum rebuild, pre-scaled by
/// `1 / n_fft^2`, with ibUMAP's kernel
/// `K = min(2 gamma b / ((eps + d^2) (1 + a d^(2b))), cap)`.
///
/// Element `(r, c)` of kernel `t` holds the kernel at offset
/// `((c - m) h, (r - m) h)` for `1 <= r, c <= 2m - 1`, zero elsewhere.
///
/// ### Params
///
/// * `k_re` - Output `[2 * n_fft^2]`
/// * `k_im` - Output, zeroed
/// * `m` - Grid nodes per side
/// * `h` - Node spacing
/// * `scale` - `1 / n_fft^2`
/// * `a`, `b` - UMAP curve parameters
/// * `two_gamma_b` - `2 gamma b`
/// * `eps` - Additive guard on the squared distance
/// * `cap` - Kernel cap
/// * `n_fft` - Grid side
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn ibumap_kernel_fill<F: Float + CubeElement + LaunchArg>(
    k_re: &mut Tensor<F>,
    k_im: &mut Tensor<F>,
    m: u32,
    h: F,
    scale: F,
    a: F,
    b: F,
    two_gamma_b: F,
    eps: F,
    cap: F,
    n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    let nn = n_fft * n_fft;
    if idx >= 2u32 * nn {
        terminate!();
    }
    let t = idx / nn;
    let rem = idx % nn;
    let r = rem / n_fft;
    let c = rem % n_fft;

    let mut v = F::new(0.0_f32);
    if r >= 1u32 && r < 2u32 * m && c >= 1u32 && c < 2u32 * m {
        let dx = (F::cast_from(c) - F::cast_from(m)) * h;
        let dy = (F::cast_from(r) - F::cast_from(m)) * h;
        let d2 = dx * dx + dy * dy;
        // both kernels vanish at the origin; skipping it also keeps pow(0, b)
        // out of the arithmetic
        if d2 > F::new(0.0_f32) {
            let k = F::min(
                two_gamma_b / ((eps + d2) * (a * F::powf(d2, b) + F::new(1.0_f32))),
                cap,
            );
            if t == 0u32 {
                v = k * dx;
            } else {
                v = k * dy;
            }
        }
    }
    k_re[idx as usize] = v * scale;
    k_im[idx as usize] = F::new(0.0_f32);
}

/// Multiply the charge spectrum by the two kernel spectra in place, packed so
/// one inverse gives both field components.
///
/// Both products have real inverses, so `W K_x + i W K_y` inverts to
/// `F_x + i F_y`. Elementwise, so it works on the transposed spectra.
///
/// ### Params
///
/// * `g_re` - Charge spectrum, real `[n_fft^2]`; overwritten by the product
/// * `g_im` - Charge spectrum, imaginary; overwritten
/// * `k_re` - Kernel spectra, real `[2 * n_fft^2]`
/// * `k_im` - Kernel spectra, imaginary
/// * `nn` - `n_fft^2`
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn ibumap_hadamard<F: Float + CubeElement + LaunchArg>(
    g_re: &mut Tensor<F>,
    g_im: &mut Tensor<F>,
    k_re: &Tensor<F>,
    k_im: &Tensor<F>,
    nn: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= nn {
        terminate!();
    }
    let wr = g_re[idx as usize];
    let wi = g_im[idx as usize];
    let kxr = k_re[idx as usize];
    let kxi = k_im[idx as usize];
    let kyr = k_re[(nn + idx) as usize];
    let kyi = k_im[(nn + idx) as usize];

    let ar = wr * kxr - wi * kxi;
    let ai = wr * kxi + wi * kxr;
    let br = wr * kyr - wi * kyi;
    let bi = wr * kyi + wi * kyr;

    // A + i B
    g_re[idx as usize] = ar - bi;
    g_im[idx as usize] = ai + br;
}

/// Attraction, field and SGD step per point, plus per-workgroup partials of
/// the new extent.
///
/// Attraction: every edge of the point's CSR row whose sampling cursor has
/// come due adds `alpha * clip(g (y_i - y_j))`, with UMAP's attractive
/// coefficient `g` and a per-component clip. The sum is scaled by the hub
/// damping. Repulsion: the field at the point's box node, scaled by
/// `alpha * e_i` and norm-clipped to `rep_lim`. Positions are ping-ponged
/// because the attraction reads neighbours.
///
/// ### Params
///
/// * `pos_in` - Positions before the step `[2n]`
/// * `pos_out` - Positions after the step `[2n]`
/// * `field_re` - Convolved grid, `F_x` `[n_fft^2]`
/// * `field_im` - Convolved grid, `F_y` `[n_fft^2]`
/// * `box_id` - Box per point `[n]`
/// * `node_edge_offsets` - CSR row pointers `[n + 1]`
/// * `csr_other_node` - Other endpoint per CSR entry `[n_entries]`
/// * `epoch_of_next_sample` - Sampling cursor per CSR entry `[n_entries]`
/// * `rep_weight` - Repulsion weight `e_i` per point `[n]`
/// * `damp` - Attraction damping per point `[n]`
/// * `ext_partial` - Output per-cube `[min, max]` over both coordinates of
///   the new positions `[2 * n_cubes]`
/// * `n` - Number of points
/// * `nb` - Boxes per side
/// * `n_fft` - Grid side
/// * `epoch_f` - Current epoch
/// * `alpha` - Learning rate this epoch
/// * `a`, `b` - UMAP curve parameters
/// * `two_ab` - `2 a b`
/// * `clip` - Per-component clip of an attractive term
/// * `rep_lim` - Norm cap of the repulsive step
/// * `norm_eps` - Guard on the norm in the clip
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
/// * `plane_rows` - Walk the CSR one row per plane, lanes striding the row's
///   entries, so the CSR reads coalesce; comptime. Needs a fixed plane size
///   dividing `wg`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn ibumap_update<F: Float + CubeElement + LaunchArg>(
    pos_in: &Tensor<F>,
    pos_out: &mut Tensor<F>,
    field_re: &Tensor<F>,
    field_im: &Tensor<F>,
    box_id: &Tensor<u32>,
    node_edge_offsets: &Tensor<u32>,
    csr_other_node: &Tensor<u32>,
    epoch_of_next_sample: &Tensor<F>,
    rep_weight: &Tensor<F>,
    damp: &Tensor<F>,
    ext_partial: &mut Tensor<F>,
    n: u32,
    nb: u32,
    n_fft: u32,
    epoch_f: F,
    alpha: F,
    a: F,
    b: F,
    two_ab: F,
    clip: F,
    rep_lim: F,
    norm_eps: F,
    #[comptime] wg: u32,
    #[comptime] log2_wg: u32,
    #[comptime] plane_rows: bool,
) {
    let mut sh_lo = Shared::<[F]>::new_slice(wg as usize);
    let mut sh_hi = Shared::<[F]>::new_slice(wg as usize);
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let u = UNIT_POS_X;
    let i = cube * wg + u;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // neutral elements; f32 range covers any embedding
    let mut lo = F::new(3.0e38_f32);
    let mut hi = F::new(-3.0e38_f32);
    let mut xi = zero;
    let mut yi = zero;
    if i < n {
        xi = pos_in[(2u32 * i) as usize];
        yi = pos_in[(2u32 * i + 1u32) as usize];
    }
    let mut ax = zero;
    let mut ay = zero;
    if plane_rows {
        // one row at a time per plane: the lanes stride the row's entries so
        // the CSR reads are coalesced, and lane r keeps row r
        let lane = UNIT_POS_PLANE;
        let row0 = i - lane;
        for r in 0..PLANE_DIM {
            let row = row0 + r;
            if row >= n {
                break;
            }
            let rx = plane_shuffle(xi, r);
            let ry = plane_shuffle(yi, r);
            let mut sx = zero;
            let mut sy = zero;
            let end = node_edge_offsets[(row + 1u32) as usize];
            let mut p = node_edge_offsets[row as usize] + lane;
            while p < end {
                if epoch_of_next_sample[p as usize] <= epoch_f {
                    let j = csr_other_node[p as usize];
                    let dx = rx - pos_in[(2u32 * j) as usize];
                    let dy = ry - pos_in[(2u32 * j + 1u32) as usize];
                    let d2 = dx * dx + dy * dy;
                    if d2 > zero {
                        let pb = F::powf(d2, b);
                        let g = -two_ab * (pb / d2) / (a * pb + one);
                        sx += alpha * F::max(F::min(g * dx, clip), -clip);
                        sy += alpha * F::max(F::min(g * dy, clip), -clip);
                    }
                }
                p += PLANE_DIM;
            }
            let tx = plane_sum(sx);
            let ty = plane_sum(sy);
            if lane == r {
                ax = tx;
                ay = ty;
            }
        }
    } else if i < n {
        let end = node_edge_offsets[(i + 1u32) as usize];
        let mut p = node_edge_offsets[i as usize];
        while p < end {
            if epoch_of_next_sample[p as usize] <= epoch_f {
                let j = csr_other_node[p as usize];
                let dx = xi - pos_in[(2u32 * j) as usize];
                let dy = yi - pos_in[(2u32 * j + 1u32) as usize];
                let d2 = dx * dx + dy * dy;
                if d2 > zero {
                    let pb = F::powf(d2, b);
                    let g = -two_ab * (pb / d2) / (a * pb + one);
                    ax += alpha * F::max(F::min(g * dx, clip), -clip);
                    ay += alpha * F::max(F::min(g * dy, clip), -clip);
                }
            }
            p += 1u32;
        }
    }

    if i < n {
        let bx = box_id[i as usize];
        let o = (nb + bx / nb) * n_fft + nb + bx % nb;
        let s = alpha * rep_weight[i as usize];
        let mut rx = field_re[o as usize] * s;
        let mut ry = field_im[o as usize] * s;
        let norm = F::sqrt(rx * rx + ry * ry);
        if norm > rep_lim {
            let f = rep_lim / (norm + norm_eps);
            rx *= f;
            ry *= f;
        }

        let dmp = damp[i as usize];
        let nx = xi + ax * dmp + rx;
        let ny = yi + ay * dmp + ry;
        pos_out[(2u32 * i) as usize] = nx;
        pos_out[(2u32 * i + 1u32) as usize] = ny;
        lo = F::min(nx, ny);
        hi = F::max(nx, ny);
    }

    sh_lo[u as usize] = lo;
    sh_hi[u as usize] = hi;
    sync_cube();
    #[unroll]
    for k in 0..log2_wg {
        let s = (1u32 << log2_wg) >> (k + 1);
        if u < s {
            let l = sh_lo[(u + s) as usize];
            let h = sh_hi[(u + s) as usize];
            sh_lo[u as usize] = F::min(sh_lo[u as usize], l);
            sh_hi[u as usize] = F::max(sh_hi[u as usize], h);
        }
        sync_cube();
    }
    if u == 0u32 {
        ext_partial[(2u32 * cube) as usize] = sh_lo[0usize];
        ext_partial[(2u32 * cube + 1u32) as usize] = sh_hi[0usize];
    }
}

//////////////////
// Device state //
//////////////////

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
fn plan_cubes(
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

/// Grid buffers and kernel spectra for one box count and box width.
struct IbGrid<T: ManifoldsFloatGpu> {
    /// Boxes per side
    n_boxes: usize,
    /// Quantisation level of the box width, the cache key with `n_boxes`
    level: i64,
    /// Box width
    width: f64,
    /// FFT grid side
    n_fft: usize,
    /// FFT plan for the charge grid
    plan_1: Fft2dPlan,
    /// Per-box counters `[nb^2]`
    box_count: GpuTensor<u32>,
    /// Charge grid, then the convolved field, real `[n_fft^2]`
    g_re: GpuTensor<T>,
    /// Charge grid, then the convolved field, imaginary
    g_im: GpuTensor<T>,
    /// Spectrum and product, transposed, real `[n_fft^2]`
    tmp_re: GpuTensor<T>,
    /// Spectrum and product, transposed, imaginary
    tmp_im: GpuTensor<T>,
    /// Kernel spectra `[K dx, K dy]`, transposed, real `[2 * n_fft^2]`
    k_re: GpuTensor<T>,
    /// Kernel spectra, imaginary
    k_im: GpuTensor<T>,
    /// Spatial kernels for a refill, real `[2 * n_fft^2]`; clobbered
    spatial_re: GpuTensor<T>,
    /// Spatial kernels for a refill, imaginary
    spatial_im: GpuTensor<T>,
    /// Batched FFT plan for the two kernels
    plan_2: Fft2dPlan,
    /// One cube per `wg` grid elements
    cubes_grid: CubeCount,
    /// One cube per `wg` elements of the two kernels
    cubes_kernel: CubeCount,
}

impl<T: ManifoldsFloatGpu> IbGrid<T> {
    /// Allocate the grid for a box count and compute the kernel spectra.
    ///
    /// ### Params
    ///
    /// * `n_boxes`, `width`, `level` - From [`ibfft_grid_size`]
    /// * `params` - Supplies `a`, `b` and `gamma`
    /// * `wg` - Workgroup width
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The grid, spectra ready.
    fn new(
        (n_boxes, width, level): (usize, f64, i64),
        params: &UmapOptimParams<T>,
        wg: u32,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let nf = (2 * n_boxes).next_power_of_two().max(FFT2D_MIN_N);
        let nn = nf * nf;
        let (cubes_grid, _) = plan_cubes("ibumap_charge_grid", nn, wg, limits)?;
        let (cubes_kernel, _) = plan_cubes("ibumap_kernel_fill", 2 * nn, wg, limits)?;
        let mut grid = Self {
            n_boxes,
            level,
            width,
            n_fft: nf,
            plan_1: Fft2dPlan::new(nf, 1, limits)?,
            plan_2: Fft2dPlan::new(nf, 2, limits)?,
            box_count: GpuTensor::from_slice(
                &vec![0u32; n_boxes * n_boxes],
                vec![n_boxes * n_boxes],
                client,
            )?,
            g_re: GpuTensor::empty(vec![nn], client)?,
            g_im: GpuTensor::empty(vec![nn], client)?,
            tmp_re: GpuTensor::empty(vec![nn], client)?,
            tmp_im: GpuTensor::empty(vec![nn], client)?,
            k_re: GpuTensor::empty(vec![2 * nn], client)?,
            k_im: GpuTensor::empty(vec![2 * nn], client)?,
            spatial_re: GpuTensor::empty(vec![2 * nn], client)?,
            spatial_im: GpuTensor::empty(vec![2 * nn], client)?,
            cubes_grid,
            cubes_kernel,
        };
        grid.refill(width, level, params, wg, client);
        Ok(grid)
    }

    /// Recompute the kernel spectra for a new box width, keeping the buffers.
    ///
    /// ### Params
    ///
    /// * `width`, `level` - From [`ibfft_grid_size`], same box count
    /// * `params` - Supplies `a`, `b` and `gamma`
    /// * `wg` - Workgroup width
    /// * `client` - CubeCL compute client
    fn refill(
        &mut self,
        width: f64,
        level: i64,
        params: &UmapOptimParams<T>,
        wg: u32,
        client: &Client,
    ) {
        self.width = width;
        self.level = level;
        let nf = self.n_fft;
        let nn = nf * nf;
        let f = |v: f64| T::from_f64(v).unwrap();
        let b = params.b.to_f64().unwrap();
        unsafe {
            ibumap_kernel_fill::launch_unchecked::<T>(
                client,
                self.cubes_kernel.clone(),
                CubeDim::new_1d(wg),
                self.spatial_re.into_tensor_arg(),
                self.spatial_im.into_tensor_arg(),
                self.n_boxes as u32,
                f(width),
                f(1.0 / nn as f64),
                params.a,
                params.b,
                f(2.0 * params.gamma.to_f64().unwrap() * b),
                f(GRAD_REP_EPS),
                f(IBFFT_KERNEL_CLIP),
                nf as u32,
                wg,
            );
        }
        self.plan_2.forward_transposed(
            client,
            &self.spatial_re,
            &self.spatial_im,
            &self.k_re,
            &self.k_im,
            nf,
        );
    }

    /// Enqueue the field for the positions in `pos`, leaving `F_x` in
    /// `g_re` and `F_y` in `g_im`, and the box of every point in `box_id`.
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    /// * `st` - Point state; reads `pos_a`, writes `box_id`
    /// * `coord_min` - Lower grid edge
    fn enqueue_field(&self, client: &Client, st: &IbState<T>, coord_min: f64) {
        let nb = self.n_boxes as u32;
        let nf = self.n_fft as u32;
        let wg = st.wg;
        let dim = CubeDim::new_1d(wg);
        unsafe {
            ibumap_bin::launch_unchecked::<T>(
                client,
                st.cubes_pts.clone(),
                dim,
                st.pos_a.into_tensor_arg(),
                st.box_id.into_tensor_arg(),
                self.box_count.into_tensor_arg(),
                st.n as u32,
                nb,
                T::from_f64(coord_min).unwrap(),
                T::from_f64(self.width).unwrap(),
                wg,
            );
            ibumap_charge_grid::launch_unchecked::<T>(
                client,
                self.cubes_grid.clone(),
                dim,
                self.box_count.into_tensor_arg(),
                self.g_re.into_tensor_arg(),
                self.g_im.into_tensor_arg(),
                nb,
                nf,
                wg,
            );
        }
        // only the first nb rows hold charges and only rows nb..2nb are read
        self.plan_1.forward_transposed(
            client,
            &self.g_re,
            &self.g_im,
            &self.tmp_re,
            &self.tmp_im,
            self.n_boxes,
        );
        unsafe {
            ibumap_hadamard::launch_unchecked::<T>(
                client,
                self.cubes_grid.clone(),
                dim,
                self.tmp_re.into_tensor_arg(),
                self.tmp_im.into_tensor_arg(),
                self.k_re.into_tensor_arg(),
                self.k_im.into_tensor_arg(),
                nf * nf,
                wg,
            );
        }
        self.plan_1.inverse_from_transposed(
            client,
            &self.tmp_re,
            &self.tmp_im,
            &self.g_re,
            &self.g_im,
            self.n_boxes..2 * self.n_boxes,
        );
    }
}

/// Grid-independent device state.
struct IbState<T: ManifoldsFloatGpu> {
    /// Positions, current `[2n]`
    pos_a: GpuTensor<T>,
    /// Positions, next `[2n]`
    pos_b: GpuTensor<T>,
    /// Box per point `[n]`
    box_id: GpuTensor<u32>,
    /// CSR row pointers `[n + 1]`
    offsets: GpuTensor<u32>,
    /// Other endpoint per CSR entry `[n_edges]`
    other: GpuTensor<u32>,
    /// Sampling period per CSR entry `[n_edges]`
    epochs_per_sample: GpuTensor<T>,
    /// Sampling cursor per CSR entry `[n_edges]`
    next_sample: GpuTensor<T>,
    /// Repulsion weight per point `[n]`
    rep_weight: GpuTensor<T>,
    /// Attraction damping per point `[n]`
    damp: GpuTensor<T>,
    /// Per-cube extent partials `[2 * n_cubes]`
    ext_partial: GpuTensor<T>,
    /// Number of points
    n: usize,
    /// Number of CSR entries, each its own edge
    n_edges: usize,
    /// Workgroup width, a power of two
    wg: u32,
    /// One cube per `wg` points
    cubes_pts: CubeCount,
    /// One cube per `wg` edges
    cubes_edges: CubeCount,
}

//////////
// Main //
//////////

/// Optimise a 2D UMAP embedding the ibUMAP way, on the GPU.
///
/// Same update as the CPU `optimise_embedding_ibumap` with the displacement
/// field: SGD with `alpha = lr (1 - t / T)`, attraction over the sampled
/// edges damped at hubs, and the grid field weighted by `m d_i / (2 n)` and
/// norm-clipped. The grid holds at most [`IBFFT_MAX_BOXES_GPU`] boxes per
/// side. From `HILBERT_MIN_N` points the nodes are relabelled along a
/// Hilbert curve over the initial layout; the result does not depend on the
/// labels beyond float summation order.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `graph` - Symmetric adjacency list, `graph[i]` holding `(j, weight)`
/// * `params` - `a`, `b`, `lr`, `gamma`, `n_epochs` and `neg_sample_rate`
///   are read
/// * `device` - CubeCL device
/// * `verbose` - `0` silent, `1` progress
///
/// ### Returns
///
/// `Ok(())` on success; `NoData` for an empty embedding, `IncorrectDim`
/// unless 2D, `NoGraphEdges` for a graph without edges, or a device error.
///
/// ### References
///
/// Chen et al., arXiv:2610.01445, 2026 (ibUMAP).
pub fn optimise_embedding_ibumap_gpu<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    device: Device,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    ibumap_gpu_impl(embd, graph, params, None, device, verbose)
}

/// [`optimise_embedding_ibumap_gpu`] with the landmark distance-correlation
/// term, the GPU twin of the CPU `optimise_anchor_ibumap`.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][2]`, overwritten with the result
/// * `graph` - Symmetric adjacency list, `graph[i]` holding `(j, weight)`
/// * `params` - As in [`optimise_embedding_ibumap_gpu`]
/// * `lmc` - Distance-correlation state. Its weight follows the decay of the
///   step size
/// * `device` - CubeCL device
/// * `verbose` - `0` silent, `1` progress
///
/// ### Returns
///
/// `Ok(())` on success; `GraphSizeMismatch` if `lmc` covers a different number
/// of points, further errors as [`optimise_embedding_ibumap_gpu`].
///
/// ### References
///
/// Chen et al., arXiv:2610.01445, 2026 (ibUMAP); Gildenblat & Pahnke,
/// AnchorMap, 2026.
pub fn optimise_anchor_ibumap_gpu<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    lmc: &mut LmcState<T>,
    device: Device,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    if lmc.data.nrows() != embd.len() {
        return Err(ManifoldsError::GraphSizeMismatch {
            n_graph: lmc.data.nrows(),
            n_embd: embd.len(),
        });
    }
    ibumap_gpu_impl(embd, graph, params, Some(lmc), device, verbose)
}

/// Shared device-resident ibUMAP loop.
///
/// ### Params
///
/// * `embd` - Initial embedding, overwritten with the result
/// * `graph` - Symmetric adjacency list
/// * `params` - Optimisation parameters
/// * `lmc` - Distance-correlation state, or `None`
/// * `device` - CubeCL device
/// * `verbose` - Verbosity level
///
/// ### Returns
///
/// `Ok(())` on success; errors as [`optimise_embedding_ibumap_gpu`].
fn ibumap_gpu_impl<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    mut lmc: Option<&mut LmcState<T>>,
    device: Device,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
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

    let mut pos = Vec::with_capacity(2 * n);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..n {
        let p = &embd[order.as_ref().map_or(k, |o| o[k])];
        for &v in &p[..2] {
            pos.push(v);
            let v = v.to_f64().unwrap();
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }

    let client = device.client();
    let limits = GpuLimits::from_client(&client);
    let wg = {
        let w = resolve_workgroup_size(IBUMAP_GPU_WORKGROUP_SIZE, &limits);
        1u32 << (31 - w.leading_zeros())
    };
    let (cubes_pts, n_cubes) = plan_cubes("ibumap_update", n, wg, &limits)?;
    let (cubes_edges, _) = plan_cubes("umap_edge_schedule_update", csr.n_edges, wg, &limits)?;
    let mut st = IbState {
        pos_a: GpuTensor::from_slice(&pos, vec![2 * n], &client)?,
        pos_b: GpuTensor::empty(vec![2 * n], &client)?,
        box_id: GpuTensor::empty(vec![n], &client)?,
        offsets: GpuTensor::from_slice(&csr.node_edge_offsets, vec![n + 1], &client)?,
        other: GpuTensor::from_slice(&csr.csr_other_node, vec![csr.n_edges], &client)?,
        epochs_per_sample: GpuTensor::from_slice(
            &csr.epochs_per_sample,
            vec![csr.n_edges],
            &client,
        )?,
        next_sample: GpuTensor::from_slice(&csr.epochs_per_sample, vec![csr.n_edges], &client)?,
        rep_weight: GpuTensor::from_slice(&rep_weight, vec![n], &client)?,
        damp: GpuTensor::from_slice(&damp, vec![n], &client)?,
        ext_partial: GpuTensor::empty(vec![2 * n_cubes], &client)?,
        n,
        n_edges: csr.n_edges,
        wg,
        cubes_pts,
        cubes_edges,
    };
    drop(csr);
    let mut lmc_gpu = match lmc.as_deref() {
        Some(state) => Some(LmcGpu::new(state, order.as_deref(), wg, &limits, &client)?),
        None => None,
    };

    let f = |v: f64| T::from_f64(v).unwrap();
    let two_ab = f(2.0) * params.a * params.b;
    let n_epochs_t = f(n_epochs as f64);
    let mut grid: Option<IbGrid<T>> = None;

    for epoch in 0..n_epochs {
        if epoch > 0 {
            let ext = st.ext_partial.clone().read(&client)?;
            (lo, hi) = ext
                .as_chunks::<2>()
                .0
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| {
                    (l.min(c[0].to_f64().unwrap()), h.max(c[1].to_f64().unwrap()))
                });
        }
        let size = ibfft_grid_size(n, hi - lo, IBFFT_MAX_BOXES_GPU);
        // the quantised width moves most epochs: refill the spectra in place
        // and reallocate only when the box count changes
        match grid.as_mut() {
            Some(g) if g.n_boxes == size.0 => {
                if g.level != size.2 {
                    g.refill(size.1, size.2, params, wg, &client);
                }
            }
            _ => grid = Some(IbGrid::new(size, params, wg, &limits, &client)?),
        }
        let g = grid.as_ref().expect("grid built above");
        g.enqueue_field(&client, &st, lo);

        let alpha = params.lr * (T::one() - f(epoch as f64) / n_epochs_t);
        let epoch_f = f(epoch as f64);
        unsafe {
            ibumap_update::launch_unchecked::<T>(
                &client,
                st.cubes_pts.clone(),
                CubeDim::new_1d(wg),
                st.pos_a.into_tensor_arg(),
                st.pos_b.into_tensor_arg(),
                g.g_re.into_tensor_arg(),
                g.g_im.into_tensor_arg(),
                st.box_id.into_tensor_arg(),
                st.offsets.into_tensor_arg(),
                st.other.into_tensor_arg(),
                st.next_sample.into_tensor_arg(),
                st.rep_weight.into_tensor_arg(),
                st.damp.into_tensor_arg(),
                st.ext_partial.into_tensor_arg(),
                n as u32,
                g.n_boxes as u32,
                g.n_fft as u32,
                epoch_f,
                alpha,
                params.a,
                params.b,
                two_ab,
                f(GRAD_CLIP_VAL),
                alpha * f(IBFFT_REPULSION_CLIP),
                f(IBFFT_NORM_EPS),
                wg,
                wg.trailing_zeros(),
                plane_partitions(wg, &limits).is_some(),
            );
        }
        let mut lmc_live = false;
        if let (Some(state), Some(dev)) = (lmc.as_deref_mut(), lmc_gpu.as_mut()) {
            let decay = 1.0 - epoch as f64 / n_epochs as f64;
            if let Some((weight, redrawn)) = state.next_epoch(epoch, n_epochs, decay) {
                if redrawn {
                    dev.refresh(state, &client)?;
                }
                dev.enqueue(&client, &st.pos_a, &st.pos_b, &st.ext_partial, true, weight);
                lmc_live = true;
            }
        }
        unsafe {
            umap_edge_schedule_update::launch_unchecked::<T>(
                &client,
                st.cubes_edges.clone(),
                CubeDim::new_1d(wg),
                st.epochs_per_sample.into_tensor_arg(),
                st.next_sample.into_tensor_arg(),
                st.n_edges as u32,
                epoch_f,
                wg,
            );
        }
        std::mem::swap(&mut st.pos_a, &mut st.pos_b);

        if verbosity.normal_verbosity() && ((epoch + 1) % PRINT_EVERY == 0 || epoch + 1 == n_epochs)
        {
            println!(
                "  Epoch {}/{} | span = {:.1} | n_boxes = {}",
                epoch + 1,
                n_epochs,
                hi - lo,
                g.n_boxes
            );
            if let (Some(dev), true) = (lmc_gpu.as_ref(), lmc_live) {
                let (corr, radius) = dev.read_stats(&client)?;
                println!("    distance correlation {corr:.4} | RMS radius {radius:.2}");
            }
        }
    }

    let out = st.pos_a.read(&client)?;
    for (k, xy) in out.as_chunks::<2>().0.iter().enumerate() {
        let old = order.as_ref().map_or(k, |o| o[k]);
        embd[old][0] = xy[0];
        embd[old][1] = xy[1];
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(all(test, feature = "fft_tsne"))]
mod tests {
    use super::*;
    use crate::utils::lmc::LmcParams;
    use cubecl::wgpu::WgpuDevice;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// Two clusters of `n / 2` points with random within-cluster kNN-like
    /// edges, and a jittered square start.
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
    fn test_ibumap_gpu_tracks_cpu() {
        let (start, graph) = two_clusters(2_000);
        for epochs in [1usize, 5] {
            let params = UmapOptimParams::<f32> {
                n_epochs: Some(epochs),
                ..UmapOptimParams::default_2d()
            };
            let mut cpu = start.clone();
            optimise_embedding_ibumap(&mut cpu, &graph, &params, IbumapField::Displacement, 0)
                .unwrap();
            let mut gpu = start.clone();
            optimise_embedding_ibumap_gpu(
                &mut gpu,
                &graph,
                &params,
                WgpuDevice::default().into(),
                0,
            )
            .unwrap();
            let rel = step_mismatch(&cpu, &gpu, &start);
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
    fn test_anchor_ibumap_gpu_tracks_cpu() {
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
            let on_gpu = |weight| {
                let mut embd = start.clone();
                let device = WgpuDevice::default().into();
                optimise_anchor_ibumap_gpu(
                    &mut embd,
                    &graph,
                    &params,
                    &mut state(weight),
                    device,
                    0,
                )
                .unwrap();
                embd
            };
            let mut cpu = start.clone();
            let field = IbumapField::Displacement;
            optimise_anchor_ibumap(&mut cpu, &graph, &params, field, &mut state(0.5), 0).unwrap();
            let gpu = on_gpu(0.5);
            let rel = step_mismatch(&cpu, &gpu, &start);
            assert!(rel < 1e-3, "{n} points: step mismatch {rel:.2e}");
            assert_eq!(gpu, on_gpu(0.5));

            let mut plain = start.clone();
            let device = WgpuDevice::default().into();
            optimise_embedding_ibumap_gpu(&mut plain, &graph, &params, device, 0).unwrap();
            assert_eq!(plain, on_gpu(0.0));
            assert!(step_mismatch(&plain, &gpu, &start) > 0.1);
        }
    }

    #[test]
    fn test_ibumap_gpu_rejects_bad_input() {
        let params = UmapOptimParams::<f32>::default_2d();
        let mut empty: Vec<Vec<f32>> = vec![];
        let res = optimise_embedding_ibumap_gpu(
            &mut empty,
            &[],
            &params,
            WgpuDevice::default().into(),
            0,
        );
        assert!(matches!(res, Err(ManifoldsError::NoData)));
        let mut three_d = vec![vec![0.0f32; 3]; 4];
        let res = optimise_embedding_ibumap_gpu(
            &mut three_d,
            &vec![vec![]; 4],
            &params,
            WgpuDevice::default().into(),
            0,
        );
        assert!(matches!(
            res,
            Err(ManifoldsError::IncorrectDim { n_dim: 3 })
        ));
    }
}
