//! Spline FFT repulsion of the device-resident t-SNE optimiser, see
//! `utils::spline`. The optimiser loop is in [`super::tsne_optimiser_gpu`].
//!
//! 1. every point adds its spline weights to the mesh as fixed-point integers
//! 2. forward 2D FFT, multiply by the corrected spectrum of `q`, inverse 2D
//!    FFT; `Z` is a sum over the charge spectrum, taken in the same launch
//! 3. read the gradient of the potential back at the points
//!
//! No bucketing: the atomics take care of points sharing nodes, and integer
//! sums do not depend on the order they are added in.

#![allow(missing_docs)] // cubecl weirdness

use cubecl::prelude::*;
use cubecl_utils_rs::prelude::*;

use crate::prelude::*;
use crate::training::tsne_optimiser::*;
use crate::training::tsne_optimiser_gpu::{plan_cubes, workgroup_sum, TsneGpuState};
use crate::utils::fft2d_gpu::{Fft2dPlan, FFT2D_MIN_N};
use crate::utils::spline::*;

/// [`SPLINE_NODES`] as the kernels use it.
const NODES: u32 = SPLINE_NODES as u32;

/////////////
// Helpers //
/////////////

/// Lower node of a mesh coordinate. Past the edge it snaps to the outermost
/// cell.
///
/// ### Params
///
/// * `s` - Coordinate in cells from the mesh edge
/// * `m` - Mesh nodes per axis
///
/// ### Returns
///
/// The first of the four nodes, as a float.
#[cube]
fn spline_cell<F: Float + CubeElement>(s: F, m: u32) -> F {
    let top = F::cast_from(m - NODES);
    F::max(F::min(F::floor(s), top), F::new(0.0_f32))
}

/// Position past the lower node, clamped to the cell.
///
/// ### Params
///
/// * `s` - Coordinate in cells from the mesh edge
/// * `c` - Lower node from [`spline_cell`]
///
/// ### Returns
///
/// The offset in `[0, 1]`.
#[cube]
fn spline_offset<F: Float + CubeElement>(s: F, c: F) -> F {
    F::max(F::min(s - c, F::new(1.0_f32)), F::new(0.0_f32))
}

/// Cubic B-spline weights of the four nodes around a point.
///
/// ### Params
///
/// * `u` - Position past the lower node, in cells
///
/// ### Returns
///
/// Weights of consecutive nodes.
#[cube]
fn spline_weights<F: Float + CubeElement>(u: F) -> Array<F> {
    let v = F::new(1.0_f32) - u;
    let two_thirds = F::new(2.0_f32 / 3.0_f32);
    let sixth = F::new(1.0_f32 / 6.0_f32);
    let half = F::new(0.5_f32);
    let mut w = Array::<F>::new(SPLINE_NODES);
    w[0] = sixth * v * v * v;
    w[1] = two_thirds - u * u + half * u * u * u;
    w[2] = two_thirds - v * v + half * v * v * v;
    w[3] = sixth * u * u * u;
    w
}

/// Derivatives of [`spline_weights`] with respect to `u`.
///
/// ### Params
///
/// * `u` - Position past the lower node, in cells
///
/// ### Returns
///
/// Derivatives of consecutive nodes.
#[cube]
fn spline_derivatives<F: Float + CubeElement>(u: F) -> Array<F> {
    let v = F::new(1.0_f32) - u;
    let half = F::new(0.5_f32);
    let mut d = Array::<F>::new(SPLINE_NODES);
    d[0] = -half * v * v;
    d[1] = u * (F::new(1.5_f32) * u - F::new(2.0_f32));
    d[2] = v * (F::new(2.0_f32) - F::new(1.5_f32) * v);
    d[3] = half * u * u;
    d
}

/////////////
// Kernels //
/////////////

/// Spread a unit charge per point onto the mesh, in fixed point.
///
/// ### Params
///
/// * `pos` - Interleaved positions `[2n]`
/// * `mesh` - Fixed-point charges `[m^2]`, zero on entry
/// * `n` - Number of points
/// * `m` - Mesh nodes per axis
/// * `half` - Half-width covered
/// * `inv_h` - Cells per embedding unit
/// * `scale` - Fixed-point scale
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne_spline_spread<F: Float + CubeElement + LaunchArg>(
    pos: &Tensor<F>,
    mesh: &Tensor<Atomic<u32>>,
    n: u32,
    m: u32,
    half: F,
    inv_h: F,
    scale: F,
    #[comptime] wg: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if i >= n {
        terminate!();
    }
    let sx = (pos[(2u32 * i) as usize] + half) * inv_h;
    let sy = (pos[(2u32 * i + 1u32) as usize] + half) * inv_h;
    let fx = spline_cell::<F>(sx, m);
    let fy = spline_cell::<F>(sy, m);
    let wx = spline_weights::<F>(spline_offset::<F>(sx, fx));
    let wy = spline_weights::<F>(spline_offset::<F>(sy, fy));
    let corner = u32::cast_from(fy) * m + u32::cast_from(fx);
    #[unroll]
    for a in 0..NODES {
        let w_y = wy[a as usize] * scale;
        #[unroll]
        for b in 0..NODES {
            let q = u32::cast_from(w_y * wx[b as usize] + F::new(0.5_f32));
            mesh[(corner + a * m + b) as usize].fetch_add(q);
        }
    }
}

/// Copy the charges to the zero-padded FFT grid and reset the mesh.
///
/// ### Params
///
/// * `mesh` - Fixed-point charges `[m^2]`, zeroed on exit
/// * `g_re` - Output grid, real `[n_fft^2]`
/// * `g_im` - Output grid, imaginary, zeroed
/// * `m` - Mesh nodes per axis
/// * `inv_scale` - Reciprocal of the fixed-point scale
/// * `n_fft` - Grid side; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne_spline_load<F: Float + CubeElement + LaunchArg>(
    mesh: &Tensor<Atomic<u32>>,
    g_re: &mut Tensor<F>,
    g_im: &mut Tensor<F>,
    m: u32,
    inv_scale: F,
    #[comptime] n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= n_fft * n_fft {
        terminate!();
    }
    let r = idx / n_fft;
    let c = idx % n_fft;
    let mut v = F::new(0.0_f32);
    if r < m && c < m {
        let at = (r * m + c) as usize;
        v = F::cast_from(mesh[at].load()) * inv_scale;
        mesh[at].store(0u32);
    }
    g_re[idx as usize] = v;
    g_im[idx as usize] = F::new(0.0_f32);
}

/// Multiply the charge spectrum by the kernel in place and sum `Z` over it.
///
/// Elementwise, so it works the same on the transposed spectrum the FFT plan
/// hands over. By Parseval the sum equals that of the potential over the
/// points.
///
/// ### Params
///
/// * `w_re` - Charge spectrum, real `[n_fft^2]`; the product on exit
/// * `w_im` - Charge spectrum, imaginary
/// * `kernel` - Real kernel spectrum `[n_fft^2]`
/// * `z_partial` - Output per-cube partial of `Z`, self terms included
///   `[n_cubes]`
/// * `nn` - `n_fft^2`; comptime
/// * `wg` - Workgroup width; comptime
/// * `log2_wg` - `log2(wg)`; comptime
#[cube(launch_unchecked)]
pub fn tsne_spline_convolve<F: Float + CubeElement>(
    w_re: &mut Tensor<F>,
    w_im: &mut Tensor<F>,
    kernel: &Tensor<F>,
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
        let re = w_re[idx as usize];
        let im = w_im[idx as usize];
        let k = kernel[idx as usize];
        w_re[idx as usize] = re * k;
        w_im[idx as usize] = im * k;
        z = (re * re + im * im) * k;
    }
    sh[u as usize] = z;
    workgroup_sum::<F>(&mut sh, u, log2_wg);
    if u == 0u32 {
        z_partial[cube as usize] = sh[0usize];
    }
}

/// Read the repulsive force back as the gradient of the potential.
///
/// ### Params
///
/// * `phi` - Potential in the `m x m` corner `[n_fft^2]`
/// * `pos` - Interleaved positions `[2n]`
/// * `rep` - Output raw repulsion `sum_j q^2 (y_i - y_j)` `[2n]`
/// * `n` - Number of points
/// * `m` - Mesh nodes per axis
/// * `half` - Half-width covered
/// * `inv_h` - Cells per embedding unit
/// * `n_fft` - Grid side; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne_spline_gather<F: Float + CubeElement + LaunchArg>(
    phi: &Tensor<F>,
    pos: &Tensor<F>,
    rep: &mut Tensor<F>,
    n: u32,
    m: u32,
    half: F,
    inv_h: F,
    #[comptime] n_fft: u32,
    #[comptime] wg: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if i >= n {
        terminate!();
    }
    let sx = (pos[(2u32 * i) as usize] + half) * inv_h;
    let sy = (pos[(2u32 * i + 1u32) as usize] + half) * inv_h;
    let fx = spline_cell::<F>(sx, m);
    let fy = spline_cell::<F>(sy, m);
    let ux = spline_offset::<F>(sx, fx);
    let uy = spline_offset::<F>(sy, fy);
    let wx = spline_weights::<F>(ux);
    let dx = spline_derivatives::<F>(ux);
    let wy = spline_weights::<F>(uy);
    let dy = spline_derivatives::<F>(uy);
    let corner = u32::cast_from(fy) * n_fft + u32::cast_from(fx);

    let mut gx = F::new(0.0_f32);
    let mut gy = F::new(0.0_f32);
    #[unroll]
    for a in 0..NODES {
        let mut s = F::new(0.0_f32);
        let mut d = F::new(0.0_f32);
        #[unroll]
        for b in 0..NODES {
            let v = phi[(corner + a * n_fft + b) as usize];
            s += v * wx[b as usize];
            d += v * dx[b as usize];
        }
        gx += d * wy[a as usize];
        gy += s * dy[a as usize];
    }
    // the gradient is per cell; q^2 d is -1/2 of the gradient of q
    let scale = F::new(-0.5_f32) * inv_h;
    rep[(2u32 * i) as usize] = scale * gx;
    rep[(2u32 * i + 1u32) as usize] = scale * gy;
}

/// Periodic grid of `q`, offset zero at element `(0, 0)`, scaled by
/// `1 / n_fft^2`.
///
/// ### Params
///
/// * `g_re` - Output grid `[n_fft^2]`
/// * `g_im` - Output, zeroed
/// * `h` - Node spacing
/// * `norm` - `1 / n_fft^2`
/// * `n_fft` - Grid side; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne_spline_kernel_fill<F: Float + CubeElement + LaunchArg>(
    g_re: &mut Tensor<F>,
    g_im: &mut Tensor<F>,
    h: F,
    norm: F,
    #[comptime] n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= n_fft * n_fft {
        terminate!();
    }
    let r = idx / n_fft;
    let c = idx % n_fft;
    let dy = F::cast_from(u32::min(r, n_fft - r)) * h;
    let dx = F::cast_from(u32::min(c, n_fft - c)) * h;
    g_re[idx as usize] = norm / (F::new(1.0_f32) + dx * dx + dy * dy);
    g_im[idx as usize] = F::new(0.0_f32);
}

/// Apply the spline correction to the spectrum of `q`.
///
/// ### Params
///
/// * `spec` - Spectrum of `q`, real part `[n_fft^2]`; the rest is zero
/// * `influence` - Correction per frequency `[n_fft]`
/// * `kernel` - Output kernel spectrum `[n_fft^2]`
/// * `n_fft` - Grid side; comptime
/// * `wg` - Workgroup width; comptime
#[cube(launch_unchecked)]
pub fn tsne_spline_kernel_correct<F: Float + CubeElement>(
    spec: &Tensor<F>,
    influence: &Tensor<F>,
    kernel: &mut Tensor<F>,
    #[comptime] n_fft: u32,
    #[comptime] wg: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg + UNIT_POS_X;
    if idx >= n_fft * n_fft {
        terminate!();
    }
    kernel[idx as usize] =
        spec[idx as usize] * influence[(idx / n_fft) as usize] * influence[(idx % n_fft) as usize];
}

//////////
// Grid //
//////////

/// Mesh, kernel spectrum and buffers for one grid geometry.
pub(crate) struct SplineGrid<T: ManifoldsFloatGpu> {
    /// Boxes per axis of the shared grid rule
    n_boxes: usize,
    /// Half-width covered, in embedding units
    half: f64,
    /// FFT grid side
    n_fft: usize,
    /// FFT plan for one grid
    plan: Fft2dPlan,
    /// Fixed-point charges `[m^2]`, zero between epochs
    mesh: GpuTensor<u32>,
    /// Charge grid, then the potential, real `[n_fft^2]`
    g_re: GpuTensor<T>,
    /// Charge grid, then the potential, imaginary
    g_im: GpuTensor<T>,
    /// Spectrum, transposed, real `[n_fft^2]`
    w_re: GpuTensor<T>,
    /// Spectrum, transposed, imaginary
    w_im: GpuTensor<T>,
    /// Corrected spectrum of `q` `[n_fft^2]`
    kernel: GpuTensor<T>,
    /// Partials of `Z` `[n_zp]`
    pub(crate) z_partial: GpuTensor<T>,
    /// Number of cubes in `cubes`, one `Z` partial each
    pub(crate) n_zp: usize,
    /// One cube per `wg` grid elements
    cubes: CubeCount,
}

impl<T: ManifoldsFloatGpu> SplineGrid<T> {
    /// Allocate the buffers and compute the kernel spectrum on the device.
    ///
    /// ### Params
    ///
    /// * `half_span` - Largest absolute coordinate of the embedding
    /// * `wg` - Workgroup width
    /// * `limits` - Device limits
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The grid, kernel ready.
    pub(crate) fn new(
        half_span: f64,
        wg: u32,
        limits: &GpuLimits,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let (n_boxes, half) = fft_grid_geometry(half_span);
        let nf = (TSNE_SPLINE_FFT_PER_BOX * n_boxes)
            .next_power_of_two()
            .max(FFT2D_MIN_N);
        let nn = nf * nf;
        let m = nf / 2;
        let (cubes, n_zp) = plan_cubes("tsne_spline_convolve", nn, wg, limits)?;
        let grid = Self {
            n_boxes,
            half,
            n_fft: nf,
            plan: Fft2dPlan::new(nf, 1, limits)?,
            mesh: GpuTensor::from_slice(&vec![0u32; m * m], vec![m * m], client)?,
            g_re: GpuTensor::empty(vec![nn], client)?,
            g_im: GpuTensor::empty(vec![nn], client)?,
            w_re: GpuTensor::empty(vec![nn], client)?,
            w_im: GpuTensor::empty(vec![nn], client)?,
            kernel: GpuTensor::empty(vec![nn], client)?,
            z_partial: GpuTensor::empty(vec![n_zp], client)?,
            n_zp,
            cubes,
        };

        let influence: Vec<T> = spline_influence(nf)
            .into_iter()
            .map(|v| T::from_f64(v).unwrap())
            .collect();
        let influence = GpuTensor::from_slice(&influence, vec![nf], client)?;
        let dim = CubeDim::new_1d(wg);
        unsafe {
            tsne_spline_kernel_fill::launch_unchecked::<T>(
                client,
                grid.cubes.clone(),
                dim,
                grid.g_re.into_tensor_arg(),
                grid.g_im.into_tensor_arg(),
                T::from_f64(spline_spacing(half, nf)).unwrap(),
                T::from_f64(1.0 / nn as f64).unwrap(),
                nf as u32,
                wg,
            );
        }
        grid.plan
            .forward_transposed(client, &grid.g_re, &grid.g_im, &grid.w_re, &grid.w_im, nf);
        unsafe {
            tsne_spline_kernel_correct::launch_unchecked::<T>(
                client,
                grid.cubes.clone(),
                dim,
                grid.w_re.into_tensor_arg(),
                influence.into_tensor_arg(),
                grid.kernel.into_tensor_arg(),
                nf as u32,
                wg,
            );
        }
        Ok(grid)
    }

    /// Boxes per axis of the shared grid rule and the half-width.
    ///
    /// ### Returns
    ///
    /// `(n_boxes, half)` as [`fft_grid_is_stale`] takes them.
    pub(crate) fn geometry(&self) -> (usize, f64) {
        (self.n_boxes, self.half)
    }

    /// Enqueue the repulsion for the positions in `pos_a`. Leaves the raw
    /// forces in the state's `rep` and the `Z` partials in `z_partial`.
    ///
    /// ### Params
    ///
    /// * `client` - CubeCL compute client
    /// * `st` - Per-point device state
    pub(crate) fn enqueue_repulsion(&self, client: &Client, st: &TsneGpuState<T>) {
        let nf = self.n_fft as u32;
        let m = self.n_fft / 2;
        let wg = st.wg;
        let dim = CubeDim::new_1d(wg);
        let half = T::from_f64(self.half).unwrap();
        let inv_h = T::from_f64(1.0 / spline_spacing(self.half, self.n_fft)).unwrap();
        let scale = spline_charge_scale(st.n);

        unsafe {
            tsne_spline_spread::launch_unchecked::<T>(
                client,
                st.cubes_pts.clone(),
                dim,
                st.pos_a.into_tensor_arg(),
                self.mesh.into_tensor_arg(),
                st.n as u32,
                m as u32,
                half,
                inv_h,
                T::from_f64(scale).unwrap(),
                wg,
            );
            tsne_spline_load::launch_unchecked::<T>(
                client,
                self.cubes.clone(),
                dim,
                self.mesh.into_tensor_arg(),
                self.g_re.into_tensor_arg(),
                self.g_im.into_tensor_arg(),
                m as u32,
                T::from_f64(1.0 / scale).unwrap(),
                nf,
                wg,
            );
        }
        self.plan
            .forward_transposed(client, &self.g_re, &self.g_im, &self.w_re, &self.w_im, m);
        unsafe {
            tsne_spline_convolve::launch_unchecked::<T>(
                client,
                self.cubes.clone(),
                dim,
                self.w_re.into_tensor_arg(),
                self.w_im.into_tensor_arg(),
                self.kernel.into_tensor_arg(),
                self.z_partial.into_tensor_arg(),
                nf * nf,
                wg,
                st.log2_wg,
            );
        }
        self.plan.inverse_from_transposed(
            client,
            &self.w_re,
            &self.w_im,
            &self.g_re,
            &self.g_im,
            0..m,
        );
        unsafe {
            tsne_spline_gather::launch_unchecked::<T>(
                client,
                st.cubes_pts.clone(),
                dim,
                self.g_re.into_tensor_arg(),
                st.pos_a.into_tensor_arg(),
                st.rep.into_tensor_arg(),
                st.n as u32,
                m as u32,
                half,
                inv_h,
                nf,
                wg,
            );
        }
    }
}
