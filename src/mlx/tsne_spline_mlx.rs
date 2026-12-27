//! Spline FFT repulsion of the MLX t-SNE optimiser, see `utils::spline`. The
//! optimiser loop is in [`super::tsne_optimiser_mlx`], the cubecl version in
//! `training::tsne_spline_gpu`.
//!
//! Points add their weights to the mesh as fixed-point integers, so there is
//! no bucketing and the sum does not depend on its order.

use crate::mlx::ffi::*;
use crate::mlx::tsne_optimiser_mlx::{launch_1d, n_groups, spec, TSNE_MLX_THREADGROUP};
use crate::prelude::*;
use crate::training::tsne_optimiser::*;
use crate::utils::spline::*;

////////////////////
// Kernel sources //
////////////////////

/// Cell lookup, cubic B-spline weights and their derivatives. A point past the
/// mesh edge between extent checks snaps to the outermost cell.
const SPLINE_HEADER: &str = r#"
inline float spline_cell(float s, uint m, thread float& u) {
    float c = clamp(floor(s), 0.0f, (float)(m - 4));
    u = clamp(s - c, 0.0f, 1.0f);
    return c;
}

inline float4 spline_weights(float u) {
    float v = 1.0f - u;
    return float4(v * v * v / 6.0f,
                  2.0f / 3.0f - u * u + 0.5f * u * u * u,
                  2.0f / 3.0f - v * v + 0.5f * v * v * v,
                  u * u * u / 6.0f);
}

inline float4 spline_derivatives(float u) {
    float v = 1.0f - u;
    return float4(-0.5f * v * v, u * (1.5f * u - 2.0f), v * (2.0f - 1.5f * v), 0.5f * u * u);
}
"#;

/// Spread a unit charge per point onto the `m x m` mesh, in fixed point.
/// Atomic kernel, output zero-filled.
///
/// `gu = [n, m, nf, n_groups, n_zp]`, `gp = [half, inv_h, scale]`.
const SPREAD_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    if (i >= gu[0]) return;
    uint m = gu[1];
    float ux, uy;
    uint cx = (uint)spline_cell((pos[2 * i] + gp[0]) * gp[1], m, ux);
    uint cy = (uint)spline_cell((pos[2 * i + 1] + gp[0]) * gp[1], m, uy);
    float4 wx = spline_weights(ux);
    float4 wy = spline_weights(uy) * gp[2];
    for (uint a = 0; a < 4; a++) {
        for (uint b = 0; b < 4; b++) {
            uint q = (uint)(wy[a] * wx[b] + 0.5f);
            atomic_fetch_add_explicit(&mesh[(cy + a) * m + cx + b], q, memory_order_relaxed);
        }
    }
"#;

/// Copy the charges to the zero-padded FFT grid.
///
/// `gu = [n, m, nf, n_groups, n_zp]`, `gp = [half, inv_h, scale]`.
const LOAD_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint m = gu[1];
    uint nf = gu[2];
    uint r = i / nf;
    uint c = i % nf;
    grid[i] = r < m && c < m ? (float)mesh[r * m + c] / gp[2] : 0.0f;
"#;

/// Read the raw repulsion back as `-1/2` times the gradient of the potential.
///
/// `gu = [n, m, nf, n_groups, n_zp]`, `gp = [half, inv_h, scale]`.
const SPLINE_GATHER_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    if (i >= gu[0]) return;
    uint m = gu[1];
    uint nf = gu[2];
    float ux, uy;
    uint cx = (uint)spline_cell((pos[2 * i] + gp[0]) * gp[1], m, ux);
    uint cy = (uint)spline_cell((pos[2 * i + 1] + gp[0]) * gp[1], m, uy);
    float4 wx = spline_weights(ux);
    float4 dx = spline_derivatives(ux);
    float4 wy = spline_weights(uy);
    float4 dy = spline_derivatives(uy);
    float gx = 0.0f;
    float gy = 0.0f;
    for (uint a = 0; a < 4; a++) {
        uint o = (cy + a) * nf + cx;
        float4 row = float4(phi[o], phi[o + 1], phi[o + 2], phi[o + 3]);
        gx += wy[a] * dot(row, dx);
        gy += dy[a] * dot(row, wx);
    }
    rep[2 * i] = -0.5f * gp[1] * gx;
    rep[2 * i + 1] = -0.5f * gp[1] * gy;
"#;

//////////
// Grid //
//////////

/// Geometry scalars and kernel spectrum of the spline mesh.
pub(crate) struct SplineGrid {
    /// Boxes per axis of the shared grid rule
    pub(crate) n_boxes: usize,
    /// Half-width covered, in embedding units
    pub(crate) half: f64,
    /// FFT grid side
    n_fft: usize,
    /// `[n, m, nf, n_groups, n_zp]`
    pub(crate) gu: Array,
    /// `[half, inv_h, scale]`
    gp: Array,
    /// Corrected half spectrum of `q`, complex `[nf, nf / 2 + 1]`
    kspec: Array,
    /// `kspec` scaled by `1 / nf^2`, for `Z`
    qspec: Array,
    /// Threadgroups of the `Z` sum over the half spectrum
    n_zp: usize,
}

impl SplineGrid {
    /// Build the periodic kernel on the host and transform it on the device.
    ///
    /// ### Params
    ///
    /// * `half_span` - Largest absolute coordinate of the embedding
    /// * `n` - Number of points
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The grid state, spectra evaluated.
    pub(crate) fn new(half_span: f64, n: usize, s: &Stream) -> Result<Self, ManifoldsError> {
        let (n_boxes, half) = fft_grid_geometry(half_span);
        let nf = (TSNE_SPLINE_FFT_PER_BOX * n_boxes).next_power_of_two();
        let n_half = nf / 2 + 1;
        let h = spline_spacing(half, nf);
        let offset_sq = |i: usize| (i.min(nf - i) as f64 * h).powi(2);
        let q: Vec<f32> = (0..nf * nf)
            .map(|i| (1.0 / (1.0 + offset_sq(i / nf) + offset_sq(i % nf))) as f32)
            .collect();
        let e = spline_influence(nf);
        let influence = |norm: f64| {
            let v: Vec<f32> = (0..nf * n_half)
                .map(|i| (e[i / n_half] * e[i % n_half] * norm) as f32)
                .collect();
            Array::from_f32(&v, &[nf as i32, n_half as i32])
        };
        let nfi = nf as i32;
        let spectrum = Array::from_f32(&q, &[nfi, nfi]).rfft2([nfi, nfi], s)?;
        let kspec = spectrum.multiply(&influence(1.0), s)?;
        let qspec = spectrum.multiply(&influence(1.0 / (nf * nf) as f64), s)?;
        eval_all(&[&kspec, &qspec], false)?;
        let n_zp = n_groups(nf * n_half);
        Ok(Self {
            n_boxes,
            half,
            n_fft: nf,
            gu: Array::from_u32(
                &[
                    n as u32,
                    (nf / 2) as u32,
                    nf as u32,
                    n_groups(n) as u32,
                    n_zp as u32,
                ],
                &[5],
            ),
            gp: Array::from_f32(
                &[half as f32, (1.0 / h) as f32, spline_charge_scale(n) as f32],
                &[3],
            ),
            kspec,
            qspec,
            n_zp,
        })
    }
}

/////////////
// Kernels //
/////////////

/// The kernels of the spline variant.
pub(crate) struct SplineKernels {
    /// [`SPREAD_SOURCE`], atomic
    spread: MetalKernel,
    /// [`LOAD_SOURCE`]
    load: MetalKernel,
    /// [`SPLINE_GATHER_SOURCE`]
    gather: MetalKernel,
}

impl SplineKernels {
    /// Register every kernel. MLX compiles each on first use.
    ///
    /// ### Returns
    ///
    /// The kernel set
    pub(crate) fn new() -> Self {
        Self {
            spread: MetalKernel::new_atomic(
                "manifolds_tsne_spline_spread",
                &["pos", "gu", "gp"],
                &["mesh"],
                SPLINE_HEADER,
                SPREAD_SOURCE,
            ),
            load: MetalKernel::new(
                "manifolds_tsne_spline_load",
                &["mesh", "gu", "gp"],
                &["grid"],
                "",
                LOAD_SOURCE,
            ),
            gather: MetalKernel::new(
                "manifolds_tsne_spline_gather",
                &["phi", "pos", "gu", "gp"],
                &["rep"],
                SPLINE_HEADER,
                SPLINE_GATHER_SOURCE,
            ),
        }
    }
}

/// Queue the spline repulsion for the current positions.
///
/// ### Params
///
/// * `k` - Kernel set
/// * `energy` - Kernel summing `Z` over the charge spectrum
/// * `grid` - Grid state
/// * `pos` - Positions `[n, 2]`
/// * `n` - Number of points
/// * `s` - Stream to run on
///
/// ### Returns
///
/// The (lazy) raw repulsion `sum_j q^2 (y_i - y_j)` `[n, 2]` and the
/// partials of `Z = sum_ij q_ij`, self terms included, `[n_zp]`.
pub(crate) fn spline_repulsion(
    k: &SplineKernels,
    energy: &MetalKernel,
    grid: &SplineGrid,
    pos: &Array,
    n: usize,
    s: &Stream,
) -> Result<(Array, Array), ManifoldsError> {
    let nfi = grid.n_fft as i32;
    let mi = nfi / 2;
    let (g, tg) = launch_1d(n);
    let mesh = k
        .spread
        .apply_zeroed(
            &[pos, &grid.gu, &grid.gp],
            &[spec(&[mi, mi], MLX_UINT32)],
            g,
            tg,
            &[],
            s,
        )?
        .pop()
        .expect("spread has one output");
    let (lg, ltg) = launch_1d(grid.n_fft * grid.n_fft);
    let charge_spec = k
        .load
        .apply(
            &[&mesh, &grid.gu, &grid.gp],
            &[spec(&[nfi, nfi], MLX_FLOAT32)],
            lg,
            ltg,
            &[],
            s,
        )?
        .pop()
        .expect("load has one output")
        .rfft2([nfi, nfi], s)?;
    // Submit everything so far as its own command buffer. Batched with the
    // gather and update, the atomic spread slows an epoch down at large n.
    eval_all(&[&charge_spec], true)?;
    let (zg, ztg) = launch_1d(grid.n_zp * TSNE_MLX_THREADGROUP);
    let zp = energy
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
    let phi = charge_spec
        .multiply(&grid.kspec, s)?
        .irfft2([nfi, nfi], s)?;
    let rep = k
        .gather
        .apply(
            &[&phi, pos, &grid.gu, &grid.gp],
            &[spec(&[n as i32, 2], MLX_FLOAT32)],
            g,
            tg,
            &[],
            s,
        )?
        .pop()
        .expect("gather has one output");
    Ok((rep, zp))
}
