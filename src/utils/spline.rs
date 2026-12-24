//! Cubic B-spline mesh shared by the CPU, wgpu and MLX spline FFT t-SNE.
//!
//! Smooth particle mesh Ewald (Essmann et al., 1995) for the Student-t kernel:
//! spread unit charges with B-splines, convolve with `q = 1 / (1 + r^2)`, and
//! read the potential back with the same splines. The repulsive force is
//! `-1/2` times the gradient of that potential, taken from the derivative of
//! the splines, so one convolution gives both force components.

/// Mesh nodes per axis a point spreads to: the cubic B-spline.
pub(crate) const SPLINE_NODES: usize = 4;

/// Aliases summed on either side in [`spline_influence`]. The spline spectrum
/// falls with the fourth power of the frequency, so few are needed.
const SPLINE_ALIASES: i32 = 4;

/// Node spacing of the mesh that covers `[-half, half]`.
///
/// The mesh fills half the transform, the other half is zero padding. A point
/// at either edge must still have all its nodes on the mesh.
///
/// ### Params
///
/// * `half` - Half-width to cover, in embedding units
/// * `n_fft` - Transform length per axis, even
///
/// ### Returns
///
/// The spacing.
pub(crate) fn spline_spacing(half: f64, n_fft: usize) -> f64 {
    2.0 * half / (n_fft / 2 - SPLINE_NODES - 1) as f64
}

/// Correction for the spline smoothing, one axis.
///
/// Spreading and reading back each multiply the spectrum by that of the
/// spline. The factor undoing both is chosen to minimise the squared error of
/// the interpolated potential over all positions within a cell (Hockney and
/// Eastwood), not to be exact at the nodes. The 2D correction is the product
/// of the two axes.
///
/// ### Params
///
/// * `n_fft` - Transform length per axis, even
///
/// ### Returns
///
/// The factor per frequency, length `n_fft`.
pub(crate) fn spline_influence(n_fft: usize) -> Vec<f64> {
    let spectrum = |t: f64| {
        if t.abs() < 1e-12 {
            1.0
        } else {
            ((0.5 * t).sin() / (0.5 * t)).powi(SPLINE_NODES as i32)
        }
    };
    (0..n_fft)
        .map(|k| {
            let k = if k > n_fft / 2 {
                k as f64 - n_fft as f64
            } else {
                k as f64
            };
            let t = std::f64::consts::TAU * k / n_fft as f64;
            let aliased: f64 = (-SPLINE_ALIASES..=SPLINE_ALIASES)
                .map(|j| spectrum(t + std::f64::consts::TAU * j as f64).powi(2))
                .sum();
            (spectrum(t) / aliased).powi(2)
        })
        .collect()
}

/// Fixed-point scale of the charges spread on a device.
///
/// Devices add the weights as integers, which atomics support everywhere and
/// which makes the sum independent of its order. The largest power of two for
/// which all points in one cell still fit a `u32`, capped where `f32` stops
/// resolving the scaled weight.
///
/// ### Params
///
/// * `n` - Number of points
///
/// ### Returns
///
/// The scale, a power of two.
#[cfg(any(feature = "gpu", mlx_available))]
pub(crate) fn spline_charge_scale(n: usize) -> f64 {
    // a node takes at most (2 / 3)^2 of a point, below 1 / 2 with rounding
    let fits = f64::from(u32::MAX) * 2.0 / n as f64;
    fits.log2().floor().min(23.0).exp2()
}

///////////
// Tests //
///////////

#[cfg(all(test, any(feature = "gpu", mlx_available)))]
mod tests {
    use super::*;

    #[test]
    fn test_charge_scale_cannot_overflow() {
        for n in [1usize, 1000, 60_000, 1_000_000, 50_000_000] {
            let scale = spline_charge_scale(n);
            let per_point = (scale * 4.0 / 9.0).round();
            assert!(per_point >= 1.0);
            assert!(per_point * n as f64 <= f64::from(u32::MAX), "{n}");
        }
    }
}
