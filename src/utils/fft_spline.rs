//! Spline FFT repulsion for t-SNE on the CPU, see [`crate::utils::spline`].

use rayon::prelude::*;
use rustfft::num_complex::Complex;

use crate::utils::fft::{r2c_2d_transposed, FftFloat, FftPlans};
use crate::utils::spline::{spline_influence, spline_spacing, SPLINE_NODES};

////////////
// Consts //
////////////

/// Mesh rows per spreading task. At least `SPLINE_NODES - 1`, so a slab only
/// spills into the next one; larger means fewer tasks on a narrow embedding.
const SLAB_ROWS: usize = 8;

/// Rows or columns transformed together, so that the strided reads of a
/// transpose consume whole cache lines.
const FFT_BATCH: usize = 8;

/// Points per task of the read-back. Fixed, so the summation order of `Z` does
/// not depend on the thread count.
const GATHER_CHUNK: usize = 2048;

/////////////
// Helpers //
/////////////

/// Cubic B-spline weights of the four nodes around a point.
///
/// ### Params
///
/// * `u` - Position past the cell's lower node, in cells
///
/// ### Returns
///
/// Weights of consecutive nodes.
#[inline(always)]
fn spline_weights<T: FftFloat>(u: T) -> [T; SPLINE_NODES] {
    let c = |v: f64| T::from_f64(v).unwrap();
    let v = T::one() - u;
    let (u2, v2) = (u * u, v * v);
    let sixth = c(1.0 / 6.0);
    [
        sixth * v2 * v,
        c(2.0 / 3.0) - u2 + c(0.5) * u2 * u,
        c(2.0 / 3.0) - v2 + c(0.5) * v2 * v,
        sixth * u2 * u,
    ]
}

/// Derivatives of [`spline_weights`] with respect to `u`.
///
/// ### Params
///
/// * `u` - Position past the cell's lower node, in cells
///
/// ### Returns
///
/// Derivatives of consecutive nodes.
#[inline(always)]
fn spline_derivatives<T: FftFloat>(u: T) -> [T; SPLINE_NODES] {
    let c = |v: f64| T::from_f64(v).unwrap();
    let v = T::one() - u;
    let half = c(0.5);
    [
        -half * v * v,
        u * (c(1.5) * u - c(2.0)),
        v * (c(2.0) - c(1.5) * v),
        half * u * u,
    ]
}

//////////
// Mesh //
//////////

/// Mesh, kernel spectrum and buffers for one grid geometry.
pub struct SplineMesh<T: FftFloat> {
    /// Transform length per axis
    n_fft: usize,
    /// Mesh nodes per axis, `n_fft / 2`
    m: usize,
    /// Half-width covered, in embedding units
    half: T,
    /// Cells per embedding unit
    inv_h: T,
    /// Spectrum of `q` with the spline correction, scaled by `1 / n_fft^2`,
    /// column-major `[k][u]`
    kernel: Vec<T>,
    /// 1D plans for `n_fft`
    plans: FftPlans<T>,
    /// Charges, then the potential, `[row][col]`, `m^2`
    mesh: Vec<T>,
    /// Row spectra of the charges, `[row][k]`
    spec_rows: Vec<Complex<T>>,
    /// Column spectra of the potential, `[k][row]`
    spec_cols: Vec<Complex<T>>,
    /// Point indices grouped by slab within each chunk of points
    order: Vec<u32>,
}

impl<T: FftFloat> SplineMesh<T> {
    /// Build the mesh and its kernel spectrum.
    ///
    /// ### Params
    ///
    /// * `half` - Half-width to cover, in embedding units
    /// * `n_fft` - Transform length per axis, a multiple of `2 * SLAB_ROWS`
    ///
    /// ### Returns
    ///
    /// The mesh, ready for [`SplineMesh::repulsion`].
    pub fn new(half: f64, n_fft: usize) -> Self {
        let m = n_fft / 2;
        let n_half = n_fft / 2 + 1;
        let h = spline_spacing(half, n_fft);

        // in f64: rounding noise in the smallest frequencies would be amplified
        // by the spline correction
        let offset_sq = |i: usize| (i.min(n_fft - i) as f64 * h).powi(2);
        let q: Vec<f64> = (0..n_fft * n_fft)
            .into_par_iter()
            .map(|i| 1.0 / (1.0 + offset_sq(i / n_fft) + offset_sq(i % n_fft)))
            .collect();
        let norm = 1.0 / (n_fft * n_fft) as f64;
        let spectrum = r2c_2d_transposed(&q, n_fft, &FftPlans::<f64>::new(n_fft), norm);
        let influence = spline_influence(n_fft);
        let kernel = spectrum
            .par_iter()
            .enumerate()
            .map(|(i, v)| T::from_f64(v.re * influence[i / n_fft] * influence[i % n_fft]).unwrap())
            .collect();

        let zero = Complex::new(T::zero(), T::zero());
        Self {
            n_fft,
            m,
            half: T::from_f64(half).unwrap(),
            inv_h: T::from_f64(1.0 / h).unwrap(),
            kernel,
            plans: FftPlans::new(n_fft),
            mesh: vec![T::zero(); m * m],
            spec_rows: vec![zero; m * n_half],
            spec_cols: vec![zero; n_half * m],
            order: Vec::new(),
        }
    }

    /// Lower node and offset of a coordinate.
    ///
    /// ### Params
    ///
    /// * `v` - Coordinate; past the edge it snaps to the outermost cell
    ///
    /// ### Returns
    ///
    /// The first of the four nodes and the position past it, in cells.
    #[inline(always)]
    fn cell(&self, v: T) -> (usize, T) {
        let s = (v + self.half) * self.inv_h;
        let c = s.to_usize().unwrap_or(0).min(self.m - SPLINE_NODES);
        (c, s - T::from_usize(c).unwrap())
    }

    /// Repulsion of all points on each other.
    ///
    /// Writes, per point, `sum_j q_ij^2 (x_i - x_j)` and `sum_j q_ij^2 (y_i - y_j)`.
    ///
    /// ### Params
    ///
    /// * `xs` - X coordinates, within the covered half-width
    /// * `ys` - Y coordinates, same length
    /// * `out` - Output, length `2 n_points`, `[fx, fy]` per point
    ///
    /// ### Returns
    ///
    /// `Z = sum_ij q_ij`, self terms included.
    pub fn repulsion(&mut self, xs: &[T], ys: &[T], out: &mut [T]) -> f64 {
        assert_eq!(xs.len(), ys.len(), "Coordinate lengths differ");
        assert_eq!(out.len(), 2 * xs.len(), "Output buffer size mismatch");
        self.spread(xs, ys);
        self.convolve();
        self.gather(xs, ys, out)
    }

    /// Spread a unit charge per point onto the mesh.
    ///
    /// ### Params
    ///
    /// * `xs` - X coordinates
    /// * `ys` - Y coordinates
    fn spread(&mut self, xs: &[T], ys: &[T]) {
        let m = self.m;
        let n_slabs = m / SLAB_ROWS;
        let chunk = xs.len().div_ceil(rayon::current_num_threads()).max(1);

        // each chunk of points sorts itself by slab; reading the chunks in turn
        // gives index order whatever their number
        let mut order = std::mem::take(&mut self.order);
        order.resize(xs.len(), 0);
        let starts: Vec<Vec<usize>> = order
            .par_chunks_mut(chunk)
            .enumerate()
            .map(|(c, order)| {
                let first = c * chunk;
                let slab = |i: usize| self.cell(ys[first + i]).0 / SLAB_ROWS;
                let mut starts = vec![0usize; n_slabs + 1];
                for i in 0..order.len() {
                    starts[slab(i) + 1] += 1;
                }
                for s in 0..n_slabs {
                    starts[s + 1] += starts[s];
                }
                let mut next = starts.clone();
                for i in 0..order.len() {
                    let s = slab(i);
                    order[next[s]] = (first + i) as u32;
                    next[s] += 1;
                }
                starts
            })
            .collect();

        let mut mesh = std::mem::take(&mut self.mesh);
        mesh.par_chunks_mut(FFT_BATCH * m)
            .for_each(|rows| rows.fill(T::zero()));
        // a slab spills into the next one, so pairs of slabs are disjoint
        for parity in 0..2 {
            mesh[parity * SLAB_ROWS * m..]
                .par_chunks_mut(2 * SLAB_ROWS * m)
                .enumerate()
                .for_each(|(p, rows)| {
                    let s = 2 * p + parity;
                    for (order, starts) in order.chunks(chunk).zip(&starts) {
                        for &i in &order[starts[s]..starts[s + 1]] {
                            let (cx, ux) = self.cell(xs[i as usize]);
                            let (cy, uy) = self.cell(ys[i as usize]);
                            let (wx, wy) = (spline_weights(ux), spline_weights(uy));
                            for (a, &wy) in wy.iter().enumerate() {
                                let at = (cy - s * SLAB_ROWS + a) * m + cx;
                                for (v, &wx) in rows[at..at + SPLINE_NODES].iter_mut().zip(&wx) {
                                    *v = *v + wy * wx;
                                }
                            }
                        }
                    }
                });
        }
        self.mesh = mesh;
        self.order = order;
    }

    /// Convolve the charges with the kernel, leaving the potential in `mesh`.
    fn convolve(&mut self) {
        let (m, n_fft) = (self.m, self.n_fft);
        let n_half = n_fft / 2 + 1;
        let zero = Complex::new(T::zero(), T::zero());
        let plans = &self.plans;
        let scratch_len = plans.scratch_len();

        let mesh = &self.mesh;
        self.spec_rows
            .par_chunks_mut(n_half)
            .enumerate()
            .for_each_init(
                || (vec![T::zero(); n_fft], vec![zero; scratch_len]),
                |(row, scratch), (r, out)| {
                    row[..m].copy_from_slice(&mesh[r * m..(r + 1) * m]);
                    row[m..].fill(T::zero());
                    plans.r2c(row, out, scratch);
                },
            );

        let (spec_rows, kernel) = (&self.spec_rows, &self.kernel);
        self.spec_cols
            .par_chunks_mut(FFT_BATCH * m)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![zero; FFT_BATCH * n_fft],
                        vec![zero; n_fft],
                        vec![zero; scratch_len],
                    )
                },
                |(cols, spec, scratch), (b, out)| {
                    let k0 = b * FFT_BATCH;
                    let n_cols = out.len() / m;
                    for r in 0..m {
                        let row = &spec_rows[r * n_half + k0..][..n_cols];
                        for (k, &v) in row.iter().enumerate() {
                            cols[k * n_fft + r] = v;
                        }
                    }
                    for (k, out) in out.chunks_mut(m).enumerate() {
                        let col = &mut cols[k * n_fft..(k + 1) * n_fft];
                        col[m..].fill(zero);
                        plans
                            .fwd
                            .process_outofplace_with_scratch(col, spec, scratch);
                        for (v, &g) in spec.iter_mut().zip(&kernel[(k0 + k) * n_fft..]) {
                            *v = *v * g;
                        }
                        plans
                            .bwd
                            .process_outofplace_with_scratch(spec, col, scratch);
                        out.copy_from_slice(&col[..m]);
                    }
                },
            );

        let spec_cols = &self.spec_cols;
        self.mesh
            .par_chunks_mut(FFT_BATCH * m)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![zero; FFT_BATCH * n_half],
                        vec![T::zero(); n_fft],
                        vec![zero; scratch_len],
                    )
                },
                |(rows, real, scratch), (b, out)| {
                    let r0 = b * FFT_BATCH;
                    let n_rows = out.len() / m;
                    for k in 0..n_half {
                        let col = &spec_cols[k * m + r0..][..n_rows];
                        for (r, &v) in col.iter().enumerate() {
                            rows[r * n_half + k] = v;
                        }
                    }
                    for (row, out) in rows.chunks_mut(n_half).zip(out.chunks_mut(m)) {
                        plans.c2r(row, real, scratch);
                        out.copy_from_slice(&real[..m]);
                    }
                },
            );
    }

    /// Read the potential and its gradient back at the points.
    ///
    /// ### Params
    ///
    /// * `xs` - X coordinates
    /// * `ys` - Y coordinates
    /// * `out` - Output, `[fx, fy]` per point
    ///
    /// ### Returns
    ///
    /// The potential summed over the points.
    fn gather(&self, xs: &[T], ys: &[T], out: &mut [T]) -> f64 {
        let m = self.m;
        // the gradient is per cell; q^2 d is -1/2 of the gradient of q
        let scale = T::from_f64(-0.5).unwrap() * self.inv_h;
        let partial: Vec<f64> = out
            .par_chunks_mut(2 * GATHER_CHUNK)
            .zip(xs.par_chunks(GATHER_CHUNK))
            .zip(ys.par_chunks(GATHER_CHUNK))
            .map(|((out, xs), ys)| {
                let mut z = 0.0f64;
                for ((o, &x), &y) in out.chunks_exact_mut(2).zip(xs).zip(ys) {
                    let ((cx, ux), (cy, uy)) = (self.cell(x), self.cell(y));
                    let (wx, dx) = (spline_weights(ux), spline_derivatives(ux));
                    let (wy, dy) = (spline_weights(uy), spline_derivatives(uy));
                    let (mut phi, mut gx, mut gy) = (T::zero(), T::zero(), T::zero());
                    for a in 0..SPLINE_NODES {
                        let row = &self.mesh[(cy + a) * m + cx..][..SPLINE_NODES];
                        let (mut s, mut d) = (T::zero(), T::zero());
                        for k in 0..SPLINE_NODES {
                            s = s + row[k] * wx[k];
                            d = d + row[k] * dx[k];
                        }
                        phi = phi + wy[a] * s;
                        gx = gx + wy[a] * d;
                        gy = gy + dy[a] * s;
                    }
                    z += phi.to_f64().expect("floats convert to f64");
                    o[0] = scale * gx;
                    o[1] = scale * gy;
                }
                z
            })
            .collect();
        partial.iter().sum()
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spline_weights_and_derivatives() {
        for u in [0.0f64, 0.3, 0.9] {
            let (w, d) = (spline_weights(u), spline_derivatives(u));
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let (lo, hi) = (spline_weights(u - 1e-6), spline_weights(u + 1e-6));
            for k in 0..SPLINE_NODES {
                assert!(((hi[k] - lo[k]) / 2e-6 - d[k]).abs() < 1e-8, "{k} at {u}");
            }
        }
    }

    #[test]
    fn test_spline_repulsion_matches_direct() {
        let n = 1000;
        // halving the spacing must pay off as a cubic spline should; the last
        // layout is much smaller than a cell
        for (radius, n_fft, tol) in [(30.0, 512, 1e-2), (30.0, 1024, 1e-3), (1e-4, 512, 1e-2)] {
            let xs: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() * radius).collect();
            let ys: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).cos() * radius).collect();
            let mut mesh = SplineMesh::new(f64::max(radius * 1.1, 8.0), n_fft);
            let mut out = vec![0.0; 2 * n];
            let z = mesh.repulsion(&xs, &ys, &mut out);

            let (mut z_ex, mut num, mut den) = (0.0, 0.0, 0.0);
            for i in 0..n {
                let (mut fx, mut fy) = (0.0, 0.0);
                for j in 0..n {
                    let (dx, dy) = (xs[i] - xs[j], ys[i] - ys[j]);
                    let q = 1.0 / (1.0 + dx * dx + dy * dy);
                    z_ex += q;
                    fx += q * q * dx;
                    fy += q * q * dy;
                }
                num += (out[2 * i] - fx).powi(2) + (out[2 * i + 1] - fy).powi(2);
                den += fx * fx + fy * fy;
            }
            assert!((z / z_ex - 1.0).abs() < 1e-3, "Z {z} vs {z_ex}");
            let err = (num / den).sqrt();
            assert!(
                err < tol,
                "force error {err:.2e} at radius {radius}, n_fft {n_fft}"
            );
        }
    }

    #[test]
    fn test_spline_repulsion_independent_of_threads() {
        let xs: Vec<f32> = (0..5000).map(|i| (i as f32 * 0.7).sin() * 20.0).collect();
        let ys: Vec<f32> = (0..5000).map(|i| (i as f32 * 1.3).cos() * 20.0).collect();
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut out = vec![0.0; 10_000];
                let z = SplineMesh::new(22.0, 384).repulsion(&xs, &ys, &mut out);
                (z, out)
            })
        };
        assert_eq!(run(1), run(3));
    }
}
