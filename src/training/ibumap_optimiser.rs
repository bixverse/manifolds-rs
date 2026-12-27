//! ibUMAP: UMAP with negative sampling replaced by a dense, degree-weighted
//! repulsive field evaluated on an FFT grid (Chen et al. 2026).
//!
//! Every epoch each point gets its UMAP attraction from the edges the sampling
//! schedule fires, damped at hubs, plus the repulsion of every other point,
//! convolved on a grid with one node per box. All points move at once (plain
//! SGD, no momentum), so the optimiser is deterministic: there is no RNG.
//!
//! Two forms of the field:
//!
//! - [`IbumapField::Moments`], ibUMAP's own: the grid convolves the charges
//!   `(1, x, y)` with one kernel and the field is `S0 y_i - (S_x, S_y)`. Kept
//!   as the reference against the Python implementation.
//! - [`IbumapField::Displacement`]: one unit charge grid convolved with
//!   `K dx` and `K dy`, the layout of the three-kernel t-SNE path. Fewer
//!   transforms, nothing reconstructed from absolute coordinates, and a closer
//!   match to the exact field at the same grid size.

use rayon::prelude::*;

use crate::prelude::*;
#[cfg(feature = "fft_tsne")]
use crate::training::umap_csr::{GRAD_CLIP_VAL, GRAD_REP_EPS};
#[cfg(feature = "fft_tsne")]
use crate::training::umap_optimisers::UmapOptimParams;
#[cfg(feature = "fft_tsne")]
use crate::utils::fft::*;

///////////////
// Constants //
///////////////

/// Box counts per side the grid may take, ibUMAP's list of `2^a 3^b` sizes.
/// The smallest entry above the heuristic in [`ibfft_grid_size`] is used.
pub(crate) const IBFFT_BOX_SIZES: [usize; 37] = [
    50, 54, 64, 72, 81, 96, 108, 128, 144, 162, 192, 216, 243, 256, 288, 324, 384, 432, 576, 648,
    768, 864, 972, 1152, 1296, 1536, 1728, 1944, 2304, 2592, 3072, 3456, 3888, 4608, 5184, 6144,
    6912,
];

/// Largest box count per side on the CPU, ibUMAP's cap.
#[cfg(feature = "fft_tsne")]
pub const IBFFT_MAX_BOXES_CPU: usize = 6912;

/// Largest box count per side on the GPU backends: the padded grid of
/// `2 n_boxes` nodes must fit the largest cubecl FFT, `FFT2D_MAX_N`.
pub const IBFFT_MAX_BOXES_GPU: usize = 512;

/// Lower bound on the box count per side, ibUMAP's `min_num_intervals`.
const IBFFT_MIN_BOXES: f64 = 100.0;

/// The box count grows as `sqrt(IBFFT_DENSITY_FACTOR * n / ln n)`, so the
/// mean occupancy of a box shrinks slowly with `n`.
const IBFFT_DENSITY_FACTOR: f64 = 4.0;

/// Upper bound on the box count, `sqrt(IBFFT_UPPER_FACTOR * n)`.
const IBFFT_UPPER_FACTOR: f64 = 16.0;

/// Box widths are rounded up to a multiple of `2^(1 / IBFFT_QUANT_STEPS)`, so
/// consecutive epochs mostly share a width and the kernel spectra can be
/// reused.
const IBFFT_QUANT_STEPS: f64 = 64.0;

/// Cap on the repulsion kernel. Its `1 / d^2` singularity would otherwise
/// dominate the box holding the point itself. ibUMAP's `kernel_clip`.
pub(crate) const IBFFT_KERNEL_CLIP: f64 = 4.0;

/// Cap on the norm of a point's repulsive step, in units of the learning
/// rate. Without it points in sparse regions get ejected early on.
pub(crate) const IBFFT_REPULSION_CLIP: f64 = 4.0;

/// Quantile of the weighted degree above which attraction is damped.
pub(crate) const IBFFT_DAMPING_QUANTILE: f64 = 0.99;

/// Exponent of the hub damping, `min(1, (d_ref / d_i)^p)`.
pub(crate) const IBFFT_DAMPING_POWER: f64 = 0.5;

/// Guard on the norm in the repulsion clip.
pub(crate) const IBFFT_NORM_EPS: f64 = 1e-12;

/// Epochs between progress lines at normal verbosity.
#[cfg(feature = "fft_tsne")]
const PRINT_EVERY: usize = 50;

///////////
// Types //
///////////

/// How the repulsive field is put on the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IbumapField {
    /// ibUMAP's three charges `(1, x, y)` against one kernel
    Moments,
    /// One unit charge against the kernels `K dx` and `K dy`
    Displacement,
}

/// Grid geometry and the spectra built for it, reused while the box count
/// and the quantised width stay the same.
#[cfg(feature = "fft_tsne")]
struct IbfftGrid<T: FftFloat> {
    /// Box count per side
    n_boxes: usize,
    /// Quantisation level of the box width, `log2(width) * IBFFT_QUANT_STEPS`
    level: i64,
    /// Grid at one node per box; `coord_min` is moved every epoch
    grid: FftGrid<T>,
    /// Kernel spectra for [`IbumapField::Displacement`], `[K dx, K dy]`
    kernels: Option<FftKernels3k<T>>,
    /// Workspace of the moments path
    ws: Option<FftWorkspace<T>>,
    /// Workspace of the displacement path
    ws3k: Option<FftWorkspace3k<T>>,
}

/////////////
// Helpers //
/////////////

/// ibUMAP's grid size and quantised box width for an embedding.
///
/// The box count is the smallest entry of [`IBFFT_BOX_SIZES`] above
/// `min(sqrt(16 n), max(sqrt(4 n / ln n), 100, span))` that does not exceed
/// `max_boxes`, or the largest one that does. The width is `span / n_boxes`
/// rounded up to the quantisation step.
///
/// ### Params
///
/// * `n` - Number of points
/// * `span` - Extent of the embedding, the larger of the two axes
/// * `max_boxes` - Upper bound on the box count per side
///
/// ### Returns
///
/// `(n_boxes, width, level)` with `width = 2^(level / IBFFT_QUANT_STEPS)`.
pub(crate) fn ibfft_grid_size(n: usize, span: f64, max_boxes: usize) -> (usize, f64, i64) {
    let nf = (n.max(2)) as f64;
    let target = (IBFFT_UPPER_FACTOR * nf).sqrt().min(
        (IBFFT_DENSITY_FACTOR * nf / nf.ln())
            .sqrt()
            .max(IBFFT_MIN_BOXES.max(span)),
    );
    let target = target as usize;
    let allowed = IBFFT_BOX_SIZES.iter().copied().filter(|&b| b <= max_boxes);
    let n_boxes = allowed
        .clone()
        .find(|&b| b > target)
        .or_else(|| allowed.clone().next_back())
        .unwrap_or(IBFFT_BOX_SIZES[0]);
    let raw = span.max(f64::MIN_POSITIVE) / n_boxes as f64;
    let level = (raw.log2() * IBFFT_QUANT_STEPS).ceil() as i64;
    (n_boxes, (level as f64 / IBFFT_QUANT_STEPS).exp2(), level)
}

/// ibUMAP's repulsion kernel, `2 gamma b / ((eps + d2) (1 + a d2^b))`,
/// capped at [`IBFFT_KERNEL_CLIP`].
///
/// ### Params
///
/// * `d2` - Squared distance
/// * `a`, `b` - UMAP curve parameters
/// * `gamma` - Repulsion strength
///
/// ### Returns
///
/// Kernel value.
#[inline]
#[cfg(feature = "fft_tsne")]
pub(crate) fn ibfft_kernel<T: ManifoldsFloat>(d2: T, a: T, b: T, gamma: T) -> T {
    let two = T::from_f64(2.0).unwrap();
    let eps = T::from_f64(GRAD_REP_EPS).unwrap();
    let k = two * gamma * b / ((eps + d2) * (a * d2.powf(b) + T::one()));
    k.min(T::from_f64(IBFFT_KERNEL_CLIP).unwrap())
}

/// Linear-interpolated quantile, as `numpy.percentile` computes it.
///
/// ### Params
///
/// * `values` - Values, any order
/// * `q` - Quantile in `[0, 1]`
///
/// ### Returns
///
/// The quantile, or zero for an empty slice.
fn quantile<T: ManifoldsFloat>(values: &[T], q: f64) -> T {
    if values.is_empty() {
        return T::zero();
    }
    let mut sorted = values.to_vec();
    sorted.par_sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = T::from_f64(pos - lo as f64).unwrap();
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Per-point repulsion weight and attraction damping from the weighted
/// degrees.
///
/// ### Params
///
/// * `degrees` - Weighted degree (row sum) per point
/// * `neg_sample_rate` - UMAP's negative sample rate `m`
///
/// ### Returns
///
/// `(e, damp)`: the repulsion weight `m d_i / (2 n)` and the attraction
/// factor `min(1, (d_ref / d_i)^0.5)` with `d_ref` the 99th percentile degree,
/// both per point.
pub(crate) fn ibfft_point_weights<T: ManifoldsFloat>(
    degrees: &[T],
    neg_sample_rate: usize,
) -> (Vec<T>, Vec<T>) {
    let n = degrees.len();
    let unit = T::from_f64(0.5 * neg_sample_rate as f64 / n as f64).unwrap();
    let d_ref = quantile(degrees, IBFFT_DAMPING_QUANTILE);
    let power = T::from_f64(IBFFT_DAMPING_POWER).unwrap();
    let e = degrees.iter().map(|&d| d * unit).collect();
    let damp = degrees
        .iter()
        .map(|&d| {
            if d > T::zero() {
                (d_ref / d).powf(power).min(T::one())
            } else {
                T::one()
            }
        })
        .collect();
    (e, damp)
}

/// Bring the grid in line with the current embedding extent.
///
/// Rebuilds the geometry, spectra and workspace only when the box count or
/// the quantised width changed; otherwise only the origin moves.
///
/// ### Params
///
/// * `cache` - Grid from the previous epoch, if any
/// * `xs`, `ys` - Coordinates
/// * `field` - Field form, picks which spectra are built
/// * `max_boxes` - Upper bound on the box count per side
/// * `kernel` - The repulsion kernel as a function of the squared distance
#[cfg(feature = "fft_tsne")]
fn update_grid<T, F>(
    cache: &mut Option<IbfftGrid<T>>,
    xs: &[T],
    ys: &[T],
    field: IbumapField,
    max_boxes: usize,
    kernel: F,
) where
    T: ManifoldsFloat + FftFloat,
    F: Fn(T) -> T + Sync,
{
    let (lo, hi) = xs
        .par_iter()
        .chain(ys.par_iter())
        .fold(
            || (T::infinity(), T::neg_infinity()),
            |(lo, hi), &v| (lo.min(v), hi.max(v)),
        )
        .reduce(
            || (T::infinity(), T::neg_infinity()),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    let span = (hi - lo).to_f64().unwrap();
    let (n_boxes, width, level) = ibfft_grid_size(xs.len(), span, max_boxes);

    let stale = cache
        .as_ref()
        .is_none_or(|c| c.n_boxes != n_boxes || c.level != level);
    if stale {
        let width_t = T::from_f64(width).unwrap();
        let grid = FftGrid::new_geometry(
            T::zero(),
            width_t * T::from_usize(n_boxes).unwrap(),
            n_boxes,
            1,
        );
        let mut built = IbfftGrid {
            n_boxes,
            level,
            kernels: None,
            ws: None,
            ws3k: None,
            grid,
        };
        match field {
            IbumapField::Moments => {
                let [spec] = kernel_spectra(&built.grid, |dx, dy| [kernel(dx * dx + dy * dy)]);
                built.grid.fft_kernel = spec;
                built.ws = Some(FftWorkspace::new(built.grid.n_fft));
            }
            IbumapField::Displacement => {
                built.kernels = Some(FftKernels3k {
                    z_spectrum: Vec::new(),
                    spectra: kernel_spectra(&built.grid, |dx, dy| {
                        let k = kernel(dx * dx + dy * dy);
                        [k * dx, k * dy]
                    }),
                });
                built.ws3k = Some(FftWorkspace3k::new(built.grid.n_fft));
            }
        }
        *cache = Some(built);
    }
    let c = cache.as_mut().expect("grid built above");
    c.grid.coord_min = lo;
}

/// Raw repulsive field `sum_j K(d_ij) (y_i - y_j)` per point, on the grid.
///
/// ### Params
///
/// * `xs`, `ys` - Coordinates
/// * `field` - Field form
/// * `a`, `b`, `gamma` - Kernel parameters
/// * `max_boxes` - Upper bound on the box count per side
/// * `cache` - Grid reused across calls
/// * `scratch` - Grid output of the moments path, resized to `3 n`
/// * `out` - Field, `[fx, fy]` per point, length `2 n`
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "fft_tsne")]
fn repulsive_field<T>(
    xs: &[T],
    ys: &[T],
    field: IbumapField,
    a: T,
    b: T,
    gamma: T,
    max_boxes: usize,
    cache: &mut Option<IbfftGrid<T>>,
    scratch: &mut Vec<T>,
    out: &mut [T],
) where
    T: ManifoldsFloat + FftFloat,
{
    let n = xs.len();
    update_grid(cache, xs, ys, field, max_boxes, |d2| {
        ibfft_kernel(d2, a, b, gamma)
    });
    let c = cache.as_mut().expect("grid built by update_grid");

    match field {
        IbumapField::Moments => {
            scratch.resize(3 * n, T::zero());
            let mut charges = vec![T::zero(); 3 * n];
            charges.par_chunks_mut(3).enumerate().for_each(|(i, ch)| {
                ch[0] = T::one();
                ch[1] = xs[i];
                ch[2] = ys[i];
            });
            let ws = c.ws.as_mut().expect("moments workspace");
            n_body_fft_2d(xs, ys, &charges, 3, &c.grid, ws, scratch);
            out.par_chunks_mut(2).enumerate().for_each(|(i, o)| {
                let s = &scratch[3 * i..3 * i + 3];
                o[0] = s[0] * xs[i] - s[1];
                o[1] = s[0] * ys[i] - s[2];
            });
        }
        IbumapField::Displacement => {
            let ws = c.ws3k.as_mut().expect("displacement workspace");
            let kernels = c.kernels.as_ref().expect("displacement spectra");
            n_body_fft_2d_3k(xs, ys, &c.grid, kernels, ws, out);
        }
    }
}

/// The repulsive field of a fixed embedding, for checks against ibUMAP and
/// against an exact sum.
///
/// ### Params
///
/// * `xs`, `ys` - Coordinates
/// * `field` - Field form
/// * `a`, `b`, `gamma` - Kernel parameters
/// * `max_boxes` - Upper bound on the box count per side
///
/// ### Returns
///
/// `[fx, fy]` per point, length `2 n`.
#[cfg(feature = "fft_tsne")]
pub fn ibfft_field<T>(
    xs: &[T],
    ys: &[T],
    field: IbumapField,
    a: T,
    b: T,
    gamma: T,
    max_boxes: usize,
) -> Vec<T>
where
    T: ManifoldsFloat + FftFloat,
{
    let mut out = vec![T::zero(); 2 * xs.len()];
    let mut scratch = Vec::new();
    repulsive_field(
        xs,
        ys,
        field,
        a,
        b,
        gamma,
        max_boxes,
        &mut None,
        &mut scratch,
        &mut out,
    );
    out
}

///////////////
// Optimiser //
///////////////

/// Optimise a 2D UMAP embedding the ibUMAP way.
///
/// Per epoch, with `alpha = lr (1 - t / T)`:
///
/// 1. Attraction: every directed edge `(i, j)` whose sampling schedule fires
///    adds `alpha * clip(g_ij (y_i - y_j))` to point `i`, with UMAP's
///    attractive coefficient `g_ij` and per-component clip at 4. The graph is
///    symmetric, so each undirected edge acts on both ends. The sum is then
///    damped by `min(1, (d_99 / d_i)^0.5)`, with `d` the weighted degree.
/// 2. Repulsion: the grid field `R_i = sum_j K(d_ij) (y_i - y_j)`, scaled by
///    `alpha * m d_i / (2 n)` and clipped to a norm of `4 alpha`.
/// 3. All points move by the sum of both, from the positions at the start of
///    the epoch.
///
/// ### Params
///
/// * `embd` - Initial embedding, `[n][2]`, updated in place
/// * `graph` - Symmetric adjacency list, `graph[i]` holding `(j, weight)`
/// * `params` - `a`, `b`, `lr`, `gamma`, `n_epochs` and `neg_sample_rate`
///   are read; the Adam fields are not
/// * `field` - Form of the repulsive field
/// * `verbose` - `0` silent, `1` progress
///
/// ### Returns
///
/// `Ok(())` with the embedding updated, `NoData` for an empty embedding,
/// `IncorrectDim` unless 2D, `NoGraphEdges` for a graph without edges.
///
/// Runs in `f32` whatever `T` is, like the GPU paths: the FFT code needs a
/// float type rustfft knows, which `ManifoldsFloat` does not promise, and the
/// grid error dwarfs the `f32` rounding of the field.
///
/// ### References
///
/// Chen et al., arXiv:2610.01445, 2026 (ibUMAP); McInnes, Healy & Melville,
/// arXiv, 2018 (UMAP).
#[cfg(feature = "fft_tsne")]
pub fn optimise_embedding_ibumap<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    field: IbumapField,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    ibumap_in_f32(embd, graph, params, field, None, verbose)
}

/// [`optimise_embedding_ibumap`] with the landmark distance-correlation term.
///
/// The term moves the points alongside attraction and repulsion, and follows
/// the same decay of the step size.
///
/// ### Params
///
/// * `embd` - Embedding as `[n_samples][2]`, updated in place
/// * `graph` - Adjacency list of the fuzzy graph
/// * `params` - Optimisation parameters
/// * `field` - Which form of the field to use
/// * `lmc` - Distance-correlation state
/// * `verbose` - `0` silent, `1` progress
///
/// ### Returns
///
/// `Ok(())`, `GraphSizeMismatch` if `lmc` covers a different number of points,
/// otherwise the errors of [`optimise_embedding_ibumap`].
///
/// ### References
///
/// Chen et al., arXiv:2610.01445, 2026 (ibUMAP); Gildenblat & Pahnke,
/// AnchorMap, 2026.
#[cfg(feature = "fft_tsne")]
pub fn optimise_anchor_ibumap<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    field: IbumapField,
    lmc: &mut LmcState<T>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    lmc.check_size(embd.len())?;
    ibumap_in_f32(embd, graph, params, field, Some(lmc), verbose)
}

/// Run [`ibumap_impl`] in `f32` whatever the input type.
///
/// ### Params
///
/// See [`optimise_anchor_ibumap`].
///
/// ### Returns
///
/// See [`optimise_embedding_ibumap`].
#[cfg(feature = "fft_tsne")]
fn ibumap_in_f32<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    field: IbumapField,
    lmc: Option<&mut LmcState<T>>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat,
{
    let c = |v: T| v.to_f32().unwrap();
    let mut embd32: Vec<Vec<f32>> = embd
        .iter()
        .map(|p| p.iter().map(|&v| c(v)).collect())
        .collect();
    let graph32: Vec<Vec<(usize, f32)>> = graph
        .iter()
        .map(|row| row.iter().map(|&(j, w)| (j, c(w))).collect())
        .collect();
    ibumap_impl(
        &mut embd32,
        &graph32,
        &params.cast::<f32>(),
        field,
        lmc,
        verbose,
    )?;
    for (p, q) in embd.iter_mut().zip(&embd32) {
        for (v, &w) in p.iter_mut().zip(q) {
            *v = T::from_f32(w).unwrap();
        }
    }
    Ok(())
}

/// Body of [`optimise_embedding_ibumap`], generic over the FFT float type.
///
/// ### Params
///
/// See [`optimise_anchor_ibumap`].
///
/// ### Returns
///
/// See [`optimise_embedding_ibumap`].
#[cfg(feature = "fft_tsne")]
fn ibumap_impl<T, D>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    field: IbumapField,
    mut lmc: Option<&mut LmcState<D>>,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloat + FftFloat,
    D: ManifoldsFloat,
{
    let n = embd.len();
    let n_epochs = params.epochs(n);
    if n == 0 {
        return Err(ManifoldsError::NoData);
    }
    if embd[0].len() != 2 {
        return Err(ManifoldsError::IncorrectDim {
            n_dim: embd[0].len(),
        });
    }
    let verbosity = parse_verbosity_level(verbose);

    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut targets: Vec<u32> = Vec::new();
    let mut weights: Vec<T> = Vec::new();
    row_ptr.push(0usize);
    for row in graph {
        for &(j, w) in row {
            targets.push(j as u32);
            weights.push(w);
        }
        row_ptr.push(targets.len());
    }
    if targets.is_empty() {
        return Err(ManifoldsError::NoGraphEdges);
    }

    let zero = T::zero();
    let one = T::one();
    let max_w = weights.iter().fold(zero, |m, &w| if w > m { w } else { m });
    let never = T::from_f64(1e8).unwrap();
    let epochs_per_sample: Vec<T> = weights
        .iter()
        .map(|&w| if w > zero { max_w / w } else { never })
        .collect();
    let mut next_sample = epochs_per_sample.clone();

    let degrees: Vec<T> = (0..n)
        .into_par_iter()
        .map(|i| weights[row_ptr[i]..row_ptr[i + 1]].iter().copied().sum())
        .collect();
    let (rep_weight, damp) = ibfft_point_weights(&degrees, params.neg_sample_rate);

    let two_ab = T::from_f64(2.0).unwrap() * params.a * params.b;
    let clip = T::from_f64(GRAD_CLIP_VAL).unwrap();
    let rep_clip = T::from_f64(IBFFT_REPULSION_CLIP).unwrap();
    let norm_eps = T::from_f64(IBFFT_NORM_EPS).unwrap();

    let mut xs: Vec<T> = embd.iter().map(|p| p[0]).collect();
    let mut ys: Vec<T> = embd.iter().map(|p| p[1]).collect();
    let mut xs_new = xs.clone();
    let mut ys_new = ys.clone();
    let mut rep = vec![zero; 2 * n];
    let mut scratch = Vec::new();
    let mut cache = None;
    let n_epochs_t = T::from_usize(n_epochs).unwrap();

    for epoch in 0..n_epochs {
        let alpha = params.lr * (one - T::from_usize(epoch).unwrap() / n_epochs_t);
        let epoch_t = T::from_usize(epoch).unwrap();

        repulsive_field(
            &xs,
            &ys,
            field,
            params.a,
            params.b,
            params.gamma,
            IBFFT_MAX_BOXES_CPU,
            &mut cache,
            &mut scratch,
            &mut rep,
        );

        let lmc_ctx = lmc.as_deref_mut().and_then(|state| {
            let decay = 1.0 - epoch as f64 / n_epochs as f64;
            let ep = state.begin_epoch(|i| [xs[i], ys[i]], epoch, n_epochs, decay)?;
            Some((&*state, ep))
        });

        // one schedule slice per row, so rows advance theirs without locks
        let mut sched_rows: Vec<&mut [T]> = Vec::with_capacity(n);
        let mut rest = next_sample.as_mut_slice();
        for i in 0..n {
            let (head, tail) = rest.split_at_mut(row_ptr[i + 1] - row_ptr[i]);
            sched_rows.push(head);
            rest = tail;
        }

        let (xs_ref, ys_ref) = (&xs, &ys);
        xs_new
            .par_iter_mut()
            .zip(ys_new.par_iter_mut())
            .zip(sched_rows.into_par_iter())
            .enumerate()
            .for_each(|(i, ((x_out, y_out), sched))| {
                let (xi, yi) = (xs_ref[i], ys_ref[i]);
                let (mut ax, mut ay) = (zero, zero);
                let start = row_ptr[i];
                for (e, next) in sched.iter_mut().enumerate() {
                    if *next > epoch_t {
                        continue;
                    }
                    *next += epochs_per_sample[start + e];
                    let j = targets[start + e] as usize;
                    let (dx, dy) = (xi - xs_ref[j], yi - ys_ref[j]);
                    let d2 = dx * dx + dy * dy;
                    if d2 > zero {
                        let pb = d2.powf(params.b);
                        let g = -two_ab * (pb / d2) / (params.a * pb + one);
                        ax += alpha * (g * dx).max(-clip).min(clip);
                        ay += alpha * (g * dy).max(-clip).min(clip);
                    }
                }

                let scale = alpha * rep_weight[i];
                let (mut rx, mut ry) = (rep[2 * i] * scale, rep[2 * i + 1] * scale);
                let norm = (rx * rx + ry * ry).sqrt();
                let lim = rep_clip * alpha;
                if norm > lim {
                    let s = lim / (norm + norm_eps);
                    rx *= s;
                    ry *= s;
                }

                *x_out = xi + ax * damp[i] + rx;
                *y_out = yi + ay * damp[i] + ry;
                if let Some((state, ep)) = &lmc_ctx {
                    let step = state.step(i, [xi, yi], ep);
                    *x_out += step[0];
                    *y_out += step[1];
                }
            });
        std::mem::swap(&mut xs, &mut xs_new);
        std::mem::swap(&mut ys, &mut ys_new);

        if verbosity.normal_verbosity() && ((epoch + 1) % PRINT_EVERY == 0 || epoch + 1 == n_epochs)
        {
            println!("  Epoch {}/{}", epoch + 1, n_epochs);
            if let Some((_, ep)) = &lmc_ctx {
                println!(
                    "    distance correlation {:.4} | RMS radius {:.2}",
                    ep.corr, ep.radius
                );
            }
        }
    }

    for (i, p) in embd.iter_mut().enumerate() {
        p[0] = xs[i];
        p[1] = ys[i];
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(all(test, feature = "fft_tsne"))]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// Exact `sum_j K(d_ij) (y_i - y_j)` for one point.
    fn exact_field(xs: &[f64], ys: &[f64], i: usize, a: f64, b: f64) -> (f64, f64) {
        let (mut fx, mut fy) = (0.0, 0.0);
        for j in 0..xs.len() {
            let (dx, dy) = (xs[i] - xs[j], ys[i] - ys[j]);
            let k = ibfft_kernel(dx * dx + dy * dy, a, b, 1.0);
            fx += k * dx;
            fy += k * dy;
        }
        (fx, fy)
    }

    /// Clustered 2D points.
    fn clusters(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let centres: Vec<(f64, f64)> = (0..8)
            .map(|_| (rng.random_range(-15.0..15.0), rng.random_range(-15.0..15.0)))
            .collect();
        (0..n)
            .map(|i| {
                let (cx, cy) = centres[i % centres.len()];
                (
                    cx + rng.random_range(-1.5..1.5),
                    cy + rng.random_range(-1.5..1.5),
                )
            })
            .unzip()
    }

    #[test]
    fn test_ibfft_grid_size_follows_ibumap_rule() {
        // sqrt(4 n / ln n) dominates: 538 at 1e6, next listed size 576
        assert_eq!(ibfft_grid_size(1_000_000, 60.0, IBFFT_MAX_BOXES_CPU).0, 576);
        // capped: 1536 wanted at 9.3M, 512 allowed gives 432
        assert_eq!(ibfft_grid_size(9_284_886, 80.0, 512).0, 432);
        let (nb, w, _) = ibfft_grid_size(100_000, 40.0, IBFFT_MAX_BOXES_CPU);
        assert!(w * nb as f64 >= 40.0);
        assert!(w * nb as f64 <= 40.0 * (1.0 / 64.0f64).exp2() + 1e-9);
    }

    #[test]
    fn test_ibfft_field_matches_exact_sum() {
        let (xs, ys) = clusters(20_000, 1);
        let (a, b) = (1.577, 0.895);
        for field in [IbumapField::Displacement, IbumapField::Moments] {
            let f = ibfft_field(&xs, &ys, field, a, b, 1.0, IBFFT_MAX_BOXES_CPU);
            let mut errs: Vec<f64> = (0..xs.len())
                .step_by(97)
                .map(|i| {
                    let (ex, ey) = exact_field(&xs, &ys, i, a, b);
                    let (gx, gy) = (f[2 * i], f[2 * i + 1]);
                    ((gx - ex).powi(2) + (gy - ey).powi(2)).sqrt() / (ex * ex + ey * ey).sqrt()
                })
                .collect();
            errs.sort_by(|p, q| p.partial_cmp(q).unwrap());
            let median = errs[errs.len() / 2];
            // grid error, not rounding: the displacement form is the tighter
            let bound = if field == IbumapField::Displacement {
                0.1
            } else {
                0.5
            };
            assert!(median < bound, "{field:?}: median rel err {median}");
        }
    }

    #[test]
    fn test_ibumap_separates_clusters_and_is_deterministic() {
        // two random graphs with no edge between them, symmetric
        let n = 600;
        let mut rng = StdRng::seed_from_u64(3);
        let mut graph: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for i in 0..n {
            let base = (i / 300) * 300;
            for _ in 0..5 {
                let j = base + rng.random_range(0..300);
                if j != i {
                    graph[i].push((j, 1.0));
                    graph[j].push((i, 1.0));
                }
            }
        }
        let init: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![rng.random_range(-5.0..5.0), rng.random_range(-5.0..5.0)])
            .collect();
        let params = UmapOptimParams::<f64> {
            n_epochs: Some(200),
            ..UmapOptimParams::default_2d()
        };
        for field in [IbumapField::Displacement, IbumapField::Moments] {
            let mut e1 = init.clone();
            let mut e2 = init.clone();
            optimise_embedding_ibumap(&mut e1, &graph, &params, field, 0).unwrap();
            optimise_embedding_ibumap(&mut e2, &graph, &params, field, 0).unwrap();
            assert_eq!(e1, e2, "{field:?} not deterministic");
            assert!(e1.iter().flatten().all(|v| v.is_finite()));

            let centre = |s: &[Vec<f64>]| {
                let m = s.len() as f64;
                (
                    s.iter().map(|p| p[0]).sum::<f64>() / m,
                    s.iter().map(|p| p[1]).sum::<f64>() / m,
                )
            };
            let (c0, c1) = (centre(&e1[..300]), centre(&e1[300..]));
            let gap = ((c0.0 - c1.0).powi(2) + (c0.1 - c1.1).powi(2)).sqrt();
            let spread = |s: &[Vec<f64>], c: (f64, f64)| {
                s.iter()
                    .map(|p| ((p[0] - c.0).powi(2) + (p[1] - c.1).powi(2)).sqrt())
                    .sum::<f64>()
                    / s.len() as f64
            };
            assert!(
                gap > spread(&e1[..300], c0) + spread(&e1[300..], c1),
                "{field:?}: clusters not separated, gap {gap}"
            );
        }
    }
}
