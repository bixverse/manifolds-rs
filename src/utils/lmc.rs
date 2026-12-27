//! Landmark distance-correlation term (LMC) behind anchor t-SNE and anchor
//! UMAP.
//!
//! Adds `1 - Pearson(A, B)` to the usual loss, over all pairs of a point and a
//! small set of landmarks. `A` is the square root of the distance in the
//! embedding, `B` the rank of the distance in the data, in `[0, 1]`. The
//! correlation ignores the scale of the embedding, so the term shapes the
//! global layout without pulling towards any fixed one.
//!
//! Follows the point-level loss of AnchorMap with these differences: every
//! point gets a gradient rather than a sample of them, so no averaging over
//! cluster centres is needed; the term is a displacement of its own after the
//! optimiser's update, not a part of the gradient; and embedding distances are
//! softened, as the gradient of a square root is unbounded next to a landmark.
//!
//! Landmarks are held fixed in the gradient. They change every few epochs, so
//! every point takes its turn on the moving side.
//!
//! ### References
//!
//! Gildenblat & Pahnke, AnchorMap, 2026.

use ann_search_rs::utils::gemm::gemm;
use faer::{Accum, Mat, MatRef, Par};
use rand::{rngs::StdRng, seq::index, Rng, SeedableRng};
use rayon::prelude::*;

use crate::errors::ManifoldsError;
use crate::utils::traits::*;

/////////////
// Globals //
/////////////

/// Default weight for anchor t-SNE. Higher values buy global structure with
/// local structure.
pub const ANCHOR_TSNE_WEIGHT: f64 = 0.01;

/// Default fraction of the run over which the weight falls to zero in anchor
/// t-SNE.
pub const ANCHOR_TSNE_FADE: f64 = 0.2;

/// Default weight for anchor UMAP.
pub const ANCHOR_UMAP_WEIGHT: f64 = 0.2;

/// Default fraction of the run after which the term is off in anchor UMAP. UMAP
/// steps shrink to zero, so clusters the term has pushed into each other only
/// separate again if it stops while the steps are still large.
pub const ANCHOR_UMAP_END: f64 = 0.3;

/// Default fraction of the run over which the weight falls to zero in anchor
/// UMAP.
pub const ANCHOR_UMAP_FADE: f64 = 0.1;

/// Default number of landmarks. Fewer are cheaper, but the noise of the draw
/// costs local structure.
pub const LMC_LANDMARKS: usize = 64;

/// Default number of epochs a set of landmarks is kept.
pub const LMC_REFRESH: usize = 4;

/// Points the correlation statistics are computed on. Bounds their cost on
/// large data; the statistics are means over points, so a sample will do.
const LMC_STAT_POINTS: usize = 65_536;

/// Random pairs behind the distance ranks. The error of an empirical
/// distribution depends on this number alone, not on the size of the data.
const LMC_RANK_PAIRS: usize = 1 << 18;

/// Bins of the rank lookup table.
const LMC_RANK_BINS: usize = 4096;

/// Quantile of the sampled distances the lookup table ends at, so a single
/// outlier does not stretch the bins. Larger distances get rank one.
const LMC_RANK_TAIL: f64 = 0.9999;

/// Softening of embedding distances, as a fraction of the RMS radius of the
/// embedding. Not tuned.
pub(crate) const LMC_SOFTENING: f64 = 1e-2;

/// Longest displacement per epoch at full weight, as a fraction of the RMS
/// radius. Not tuned.
pub(crate) const LMC_STEP_CAP: f64 = 0.1;

/// Squared distances below this fraction of the summed squared norms are
/// recomputed from the coordinates, as the subtraction has cancelled.
const LMC_CANCEL: f64 = 1e-3;

/// Points per parallel task. Fixed, so that sums do not depend on the number
/// of threads.
const LMC_CHUNK: usize = 1024;

////////////
// Params //
////////////

/// Tunable knobs of the distance-correlation term.
#[derive(Debug, Clone, Copy)]
pub struct LmcParams<T> {
    /// Weight of the term. `0` disables it.
    pub weight: T,
    /// Fraction of the run after which the term is off
    pub end: T,
    /// Fraction of the run, up to `end`, over which the weight falls to zero
    pub fade: T,
    /// Number of landmarks
    pub n_landmarks: usize,
    /// Epochs a set of landmarks is kept
    pub refresh: usize,
}

impl<T: ManifoldsFloat> LmcParams<T> {
    /// Full-control constructor.
    ///
    /// ### Params
    ///
    /// * `weight` - Weight of the term
    /// * `end` - Fraction of the run after which the term is off
    /// * `fade` - Fraction of the run, up to `end`, over which the weight falls
    ///   to zero
    /// * `n_landmarks` - Number of landmarks. Defaults to [`LMC_LANDMARKS`]
    /// * `refresh` - Epochs a set of landmarks is kept. Defaults to
    ///   [`LMC_REFRESH`]
    ///
    /// ### Returns
    ///
    /// The parameter set.
    pub fn new(
        weight: T,
        end: T,
        fade: T,
        n_landmarks: Option<usize>,
        refresh: Option<usize>,
    ) -> Self {
        Self {
            weight,
            end,
            fade,
            n_landmarks: n_landmarks.unwrap_or(LMC_LANDMARKS),
            refresh: refresh.unwrap_or(LMC_REFRESH),
        }
    }

    /// Defaults for anchor t-SNE, active to the end of the run.
    ///
    /// ### Returns
    ///
    /// The parameter set.
    pub fn anchor_tsne_default() -> Self {
        let c = |v: f64| T::from_f64(v).unwrap();
        Self::new(
            c(ANCHOR_TSNE_WEIGHT),
            T::one(),
            c(ANCHOR_TSNE_FADE),
            None,
            None,
        )
    }

    /// Defaults for anchor UMAP, active early in the run only.
    ///
    /// ### Returns
    ///
    /// The parameter set.
    pub fn anchor_umap_default() -> Self {
        let c = |v: f64| T::from_f64(v).unwrap();
        Self::new(
            c(ANCHOR_UMAP_WEIGHT),
            c(ANCHOR_UMAP_END),
            c(ANCHOR_UMAP_FADE),
            None,
            None,
        )
    }

    /// Weight at an epoch.
    ///
    /// ### Params
    ///
    /// * `epoch` - Current epoch, 0-based
    /// * `n_epochs` - Total number of epochs
    ///
    /// ### Returns
    ///
    /// The weight, constant and then falling linearly to zero at `end`.
    fn weight_at(&self, epoch: usize, n_epochs: usize) -> f64 {
        let fade = self.fade.to_f64().unwrap() * n_epochs as f64;
        let left = self.end.to_f64().unwrap() * n_epochs as f64 - epoch as f64;
        if left <= 0.0 {
            return 0.0;
        }
        let factor = if left < fade { left / fade } else { 1.0 };
        self.weight.to_f64().unwrap() * factor
    }
}

///////////
// State //
///////////

/// Lookup table from data distance to rank.
#[derive(Debug, Clone)]
pub(crate) struct RankTable {
    /// Smallest sampled distance
    pub(crate) lo: f32,
    /// Bins per unit of distance
    pub(crate) inv_width: f32,
    /// Rank at the bin edges, `LMC_RANK_BINS + 1` values
    pub(crate) ranks: Vec<f32>,
}

impl RankTable {
    /// Table from a sample of distances.
    ///
    /// ### Params
    ///
    /// * `sample` - Distances, in any order
    ///
    /// ### Returns
    ///
    /// The table, or `None` if the distances are all the same or not finite.
    fn new(mut sample: Vec<f32>) -> Option<Self> {
        sample.par_sort_unstable_by(f32::total_cmp);
        let lo = *sample.first()?;
        let hi = sample[(LMC_RANK_TAIL * (sample.len() - 1) as f64) as usize];
        let width = (hi - lo) / LMC_RANK_BINS as f32;
        if !width.is_finite() || width <= 0.0 {
            return None;
        }
        let ranks = (0..=LMC_RANK_BINS)
            .map(|b| {
                let edge = lo + width * b as f32;
                sample.partition_point(|&d| d <= edge) as f32 / sample.len() as f32
            })
            .collect();
        Some(Self {
            lo,
            inv_width: 1.0 / width,
            ranks,
        })
    }

    /// Rank of a distance, linear within a bin.
    ///
    /// ### Params
    ///
    /// * `d` - Data distance
    ///
    /// ### Returns
    ///
    /// The rank in `[0, 1]`.
    #[inline(always)]
    fn get(&self, d: f32) -> f32 {
        let u = ((d - self.lo) * self.inv_width).clamp(0.0, LMC_RANK_BINS as f32);
        let b = (u as usize).min(LMC_RANK_BINS - 1);
        let (r0, r1) = (self.ranks[b], self.ranks[b + 1]);
        r0 + (u - b as f32) * (r1 - r0)
    }
}

/// Device labels of points relabelled on the device.
#[cfg(any(feature = "gpu", mlx_available))]
pub(crate) struct DeviceLabels(Option<Vec<u32>>);

#[cfg(any(feature = "gpu", mlx_available))]
impl DeviceLabels {
    /// Invert a permutation of the points.
    ///
    /// ### Params
    ///
    /// * `order` - Permutation `order[device] = input`, or `None` if the
    ///   labels are the same
    ///
    /// ### Returns
    ///
    /// The labels.
    pub(crate) fn new(order: Option<&[usize]>) -> Self {
        Self(order.map(|order| {
            let mut label = vec![0u32; order.len()];
            for (new, &old) in order.iter().enumerate() {
                label[old] = new as u32;
            }
            label
        }))
    }

    /// Translate a set of points.
    ///
    /// ### Params
    ///
    /// * `rows` - Input labels
    ///
    /// ### Returns
    ///
    /// Their device labels.
    pub(crate) fn of(&self, rows: &[usize]) -> Vec<u32> {
        rows.iter()
            .map(|&i| self.0.as_ref().map_or(i as u32, |label| label[i]))
            .collect()
    }
}

/// State of the distance-correlation term over a run.
pub struct LmcState<'a, T> {
    /// Tunable knobs
    params: LmcParams<T>,
    /// Data, samples x features
    pub(crate) data: MatRef<'a, T>,
    /// Squared norm of each row of `data`
    pub(crate) sq_norms: Vec<T>,
    /// Compare directions rather than positions
    pub(crate) cosine: bool,
    /// Data distance to rank
    pub(crate) table: RankTable,
    /// Source of the landmark draws
    rng: StdRng,
    /// Current landmarks
    pub(crate) landmarks: Vec<usize>,
    /// Rank of every point-landmark distance, `n x n_landmarks`, row-major.
    /// Empty until the first active epoch, and throughout on the device
    pub(crate) target: Vec<f32>,
    /// Points the statistics are computed on
    pub(crate) stat_rows: Vec<usize>,
    /// Active epochs since the start of the run
    active_epochs: usize,
}

/// Epoch-constant quantities of the term, for embeddings in `P`.
pub(crate) struct LmcEpoch<P> {
    /// Landmark positions
    landmarks: Vec<[P; 2]>,
    /// Mean of `A`
    pub(crate) mean_a: P,
    /// Mean of `B`
    pub(crate) mean_b: P,
    /// `1 / (sd_a * sd_b)`
    pub(crate) inv_ab: P,
    /// `r / sd_a^2`
    pub(crate) r_aa: P,
    /// Squared softening length
    pub(crate) soft_sq: P,
    /// Weight times the squared RMS radius, the scale of a displacement
    step: P,
    /// Longest displacement
    step_cap: P,
    /// Correlation at the start of the epoch
    pub(crate) corr: f64,
    /// RMS radius of the embedding
    pub(crate) radius: f64,
}

impl<'a, T: ManifoldsFloat> LmcState<'a, T> {
    /// Set up the term.
    ///
    /// ### Params
    ///
    /// * `params` - Tunable knobs
    /// * `data` - Data, samples x features
    /// * `metric` - `"cosine"` ranks cosine distances, anything else Euclidean
    /// * `seed` - Random seed
    ///
    /// ### Returns
    ///
    /// The state, or an error for parameters out of range or data whose points
    /// are all equally far apart.
    pub fn new(
        params: LmcParams<T>,
        data: MatRef<'a, T>,
        metric: &str,
        seed: u64,
    ) -> Result<Self, ManifoldsError> {
        let end = params.end.to_f64().unwrap_or(f64::NAN);
        let fade = params.fade.to_f64().unwrap_or(f64::NAN);
        let weight = params.weight.to_f64().unwrap_or(f64::NAN);
        if !(0.0..=1.0).contains(&end)
            || !(0.0..=1.0).contains(&fade)
            || !(weight >= 0.0 && weight.is_finite())
            || params.n_landmarks == 0
            || params.refresh == 0
        {
            return Err(ManifoldsError::LmcInvalidParams {
                weight,
                end,
                fade,
                n_landmarks: params.n_landmarks,
                refresh: params.refresh,
            });
        }
        let n = data.nrows();
        if n < 2 {
            return Err(ManifoldsError::LmcDegenerateDistances);
        }

        let cosine = metric.eq_ignore_ascii_case("cosine");
        let sq_norms: Vec<T> = (0..n)
            .into_par_iter()
            .map(|i| {
                (0..data.ncols())
                    .map(|k| data[(i, k)] * data[(i, k)])
                    .fold(T::zero(), |s, v| s + v)
            })
            .collect();

        let mut rng = StdRng::seed_from_u64(seed);
        let pairs: Vec<(usize, usize)> = (0..LMC_RANK_PAIRS)
            .map(|_| (rng.random_range(0..n), rng.random_range(0..n)))
            .filter(|(i, j)| i != j)
            .collect();
        let sample = pairs
            .par_iter()
            .map(|&(i, j)| {
                let dot = (0..data.ncols())
                    .map(|k| data[(i, k)] * data[(j, k)])
                    .fold(T::zero(), |s, v| s + v);
                data_distance(data, &sq_norms, cosine, i, j, dot)
            })
            .collect();
        let table = RankTable::new(sample).ok_or(ManifoldsError::LmcDegenerateDistances)?;

        let stat_rows = if n <= LMC_STAT_POINTS {
            (0..n).collect()
        } else {
            let mut rows = index::sample(&mut rng, n, LMC_STAT_POINTS).into_vec();
            rows.sort_unstable();
            rows
        };

        Ok(Self {
            params,
            data,
            sq_norms,
            cosine,
            table,
            rng,
            landmarks: Vec::new(),
            target: Vec::new(),
            stat_rows,
            active_epochs: 0,
        })
    }

    /// Landmarks per draw.
    ///
    /// ### Returns
    ///
    /// The number of landmarks, at most the number of points.
    pub(crate) fn n_landmarks(&self) -> usize {
        self.params.n_landmarks.min(self.data.nrows())
    }

    /// Advance the schedule by an epoch and redraw the landmarks when due.
    ///
    /// ### Params
    ///
    /// * `epoch` - Current epoch, 0-based
    /// * `n_epochs` - Total number of epochs
    /// * `factor` - The optimiser's own schedule on the weight
    ///
    /// ### Returns
    ///
    /// The weight and whether the landmarks changed, or `None` if the term is
    /// off this epoch.
    pub(crate) fn next_epoch(
        &mut self,
        epoch: usize,
        n_epochs: usize,
        factor: f64,
    ) -> Option<(f64, bool)> {
        let weight = factor * self.params.weight_at(epoch, n_epochs);
        if weight <= 0.0 {
            return None;
        }
        let redraw = self.active_epochs.is_multiple_of(self.params.refresh);
        if redraw {
            let (n, l) = (self.data.nrows(), self.n_landmarks());
            self.landmarks = index::sample(&mut self.rng, n, l).into_vec();
        }
        self.active_epochs += 1;
        Some((weight, redraw))
    }

    /// One feature of a row as the device distance kernels read it.
    ///
    /// ### Params
    ///
    /// * `i` - Row
    /// * `k` - Feature
    ///
    /// ### Returns
    ///
    /// The value, over the row norm for cosine distances. A zero row stays
    /// zero, at cosine distance one from everything.
    #[cfg(any(feature = "gpu", mlx_available))]
    #[inline]
    fn feature<P: ManifoldsFloat>(&self, i: usize, k: usize) -> P {
        let mut v = self.data[(i, k)];
        if self.cosine && self.sq_norms[i] > T::zero() {
            v /= self.sq_norms[i].sqrt();
        }
        P::from_f64(v.to_f64().unwrap()).unwrap()
    }

    /// Data of a set of rows in tiles of `w` rows, for the device kernels.
    ///
    /// ### Params
    ///
    /// * `rows` - Number of rows
    /// * `row` - Input label of a row
    /// * `w` - Rows per tile
    ///
    /// ### Returns
    ///
    /// The values as `[tile][feature][row]`, the last tile padded with zeros.
    #[cfg(any(feature = "gpu", mlx_available))]
    pub(crate) fn tiles<P: ManifoldsFloat>(
        &self,
        rows: usize,
        row: impl Fn(usize) -> usize + Sync,
        w: usize,
    ) -> Vec<P> {
        let d = self.data.ncols();
        let mut tiles = vec![P::zero(); rows.next_multiple_of(w) * d];
        tiles
            .par_chunks_exact_mut(w * d)
            .enumerate()
            .for_each(|(t, tile)| {
                for u in 0..w.min(rows - t * w) {
                    let i = row(t * w + u);
                    for k in 0..d {
                        tile[k * w + u] = self.feature(i, k);
                    }
                }
            });
        tiles
    }

    /// Data of the current landmarks, for the device kernels.
    ///
    /// ### Returns
    ///
    /// The values, row-major `[l * d]`.
    #[cfg(any(feature = "gpu", mlx_available))]
    pub(crate) fn landmark_data<P: ManifoldsFloat>(&self) -> Vec<P> {
        self.landmarks
            .iter()
            .flat_map(|&i| (0..self.data.ncols()).map(move |k| self.feature(i, k)))
            .collect()
    }

    /// Check that the state covers the points of an embedding.
    ///
    /// ### Params
    ///
    /// * `n_embd` - Number of points in the embedding
    ///
    /// ### Returns
    ///
    /// `Ok(())`, or `GraphSizeMismatch`.
    pub(crate) fn check_size(&self, n_embd: usize) -> Result<(), ManifoldsError> {
        if self.data.nrows() != n_embd {
            return Err(ManifoldsError::GraphSizeMismatch {
                n_graph: self.data.nrows(),
                n_embd,
            });
        }
        Ok(())
    }

    /// Rank the data distance of every point to the current landmarks.
    pub(crate) fn fill_target(&mut self) {
        let (n, d, l) = (self.data.nrows(), self.data.ncols(), self.landmarks.len());
        self.target.resize(n * l, 0.0);

        let (data, landmarks) = (self.data, &self.landmarks);
        let (sq_norms, cosine, table) = (&self.sq_norms, self.cosine, &self.table);
        // features x landmarks
        let lm = Mat::<T>::from_fn(d, l, |k, j| data[(landmarks[j], k)]);

        self.target
            .par_chunks_mut(LMC_CHUNK * l)
            .enumerate()
            .for_each_init(
                || Mat::<T>::zeros(LMC_CHUNK, l),
                |dots, (c, out)| {
                    let first = c * LMC_CHUNK;
                    let rows = out.len() / l;
                    gemm(
                        dots.as_mut().subrows_mut(0, rows),
                        Accum::Replace,
                        data.subrows(first, rows),
                        lm.as_ref(),
                        T::one(),
                        Par::Seq,
                    );
                    for (r, row) in out.chunks_exact_mut(l).enumerate() {
                        for (j, b) in row.iter_mut().enumerate() {
                            let dist = data_distance(
                                data,
                                sq_norms,
                                cosine,
                                first + r,
                                landmarks[j],
                                dots[(r, j)],
                            );
                            *b = table.get(dist);
                        }
                    }
                },
            );
    }

    /// Prepare an epoch: redraw the landmarks when due, then compute the
    /// correlation statistics.
    ///
    /// ### Params
    ///
    /// * `pos` - Position of a point, before this epoch's update
    /// * `epoch` - Current epoch, 0-based
    /// * `n_epochs` - Total number of epochs
    /// * `factor` - The optimiser's own schedule on the weight; `0` switches the
    ///   term off
    ///
    /// ### Returns
    ///
    /// The constants [`LmcState::step`] reads, or `None` if the term is off
    /// this epoch or the correlation is undefined.
    pub(crate) fn begin_epoch<P, F>(
        &mut self,
        pos: F,
        epoch: usize,
        n_epochs: usize,
        factor: f64,
    ) -> Option<LmcEpoch<P>>
    where
        P: ManifoldsFloat,
        F: Fn(usize) -> [P; 2] + Sync,
    {
        let (weight, redrawn) = self.next_epoch(epoch, n_epochs, factor)?;
        if redrawn {
            self.fill_target();
        }

        let l = self.landmarks.len();
        let n_stat = self.stat_rows.len() as f64;
        // x, y, x^2 + y^2
        let [sx, sy, sq] = self.sum_over_stat_rows(|i| {
            let [x, y] = pos(i).map(|v| v.to_f64().unwrap());
            [x, y, x * x + y * y]
        });
        let radius_sq = sq / n_stat - (sx / n_stat).powi(2) - (sy / n_stat).powi(2);
        if !radius_sq.is_finite() || radius_sq <= 0.0 {
            return None;
        }

        let landmarks: Vec<[P; 2]> = self.landmarks.iter().map(|&i| pos(i)).collect();
        let soft_sq = P::from_f64(LMC_SOFTENING * LMC_SOFTENING * radius_sq).unwrap();
        // A, B, A^2, B^2, AB
        let [sa, sb, saa, sbb, sab] = self.sum_over_stat_rows(|i| {
            let yi = pos(i);
            let mut s = [0.0_f64; 5];
            for (lm, &b) in landmarks.iter().zip(&self.target[i * l..(i + 1) * l]) {
                let (dx, dy) = (yi[0] - lm[0], yi[1] - lm[1]);
                let dist = (dx * dx + dy * dy + soft_sq).sqrt();
                let (a, b) = (dist.sqrt().to_f64().unwrap(), b as f64);
                for (s, v) in s.iter_mut().zip([a, b, a * a, b * b, a * b]) {
                    *s += v;
                }
            }
            s
        });
        let pairs = n_stat * l as f64;
        let (mean_a, mean_b) = (sa / pairs, sb / pairs);
        let var_a = saa / pairs - mean_a * mean_a;
        let var_b = sbb / pairs - mean_b * mean_b;
        if !(var_a > 0.0 && var_b > 0.0) {
            return None;
        }
        let sd_ab = (var_a * var_b).sqrt();
        let corr = (sab / pairs - mean_a * mean_b) / sd_ab;

        let c = |v: f64| P::from_f64(v).unwrap();
        Some(LmcEpoch {
            landmarks,
            mean_a: c(mean_a),
            mean_b: c(mean_b),
            inv_ab: c(1.0 / sd_ab),
            r_aa: c(corr / var_a),
            soft_sq,
            step: c(weight * radius_sq),
            step_cap: c(LMC_STEP_CAP * radius_sq.sqrt()),
            corr,
            radius: radius_sq.sqrt(),
        })
    }

    /// Sum a function over the rows the statistics are computed on.
    ///
    /// ### Params
    ///
    /// * `f` - Terms of one row
    ///
    /// ### Returns
    ///
    /// The sums, independent of the number of threads.
    fn sum_over_stat_rows<const K: usize>(&self, f: impl Fn(usize) -> [f64; K] + Sync) -> [f64; K] {
        let add = |mut s: [f64; K], v: [f64; K]| {
            for (s, v) in s.iter_mut().zip(v) {
                *s += v;
            }
            s
        };
        let parts: Vec<[f64; K]> = self
            .stat_rows
            .par_chunks(LMC_CHUNK)
            .map(|rows| rows.iter().map(|&i| f(i)).fold([0.0; K], add))
            .collect();
        parts.into_iter().fold([0.0; K], add)
    }

    /// Gradient of `1 - Pearson(A, B)` with respect to one point, times the
    /// number of points.
    ///
    /// ### Params
    ///
    /// * `i` - Point index
    /// * `yi` - Its position
    /// * `ep` - Epoch constants
    ///
    /// ### Returns
    ///
    /// The gradient, landmarks held fixed.
    #[inline]
    fn grad<P: ManifoldsFloat>(&self, i: usize, yi: [P; 2], ep: &LmcEpoch<P>) -> [P; 2] {
        let l = ep.landmarks.len();
        let (mut gx, mut gy) = (P::zero(), P::zero());
        for (lm, &b) in ep.landmarks.iter().zip(&self.target[i * l..(i + 1) * l]) {
            let (dx, dy) = (yi[0] - lm[0], yi[1] - lm[1]);
            let dist = (dx * dx + dy * dy + ep.soft_sq).sqrt();
            let a = dist.sqrt();
            let dcorr =
                (P::from_f32(b).unwrap() - ep.mean_b) * ep.inv_ab - (a - ep.mean_a) * ep.r_aa;
            let coef = dcorr / (a * dist);
            gx += coef * dx;
            gy += coef * dy;
        }
        // d sqrt(dist) / dy = (y - landmark) / (2 a dist)
        let scale = P::from_f64(-0.5 / l as f64).unwrap();
        [gx * scale, gy * scale]
    }

    /// Displacement of one point.
    ///
    /// The gradient falls as the embedding grows, so it is scaled by the
    /// squared radius: a weight then means the same relative move at any scale.
    ///
    /// ### Params
    ///
    /// * `i` - Point index
    /// * `yi` - Its position before the update
    /// * `ep` - Epoch constants
    ///
    /// ### Returns
    ///
    /// The displacement to add.
    #[inline]
    pub(crate) fn step<P: ManifoldsFloat>(&self, i: usize, yi: [P; 2], ep: &LmcEpoch<P>) -> [P; 2] {
        let [gx, gy] = self.grad(i, yi, ep);
        let (sx, sy) = (-ep.step * gx, -ep.step * gy);
        let norm = (sx * sx + sy * sy).sqrt();
        let s = if norm > ep.step_cap {
            ep.step_cap / norm
        } else {
            P::one()
        };
        [sx * s, sy * s]
    }
}

/////////////
// Helpers //
/////////////

/// Distance between two rows of the data from their dot product.
///
/// ### Params
///
/// * `data` - Data, samples x features
/// * `sq_norms` - Squared row norms
/// * `cosine` - Cosine rather than Euclidean distance
/// * `i`, `j` - Rows
/// * `dot` - Their dot product
///
/// ### Returns
///
/// The distance. A zero row is at cosine distance one from everything.
#[inline]
fn data_distance<T: ManifoldsFloat>(
    data: MatRef<T>,
    sq_norms: &[T],
    cosine: bool,
    i: usize,
    j: usize,
    dot: T,
) -> f32 {
    if cosine {
        let norm = (sq_norms[i] * sq_norms[j]).sqrt();
        let sim = if norm > T::zero() {
            dot / norm
        } else {
            T::zero()
        };
        return (T::one() - sim).max(T::zero()).to_f32().unwrap();
    }
    let sum = sq_norms[i] + sq_norms[j];
    let mut sq = sum - (dot + dot);
    if sq < T::from_f64(LMC_CANCEL).unwrap() * sum {
        sq = (0..data.ncols())
            .map(|k| data[(i, k)] - data[(j, k)])
            .fold(T::zero(), |s, v| s + v * v);
    }
    sq.sqrt().to_f32().unwrap()
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Gaussian-free test data: uniform coordinates, features of falling spread.
    fn data(n: usize, d: usize) -> Mat<f64> {
        let mut rng = StdRng::seed_from_u64(1);
        Mat::from_fn(n, d, |_, k| rng.random_range(-1.0..1.0) / (k + 1) as f64)
    }

    /// Knobs with the term live from the first epoch.
    fn params() -> LmcParams<f64> {
        LmcParams {
            weight: 1.0,
            end: 1.0,
            fade: 0.2,
            n_landmarks: 16,
            refresh: 4,
        }
    }

    /// Random embedding positions.
    fn positions(n: usize) -> Vec<[f64; 2]> {
        let mut rng = StdRng::seed_from_u64(2);
        (0..n)
            .map(|_| [rng.random_range(-5.0..5.0), rng.random_range(-5.0..5.0)])
            .collect()
    }

    /// `1 - Pearson(A, B)` with landmarks and softening taken from `ep`.
    fn loss(state: &LmcState<f64>, ep: &LmcEpoch<f64>, pos: &[[f64; 2]]) -> f64 {
        let l = ep.landmarks.len();
        let mut pairs = Vec::new();
        for (i, p) in pos.iter().enumerate() {
            for (j, lm) in ep.landmarks.iter().enumerate() {
                let sq = (p[0] - lm[0]).powi(2) + (p[1] - lm[1]).powi(2) + ep.soft_sq;
                pairs.push((sq.powf(0.25), state.target[i * l + j] as f64));
            }
        }
        let m = pairs.len() as f64;
        let ma = pairs.iter().map(|p| p.0).sum::<f64>() / m;
        let mb = pairs.iter().map(|p| p.1).sum::<f64>() / m;
        let cov = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum::<f64>();
        let va = pairs.iter().map(|p| (p.0 - ma).powi(2)).sum::<f64>();
        let vb = pairs.iter().map(|p| (p.1 - mb).powi(2)).sum::<f64>();
        1.0 - cov / (va * vb).sqrt()
    }

    #[test]
    fn test_lmc_gradient_matches_finite_differences() {
        let n = 200;
        let x = data(n, 8);
        let mut state = LmcState::new(params(), x.as_ref(), "euclidean", 3).unwrap();
        let mut pos = positions(n);
        let ep = state
            .begin_epoch(|i| pos[i], 0, 100, 1.0)
            .expect("active epoch");
        assert_relative_eq!(1.0 - ep.corr, loss(&state, &ep, &pos), epsilon = 1e-10);

        let h = 1e-5;
        for i in [0, 57, 199, state.landmarks[0]] {
            let g = state.grad(i, pos[i], &ep);
            for k in 0..2 {
                let y = pos[i][k];
                pos[i][k] = y + h;
                let up = loss(&state, &ep, &pos);
                pos[i][k] = y - h;
                let down = loss(&state, &ep, &pos);
                pos[i][k] = y;
                let fd = (up - down) / (2.0 * h) * n as f64;
                assert_relative_eq!(g[k], fd, max_relative = 1e-5, epsilon = 1e-7);
            }
        }
    }

    #[test]
    fn test_lmc_step_scales_with_the_embedding() {
        let n = 300;
        let x = data(n, 5);
        let pos = positions(n);
        let step = |scale: f64| {
            let mut state = LmcState::new(params(), x.as_ref(), "euclidean", 3).unwrap();
            let at = |i: usize| pos[i].map(|v| v * scale);
            let ep = state.begin_epoch(at, 0, 100, 1.0).unwrap();
            state.step(11, at(11), &ep)
        };
        let (small, large) = (step(1.0), step(100.0));
        for k in 0..2 {
            assert_relative_eq!(small[k] * 100.0, large[k], max_relative = 1e-9);
        }
    }

    #[test]
    fn test_lmc_steps_raise_the_correlation() {
        let n = 1000;
        let x = data(n, 6);
        let mut p = params();
        p.weight = 0.3;
        let mut state = LmcState::new(p, x.as_ref(), "euclidean", 3).unwrap();
        let mut pos = positions(n);
        let mut corrs = Vec::new();
        for epoch in 0..200 {
            let ep = state.begin_epoch(|i| pos[i], epoch, 1000, 1.0).unwrap();
            corrs.push(ep.corr);
            pos = (0..n)
                .map(|i| {
                    let s = state.step(i, pos[i], &ep);
                    [pos[i][0] + s[0], pos[i][1] + s[1]]
                })
                .collect();
        }
        assert!(corrs[0].abs() < 0.2, "start {}", corrs[0]);
        assert!(corrs[199] > 0.7, "end {}", corrs[199]);
    }

    #[test]
    fn test_lmc_target_matches_direct_ranks() {
        let n = 1500;
        let x = data(n, 7);
        for metric in ["euclidean", "cosine"] {
            let mut state = LmcState::new(params(), x.as_ref(), metric, 9).unwrap();
            state.next_epoch(0, 100, 1.0).unwrap();
            state.fill_target();
            for i in [0, 1024, 1499] {
                for (j, &lm) in state.landmarks.iter().enumerate() {
                    let row = |r: usize| (0..7).map(|k| x[(r, k)]).collect::<Vec<f64>>();
                    let (a, b) = (row(i), row(lm));
                    let dot: f64 = a.iter().zip(&b).map(|(u, v)| u * v).sum();
                    let sq = |v: &[f64]| v.iter().map(|u| u * u).sum::<f64>();
                    let dist = if metric == "cosine" {
                        1.0 - dot / (sq(&a) * sq(&b)).sqrt()
                    } else {
                        a.iter()
                            .zip(&b)
                            .map(|(u, v)| (u - v).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    };
                    let want = state.table.get(dist as f32);
                    assert_relative_eq!(state.target[i * 16 + j], want, epsilon = 1e-4);
                }
            }
        }
    }

    #[test]
    fn test_lmc_weight_schedule() {
        let mut p = params();
        assert_eq!(p.weight_at(10, 100), 1.0);
        assert_eq!(p.weight_at(80, 100), 1.0);
        assert_relative_eq!(p.weight_at(90, 100), 0.5);
        assert_relative_eq!(p.weight_at(99, 100), 0.05);
        p.end = 0.5;
        assert_eq!(p.weight_at(30, 100), 1.0);
        assert_relative_eq!(p.weight_at(40, 100), 0.5);
        assert_eq!(p.weight_at(50, 100), 0.0);
    }

    #[test]
    fn test_lmc_rejects_bad_input() {
        let x = data(50, 3);
        let mut p = params();
        p.refresh = 0;
        assert!(matches!(
            LmcState::new(p, x.as_ref(), "euclidean", 0),
            Err(ManifoldsError::LmcInvalidParams { .. })
        ));
        let same = Mat::<f64>::from_fn(50, 3, |_, _| 1.0);
        assert!(matches!(
            LmcState::new(params(), same.as_ref(), "euclidean", 0),
            Err(ManifoldsError::LmcDegenerateDistances)
        ));
    }
}
