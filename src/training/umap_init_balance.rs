//! Force-balance scale of an initialisation, after umap-learn's
//! `init_rescale="balance"`.
//!
//! For a layout `X` the expected forces of one epoch are known in closed form,
//! so their work at a rescaled `s * X` can be evaluated for any `s`:
//!
//! * edge tension `T(s)`: mean over graph edges, by sampling rate, of
//!   `1 - q(s d)` with `q(d) = 1 / (1 + a d^2b)`;
//! * crowd pressure `R(s)`: the expected work of the soft-clipped repulsion
//!   from the negatives the layout would draw, hard-negative window and its
//!   starting repulsion scale included.
//!
//! The balance scale is the smallest `s` with `T(s) = R(s)`: below it the
//! layout is under net pressure and expands, above it under net tension. Both
//! sums only see distances, so each is reduced to a histogram over
//! `ln(distance)`, and every rescale by a whole number of bins is one shift of
//! that histogram against a table of the kernel.
//!
//! The samples are placed evenly with a fixed seed, so a layout always gets
//! the same answer. It is a static calculation on the initialisation: the
//! learning-rate schedule and the adaptation of the hard-negative scale are
//! not in it.

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rand_distr::StandardNormal;

use crate::prelude::*;
use crate::training::umap_csr::UmapCsrGraph;

///////////////
// Constants //
///////////////

/// Directed CSR entries sampled for the tension term (all of them, if fewer).
const BALANCE_EDGE_SAMPLES: usize = 64_000;

/// Sources whose negatives are sampled for the pressure term, over all
/// projections together.
const BALANCE_SOURCE_SAMPLES: usize = 8_000;

/// Negatives per source, spread evenly through the source's window.
const BALANCE_NEGS_PER_SOURCE: usize = 4;

/// Projection orders the hard-negative windows are taken from.
const BALANCE_PROJECTIONS: usize = 16;

/// Points ordered along each projection: an evenly spaced subset stands in
/// for the full order above this size, with the window shrunk in proportion.
const BALANCE_WINDOW_POOL: usize = 8_000;

/// Above this many points the edge and source samples grow in proportion to
/// the number of points, as large layouts are noisier to sample.
const BALANCE_GROW_ABOVE: f64 = 100_000.0;

/// Cap on that growth factor.
const BALANCE_GROW_LIMIT: f64 = 4.0;

/// Bins of `ln(distance)` the two sums are reduced to.
const BALANCE_BINS: usize = 512;

/// Most distance decades (as a natural-log width) the bins cover.
const BALANCE_LOG_RANGE: f64 = 23.0;

/// Rows the 5th-95th percentile span is measured on (all of them below this).
const BALANCE_SPAN_SAMPLES: usize = 200_000;

/// Searched range of the rescaled 5th-95th percentile span.
const BALANCE_SPAN_RANGE: (f64, f64) = (0.02, 5000.0);

/// Fixed sampling seed: the balance scale is a property of the layout, not of
/// the run's seed.
const BALANCE_SEED: u64 = 0;

/// Golden-ratio step that gives every source its own, evenly spread offset.
const GOLDEN_STEP: f64 = 0.618_033_988_749_894_9;

///////////
// Input //
///////////

/// Layout settings the balance calculation models.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BalanceSettings {
    /// Curve parameter `a`
    pub a: f64,
    /// Curve parameter `b`
    pub b: f64,
    /// Repulsion strength
    pub gamma: f64,
    /// Nominal negatives per positive sample
    pub neg_sample_rate: f64,
    /// Hard-negative window in points, already floored; `n` when off
    pub window: usize,
    /// Starting repulsion scale of the hard negatives
    pub neg_scale: f64,
    /// Attraction multiplier the layout applies (halved on small layouts)
    pub att_scale: f64,
    /// Ceiling of the soft repulsion clip
    pub clip_max: f64,
    /// Additive epsilon on the repulsive squared distance
    pub rep_eps: f64,
    /// Divisor of the nominal negative rate
    pub neg_period_scale: f64,
}

/////////////
// Helpers //
/////////////

/// Linear-interpolation quantile of a slice, as numpy's default.
///
/// ### Params
///
/// * `values` - The values; reordered in place
/// * `q` - Quantile in `[0, 1]`
///
/// ### Returns
///
/// The quantile, or `0` for an empty slice.
fn quantile(values: &mut [f64], q: f64) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let (_, &mut v_lo, upper) = values.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    if lo + 1 >= n {
        return v_lo;
    }
    let v_hi = upper.iter().copied().fold(f64::INFINITY, f64::min);
    v_lo + (pos - lo as f64) * (v_hi - v_lo)
}

/// Geometric mean over the axes of the 5th-95th percentile span.
///
/// ### Params
///
/// * `embd` - Flat row-major embedding `[n * n_dim]`
/// * `n_dim` - Embedding dimension
/// * `rng` - Picks the rows when there are more than `BALANCE_SPAN_SAMPLES`
///
/// ### Returns
///
/// The span. An axis without any counts as `1e-300`, so the result stays
/// positive.
fn robust_span<T: ManifoldsFloat>(embd: &[T], n_dim: usize, rng: &mut SmallRng) -> f64 {
    let n = embd.len() / n_dim;
    let rows: Vec<usize> = if n > BALANCE_SPAN_SAMPLES {
        (0..BALANCE_SPAN_SAMPLES)
            .map(|_| rng.random_range(0..n))
            .collect()
    } else {
        (0..n).collect()
    };
    let mut column = vec![0.0; rows.len()];
    let mut log_sum = 0.0;
    for d in 0..n_dim {
        for (c, &r) in column.iter_mut().zip(&rows) {
            *c = embd[r * n_dim + d].to_f64().unwrap();
        }
        let lo = quantile(&mut column, 0.05);
        let hi = quantile(&mut column, 0.95);
        log_sum += (hi - lo).max(1e-300).ln();
    }
    (log_sum / n_dim as f64).exp()
}

/// Euclidean distance between two rows, in `f64`.
///
/// ### Params
///
/// * `embd` - Flat row-major embedding
/// * `n_dim` - Embedding dimension
/// * `i` - First row
/// * `j` - Second row
///
/// ### Returns
///
/// The distance.
fn row_dist<T: ManifoldsFloat>(embd: &[T], n_dim: usize, i: usize, j: usize) -> f64 {
    (0..n_dim)
        .map(|c| {
            let d = embd[i * n_dim + c].to_f64().unwrap() - embd[j * n_dim + c].to_f64().unwrap();
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Lengths and weights of an evenly spread sample of the directed CSR entries.
///
/// One entry from each of `count` equal stretches of the CSR arrays, so the
/// sample is in order and covers the whole graph.
///
/// ### Params
///
/// * `embd` - Flat row-major embedding
/// * `n_dim` - Embedding dimension
/// * `csr` - The layout graph
/// * `count` - Entries to sample
/// * `rng` - Offsets within the stretches
///
/// ### Returns
///
/// `(lengths, weights)`.
fn edge_sample<T: ManifoldsFloat>(
    embd: &[T],
    n_dim: usize,
    csr: &UmapCsrGraph<T>,
    count: usize,
    rng: &mut SmallRng,
) -> (Vec<f64>, Vec<f64>) {
    let nnz = csr.csr_other_node.len();
    let selected: Vec<usize> = if count >= nnz {
        (0..nnz).collect()
    } else {
        let step = nnz as f64 / count as f64;
        (0..count)
            .map(|k| (((k as f64 + rng.random::<f64>()) * step) as usize).min(nnz - 1))
            .collect()
    };
    let mut lengths = Vec::with_capacity(selected.len());
    let mut weights = Vec::with_capacity(selected.len());
    let mut row = 0usize;
    for &e in &selected {
        while csr.node_edge_offsets[row + 1] as usize <= e {
            row += 1;
        }
        let j = csr.csr_other_node[e] as usize;
        lengths.push(row_dist(embd, n_dim, row, j));
        weights.push(csr.mu[csr.csr_edge_idx[e] as usize].to_f64().unwrap());
    }
    (lengths, weights)
}

/// Unit vectors for the projection orders.
///
/// In 2D, equal steps of angle over a half turn (a direction and its opposite
/// give the same order); otherwise random directions.
///
/// ### Params
///
/// * `n_dim` - Embedding dimension
/// * `count` - Number of directions
/// * `rng` - Random offset or directions
///
/// ### Returns
///
/// Flat `[count * n_dim]` unit vectors.
fn directions(n_dim: usize, count: usize, rng: &mut SmallRng) -> Vec<f64> {
    if n_dim == 2 {
        let offset: f64 = rng.random();
        return (0..count)
            .flat_map(|i| {
                let angle = (i as f64 + offset) * std::f64::consts::PI / count as f64;
                [angle.cos(), angle.sin()]
            })
            .collect();
    }
    let mut out = Vec::with_capacity(count * n_dim);
    for _ in 0..count {
        let v: Vec<f64> = (0..n_dim).map(|_| rng.sample(StandardNormal)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        out.extend(v.iter().map(|x| x / norm));
    }
    out
}

/// Distances from sampled sources to negatives drawn from their windows, and
/// the sources' weights.
///
/// For each direction, `m` points taken at equal steps through the data are
/// ordered by their projection. Sources sit at equal steps of rank, and a
/// source's negatives at equal steps through the window around it, never the
/// source itself.
///
/// ### Params
///
/// * `embd` - Flat row-major embedding
/// * `n_dim` - Embedding dimension
/// * `csr` - The layout graph
/// * `window` - Hard-negative window in points (`n` when off)
/// * `sources` - Total sources over all directions
/// * `rng` - Offsets of the equal steps
///
/// ### Returns
///
/// `(distances, weights, k)`: `k` distances per source in source order, and
/// one weight per source, its total edge weight.
fn negative_sample<T: ManifoldsFloat>(
    embd: &[T],
    n_dim: usize,
    csr: &UmapCsrGraph<T>,
    window: usize,
    sources: usize,
    rng: &mut SmallRng,
) -> (Vec<f64>, Vec<f64>, usize) {
    let n = embd.len() / n_dim;
    let m = n.min(BALANCE_WINDOW_POOL);
    let w_pool = ((window as f64 * m as f64 / n as f64).round() as usize)
        .clamp(2, m.max(2))
        .min(m);
    let dirs = directions(n_dim, BALANCE_PROJECTIONS, rng);
    let per_direction = (sources / BALANCE_PROJECTIONS).clamp(1, m);
    let k = BALANCE_NEGS_PER_SOURCE.min(w_pool.saturating_sub(1)).max(1);

    let mut dists = Vec::with_capacity(BALANCE_PROJECTIONS * per_direction * k);
    let mut weights = Vec::with_capacity(BALANCE_PROJECTIONS * per_direction);
    let mut pool = vec![0usize; m];
    let mut proj = vec![0.0f64; m];
    let mut order: Vec<usize> = (0..m).collect();
    for dir in dirs.chunks_exact(n_dim) {
        let starts: [f64; 3] = [rng.random(), rng.random(), rng.random()];
        for i in 0..m {
            let t = (((i as f64 + starts[0]) * n as f64 / m as f64) as usize).min(n - 1);
            pool[i] = t;
            proj[i] = (0..n_dim)
                .map(|c| embd[t * n_dim + c].to_f64().unwrap() * dir[c])
                .sum();
        }
        order.iter_mut().enumerate().for_each(|(i, o)| *o = i);
        order.sort_unstable_by(|&x, &y| proj[x].total_cmp(&proj[y]));

        for j in 0..per_direction {
            let rank =
                (((j as f64 + starts[1]) * m as f64 / per_direction as f64) as usize).min(m - 1);
            let src = pool[order[rank]];
            weights.push(
                (csr.node_edge_offsets[src] as usize..csr.node_edge_offsets[src + 1] as usize)
                    .map(|e| csr.mu[csr.csr_edge_idx[e] as usize].to_f64().unwrap())
                    .sum(),
            );
            let first = rank.saturating_sub(w_pool / 2).min(m - w_pool);
            let shift = (starts[2] + j as f64 * GOLDEN_STEP).fract();
            for q in 0..k {
                let mut at = first
                    + (((q as f64 + shift) * w_pool as f64 / k as f64) as usize).min(w_pool - 1);
                if at == rank {
                    at = if rank + 1 < first + w_pool {
                        rank + 1
                    } else {
                        rank - 1
                    };
                }
                dists.push(row_dist(embd, n_dim, src, pool[order[at]]));
            }
        }
    }
    (dists, weights, k)
}

/// Weight in each bin of `ln(distance)`, from `bottom` up in steps of `width`.
///
/// Zero distances do no work at any scale and are skipped.
///
/// ### Params
///
/// * `dists` - Distances
/// * `weights` - One weight per `per` consecutive distances
/// * `per` - Distances per weight
/// * `bottom` - Lower edge of the first bin
/// * `width` - Bin width
///
/// ### Returns
///
/// The histogram `[BALANCE_BINS]`.
fn log_histogram(dists: &[f64], weights: &[f64], per: usize, bottom: f64, width: f64) -> Vec<f64> {
    let mut out = vec![0.0; BALANCE_BINS];
    for (i, &d) in dists.iter().enumerate() {
        if d > 0.0 {
            let q = ((d.ln() - bottom) / width)
                .floor()
                .clamp(0.0, (BALANCE_BINS - 1) as f64);
            out[q as usize] += weights[i / per];
        }
    }
    out
}

//////////
// Core //
//////////

/// Multiplier that puts an initialisation at its force-balance scale.
///
/// ### Params
///
/// * `embd` - Flat row-major embedding `[n * n_dim]`
/// * `n_dim` - Embedding dimension
/// * `csr` - The layout graph, pruned as the layout sees it
/// * `s` - Layout settings the calculation models
///
/// ### Returns
///
/// The multiplier, or `None` when no balance scale exists (no edges, no
/// repulsion, a layout without extent, or no crossing in the searched range).
pub(crate) fn balance_multiplier<T: ManifoldsFloat>(
    embd: &[T],
    n_dim: usize,
    csr: &UmapCsrGraph<T>,
    s: &BalanceSettings,
) -> Option<f64> {
    let n = embd.len() / n_dim.max(1);
    if n < 2 || n_dim == 0 || csr.csr_other_node.is_empty() {
        return None;
    }
    let mut rng = SmallRng::seed_from_u64(BALANCE_SEED);
    let grow = (n as f64 / BALANCE_GROW_ABOVE).clamp(1.0, BALANCE_GROW_LIMIT);
    let window = s.window.clamp(1, n);
    let rate = (s.neg_sample_rate / s.neg_period_scale) * s.gamma.min(s.clip_max);

    let (edge_d, edge_w) = edge_sample(
        embd,
        n_dim,
        csr,
        (grow * BALANCE_EDGE_SAMPLES as f64) as usize,
        &mut rng,
    );
    let (neg_d, neg_w, k) = negative_sample(
        embd,
        n_dim,
        csr,
        window,
        (grow * BALANCE_SOURCE_SAMPLES as f64) as usize,
        &mut rng,
    );
    // the layout can draw the source itself, which does no work
    let not_self = 1.0 - 1.0 / window as f64;
    let edge_w_sum: f64 = edge_w.iter().sum();
    let neg_w_sum: f64 = neg_w.iter().sum();
    if edge_w_sum <= 0.0
        || neg_w_sum <= 0.0
        || rate <= 0.0
        || s.neg_scale <= 0.0
        || !edge_d.iter().any(|&d| d > 0.0)
    {
        return None;
    }

    let max_d = edge_d.iter().chain(&neg_d).copied().fold(0.0f64, f64::max);
    let top = max_d.max(1e-300).ln();
    let floor = edge_d
        .iter()
        .chain(&neg_d)
        .copied()
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    let bottom = if floor.is_finite() {
        floor.ln().max(top - BALANCE_LOG_RANGE)
    } else {
        top - BALANCE_LOG_RANGE
    };
    let width = (top - bottom).max(1.0) / BALANCE_BINS as f64;
    let edge_hist: Vec<f64> = log_histogram(&edge_d, &edge_w, 1, bottom, width)
        .into_iter()
        .map(|h| h / edge_w_sum.max(1e-300))
        .collect();
    let neg_hist: Vec<f64> = log_histogram(&neg_d, &neg_w, k, bottom, width)
        .into_iter()
        .map(|h| h * not_self / (k as f64 * neg_w_sum).max(1e-300))
        .collect();

    let span = robust_span(embd, n_dim, &mut rng);
    if !(span > 0.0 && span.is_finite()) {
        return None;
    }

    // every scale exp(m * width) shifts the bins m places, so one table of
    // each kernel serves all of them
    let m_lo = ((BALANCE_SPAN_RANGE.0 / span).ln() / width).floor() as i64;
    let m_hi = ((BALANCE_SPAN_RANGE.1 / span).ln() / width).ceil() as i64;
    let shifts = (m_hi - m_lo + 1) as usize;
    let two_b = 2.0 * s.b;
    let (pull, push): (Vec<f64>, Vec<f64>) = (0..BALANCE_BINS + shifts - 1)
        .map(|j| {
            let d = (bottom + (j as f64 + 0.5 + m_lo as f64) * width).exp();
            let t = s.a * d.powf(two_b);
            let pull = s.att_scale * t / (1.0 + t);
            let h = s.neg_scale * two_b * d / ((s.rep_eps + d * d) * (1.0 + t));
            (pull, rate * h.tanh() * d / two_b)
        })
        .unzip();
    // ln(tension / pressure) at each shift
    let f: Vec<f64> = (0..shifts)
        .map(|m| {
            let t: f64 = edge_hist.iter().zip(&pull[m..]).map(|(h, p)| h * p).sum();
            let r: f64 = neg_hist.iter().zip(&push[m..]).map(|(h, p)| h * p).sum();
            t.ln() - r.ln()
        })
        .collect();
    let m = f.windows(2).position(|w| w[0] < 0.0 && w[1] >= 0.0)?;
    let part = if f[m].is_finite() && f[m + 1].is_finite() {
        f[m] / (f[m] - f[m + 1])
    } else {
        0.5
    };
    Some(((m_lo as f64 + m as f64 + part) * width).exp())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// A 2D grid with each node linked to its right and upper neighbour.
    fn grid(side: usize) -> (Vec<f64>, UmapCsrGraph<f64>) {
        let n = side * side;
        let mut graph = vec![Vec::new(); n];
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                for j in [
                    (c + 1 < side).then(|| i + 1),
                    (r + 1 < side).then(|| i + side),
                ]
                .into_iter()
                .flatten()
                {
                    graph[i].push((j, 1.0));
                    graph[j].push((i, 1.0));
                }
            }
        }
        let embd = (0..n)
            .flat_map(|i| [(i % side) as f64, (i / side) as f64])
            .collect();
        (embd, UmapCsrGraph::from_graph(&graph).unwrap())
    }

    fn settings(n: usize) -> BalanceSettings {
        BalanceSettings {
            a: 0.58,
            b: 1.33,
            gamma: 1.0,
            neg_sample_rate: 5.0,
            window: n,
            neg_scale: 1.0,
            att_scale: 1.0,
            clip_max: 16.0,
            rep_eps: 0.001,
            neg_period_scale: 1.5,
        }
    }

    #[test]
    fn test_balance_multiplier_undoes_a_prior_rescale() {
        let (embd, csr) = grid(60);
        let s = settings(3600);
        let base = balance_multiplier(&embd, 2, &csr, &s).unwrap();
        let scaled: Vec<f64> = embd.iter().map(|x| x * 7.0).collect();
        let after = balance_multiplier(&scaled, 2, &csr, &s).unwrap();
        assert_relative_eq!(base / 7.0, after, max_relative = 1e-6);
    }

    #[test]
    fn test_balance_multiplier_none_without_repulsion() {
        let (embd, csr) = grid(20);
        let s = BalanceSettings {
            gamma: 0.0,
            ..settings(400)
        };
        assert!(balance_multiplier(&embd, 2, &csr, &s).is_none());
    }
}
