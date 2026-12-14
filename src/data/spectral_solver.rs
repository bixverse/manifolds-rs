//! Leading non-trivial eigenvectors of a normalised graph adjacency, for the
//! spectral initialisation.
//!
//! The leading eigenvalues of a large kNN graph sit so close to 1 that a
//! Krylov solve from a random start needs hundreds of products to separate
//! them. Large components are therefore solved in three steps:
//!
//! 1. Aggregate the vertices into [`COARSE_NODES`] groups and solve that small
//!    graph with Lanczos.
//! 2. Spread the coarse eigenvectors back over the vertices.
//! 3. Alternate a Chebyshev filter on the full graph with a Rayleigh-Ritz
//!    step until the vectors have converged. On most kNN graphs one round
//!    does.
//!
//! Small components go to Lanczos directly.
//!
//! The filter runs in `f32`: it is limited by memory traffic, and the result
//! only seeds an optimiser. Everything that reduces over vertices runs in
//! `f64` over fixed blocks and the small dense algebra is sequential, so a
//! seed gives the same result on any thread count.

use ann_search_rs::prelude::SimdDistance;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use rand::{rngs::StdRng, seq::index::sample, Rng, SeedableRng};
use rayon::prelude::*;

use crate::prelude::*;
use crate::utils::math::*;

////////////
// Consts //
////////////

/// Component size from which the coarse start replaces plain Lanczos.
///
/// Below it a converged Lanczos solve is cheap and the aggregates would hold
/// only a handful of vertices each. Well above it, chain-like components make
/// Lanczos burn its whole restart budget.
const COARSE_MIN_VERTICES: usize = 4 * COARSE_NODES;

/// Aggregates in the coarse graph.
///
/// More of them give a better start at the price of a slower coarse solve.
/// The filter makes up for a crude start, so this stays small.
const COARSE_NODES: usize = 1024;

/// Highest degree of one Chebyshev filter, i.e. its sparse products on the full
/// graph.
///
/// Half of this is enough on most graphs, but then the accuracy depends on
/// which vertices the seed picks as aggregate centres.
const FILTER_DEGREE: usize = 20;

/// Largest factor by which one filter may amplify a vector.
///
/// With a wide spectral gap a high degree amplifies the first eigenvector so
/// much that every column collapses onto it and the others are lost in `f32`
/// round-off. The degree is lowered to stay within this gain, and the
/// Rayleigh-Ritz step in between separates the columns again.
const FILTER_GAIN: f64 = 1e3;

/// Sparse products after which the refinement stops, converged or not. Graphs
/// without a spectral gap never converge.
const MAX_PRODUCTS: usize = 100;

/// Residual at which the refinement stops, relative to the gap between the
/// wanted eigenvalues and the smallest one in the block. The Rayleigh-Ritz step
/// separates the vectors inside the block, so only what lies beyond it counts.
const REFINE_TOL: f64 = 0.1;

/// The aggregation visits only the neighbours of freshly labelled vertices while
/// those are fewer than one in this many of the open ones. Not tuned.
const FRONTIER_RATIO: usize = 16;

/// Columns per SIMD lane group. The filtered block is a multiple of this wide.
const LANES: usize = 8;

/// Fewest vectors filtered on top of the requested ones.
///
/// The filter separates the wanted eigenvectors from those outside the block,
/// so the guard vectors absorb eigenvalues close to the wanted ones.
const MIN_GUARD: usize = 4;

/// One guard vector per this many requested ones, if that is more than
/// [`MIN_GUARD`].
const GUARD_SHARE: usize = 4;

/// Bounds on the lower edge of the filter's pass band, which is the smallest
/// Ritz value of the block. They only keep the filter well defined.
const FILTER_EDGE: (f64, f64) = (0.0, 0.999_999);

/// Directions of the filtered block below this share of its largest Gram
/// eigenvalue are round-off and are dropped from the Rayleigh-Ritz step.
const RANK_TOL: f64 = 1e-12;

/// Relative residual tolerance of the Lanczos solve on a small component.
const DIRECT_TOL: f64 = 1e-6;

/// Restart budget of the Lanczos solve on a small component.
const DIRECT_RESTARTS: usize = 64;

/// Relative residual tolerance of the coarse solve. Has to undercut the spacing
/// of the leading eigenvalues, which is tiny on long thin components.
const COARSE_TOL: f64 = 1e-6;

/// Restart budget of the coarse solve.
const COARSE_RESTARTS: usize = 60;

/// Smallest Krylov basis of the coarse solve. Wide, as vectors this short are cheap to
/// orthogonalise.
const COARSE_BASIS: usize = 60;

/// Vertices per partial sum in the block reductions. Fixed, so that the
/// summation order does not follow the thread count. Not tuned.
const BLOCK_ROWS: usize = 4096;

/////////////
// Structs //
/////////////

/// One connected component of a normalised graph, read off a shared CSR.
///
/// `row` maps a local index to its global row, `col` a global column to its
/// local index. On a connected graph both are the identity and compile away.
pub(crate) struct Component<'a, T, R, C> {
    /// Row pointers of the whole graph
    pub indptr: &'a [usize],
    /// Global column of each edge
    pub indices: &'a [u32],
    /// Entries of `D^(-1/2) A D^(-1/2)`
    pub data: &'a [T],
    /// Square root of every vertex's degree, whole graph
    pub sqrt_degree: &'a [f64],
    /// Vertices in the component
    pub n: usize,
    /// Local index to global row
    pub row: R,
    /// Global column to local index
    pub col: C,
}

impl<T, R, C> Component<'_, T, R, C>
where
    T: ManifoldsFloat,
    R: Fn(usize) -> usize + Sync,
    C: Fn(usize) -> usize + Sync,
{
    /// Edges of a vertex.
    ///
    /// ### Params
    ///
    /// * `a` - Local vertex index
    ///
    /// ### Returns
    ///
    /// Iterator over `(local neighbour, weight)`.
    #[inline(always)]
    fn edges(&self, a: usize) -> impl Iterator<Item = (usize, T)> + '_ {
        let i = (self.row)(a);
        let range = self.indptr[i]..self.indptr[i + 1];
        self.indices[range.clone()]
            .iter()
            .zip(&self.data[range])
            .map(|(&j, &w)| ((self.col)(j as usize), w))
    }

    /// Sparse product with one vector, `y = S x`.
    ///
    /// ### Params
    ///
    /// * `x` - Vector of length `n`
    /// * `y` - Receives the product
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let kernel = |(c, y): (usize, &mut [f64])| {
            for (o, y_a) in y.iter_mut().enumerate() {
                *y_a = self
                    .edges(c * SPMV_ROW_CHUNK + o)
                    .map(|(b, w)| w.to_f64().unwrap() * x[b])
                    .sum();
            }
        };
        if self.n < PARALLEL_VEC_MIN {
            y.chunks_mut(SPMV_ROW_CHUNK).enumerate().for_each(kernel);
        } else {
            y.par_chunks_mut(SPMV_ROW_CHUNK)
                .enumerate()
                .for_each(kernel);
        }
    }

    /// Sparse product with a block, `y = alpha S x + beta x + gamma y`.
    ///
    /// ### Params
    ///
    /// * `x` - Row-major block, `n x width`
    /// * `y` - Row-major block of the same shape, updated in place
    /// * `width` - Columns, a multiple of [`LANES`]
    /// * `alpha` - Factor on the product
    /// * `beta` - Factor on `x`
    /// * `gamma` - Factor on the previous `y`
    fn apply_block(
        &self,
        x: &[f32],
        y: &mut [f32],
        width: usize,
        alpha: f32,
        beta: f32,
        gamma: f32,
    ) {
        y.par_chunks_mut(SPMV_ROW_CHUNK * width)
            .enumerate()
            .for_each(|(c, y)| {
                for (o, y_row) in y.chunks_exact_mut(width).enumerate() {
                    let a = c * SPMV_ROW_CHUNK + o;
                    for (g, y_lanes) in y_row.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
                        let lanes = |b: usize| -> &[f32; LANES] {
                            let at = b * width + g * LANES;
                            x[at..at + LANES].try_into().unwrap()
                        };
                        let mut acc = [0.0f32; LANES];
                        for (b, w) in self.edges(a) {
                            let w = w.to_f32().unwrap();
                            for (s, &v) in acc.iter_mut().zip(lanes(b)) {
                                *s += w * v;
                            }
                        }
                        for ((y, s), &v) in y_lanes.iter_mut().zip(acc).zip(lanes(a)) {
                            *y = alpha * s + beta * v + gamma * *y;
                        }
                    }
                }
            });
    }

    /// Top eigenvector of the component, known in closed form.
    ///
    /// ### Returns
    ///
    /// `sqrt(degree)` scaled to unit norm, which has eigenvalue 1 and carries
    /// no layout information.
    fn trivial_vector(&self) -> Vec<f64> {
        let mut v: Vec<f64> = (0..self.n)
            .map(|a| self.sqrt_degree[(self.row)(a)])
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|x| *x /= norm);
        }
        v
    }
}

/////////////////
// Entry point //
/////////////////

/// Leading eigenvectors of a component, the trivial top one skipped.
///
/// ### Params
///
/// * `comp` - Connected component of a symmetric normalised graph
/// * `n_vectors` - Eigenvectors wanted
/// * `seed` - Random seed
///
/// ### Returns
///
/// Unit-norm vectors by descending eigenvalue, at most `n_vectors`. Fewer if
/// the operator does not have that many distinguishable directions.
pub(crate) fn leading_eigenvectors<T, R, C>(
    comp: &Component<T, R, C>,
    n_vectors: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, ManifoldsError>
where
    T: ManifoldsFloat,
    R: Fn(usize) -> usize + Sync,
    C: Fn(usize) -> usize + Sync,
{
    if comp.n < COARSE_MIN_VERTICES {
        let params = LanczosParams::new(None, DIRECT_RESTARTS, DIRECT_TOL);
        let ritz =
            lanczos_thick_restart(comp.n, n_vectors + 1, seed, params, |x, y| comp.apply(x, y))?;
        return Ok(ritz
            .vectors
            .chunks_exact(comp.n)
            .skip(1)
            .map(<[f64]>::to_vec)
            .collect());
    }

    let guard = MIN_GUARD.max(n_vectors / GUARD_SHARE);
    let width = (n_vectors + guard).next_multiple_of(LANES);
    let trivial = comp.trivial_vector();
    let (mut block, mut edge) = coarse_start(comp, &trivial, width, seed)?;
    deflate(&mut block, width, &trivial);

    let mut products = 0;
    loop {
        let (filtered, degree) = chebyshev_filter(comp, block, width, edge);
        block = filtered;
        deflate(&mut block, width, &trivial);
        let ritz = rayleigh_ritz(comp, &mut block, width, n_vectors)?;
        products += degree + 1;

        let rank = ritz.values.len();
        let converged = rank > n_vectors
            && ritz.residual <= REFINE_TOL * (ritz.values[n_vectors - 1] - ritz.values[rank - 1]);
        if converged || products >= MAX_PRODUCTS {
            return Ok((0..n_vectors.min(rank))
                .map(|t| {
                    block
                        .iter()
                        .skip(t)
                        .step_by(width)
                        .map(|&v| v as f64)
                        .collect()
                })
                .collect());
        }
        if rank < width {
            fill_random(&mut block, width, rank, seed.wrapping_add(products as u64));
            deflate(&mut block, width, &trivial);
        }
        edge = ritz.values.last().copied().unwrap_or(FILTER_EDGE.0);
    }
}

/// Overwrite the trailing columns of a block with random ones.
///
/// ### Params
///
/// * `block` - Row-major block
/// * `width` - Its columns
/// * `from` - First column to overwrite
/// * `seed` - Random seed
fn fill_random(block: &mut [f32], width: usize, from: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let scale = 1.0 / ((block.len() / width) as f32).sqrt();
    for row in block.chunks_exact_mut(width) {
        for v in &mut row[from..] {
            *v = rng.random_range(-scale..scale);
        }
    }
}

//////////////////
// Coarse start //
//////////////////

/// Group the vertices of a component into aggregates.
///
/// Random vertices act as centres. Every other vertex joins the aggregate of
/// its strongest neighbour that already belongs to one, sweep by sweep. Each
/// sweep reads the labels of the previous one only, so the result does not
/// depend on the thread count.
///
/// ### Params
///
/// * `comp` - Connected component
/// * `n_centres` - Aggregates wanted
/// * `seed` - Random seed
///
/// ### Returns
///
/// `(label per vertex, number of aggregates)`. One extra aggregate takes the
/// vertices no centre reaches, which only exist on a directed graph.
fn aggregate<T, R, C>(comp: &Component<T, R, C>, n_centres: usize, seed: u64) -> (Vec<u32>, usize)
where
    T: ManifoldsFloat,
    R: Fn(usize) -> usize + Sync,
    C: Fn(usize) -> usize + Sync,
{
    const UNSET: u32 = u32::MAX;

    let mut labels = vec![UNSET; comp.n];
    let mut rng = StdRng::seed_from_u64(seed);
    for (label, a) in sample(&mut rng, comp.n, n_centres).into_iter().enumerate() {
        labels[a] = label as u32;
    }
    let mut open: Vec<u32> = (0..comp.n as u32)
        .filter(|&a| labels[a as usize] == UNSET)
        .collect();
    let mut left = open.len();
    // whether `open` holds a frontier rather than every open vertex
    let mut partial = false;
    let mut last: Vec<u32> = (0..comp.n as u32)
        .filter(|&a| labels[a as usize] != UNSET)
        .collect();

    while left > 0 {
        // only neighbours of the last sweep's vertices can have become
        // reachable, so collect those while they are few
        let narrow = last.len() * FRONTIER_RATIO < left;
        if narrow {
            open = last
                .par_iter()
                .flat_map_iter(|&a| comp.edges(a as usize).map(|(b, _)| b as u32))
                .filter(|&b| labels[b as usize] == UNSET)
                .collect();
            open.par_sort_unstable();
            open.dedup();
        } else if partial {
            open = (0..comp.n as u32)
                .into_par_iter()
                .filter(|&a| labels[a as usize] == UNSET)
                .collect();
        }
        partial = narrow;
        let found: Vec<u32> = open
            .par_iter()
            .map(|&a| {
                let mut best = (-T::one(), UNSET);
                for (b, w) in comp.edges(a as usize) {
                    if labels[b] != UNSET && w > best.0 {
                        best = (w, labels[b]);
                    }
                }
                best.1
            })
            .collect();

        last.clear();
        for (&a, &label) in open.iter().zip(&found) {
            if label != UNSET {
                labels[a as usize] = label;
                last.push(a);
            }
        }
        left -= last.len();
        if last.is_empty() {
            labels
                .iter_mut()
                .filter(|l| **l == UNSET)
                .for_each(|l| *l = n_centres as u32);
            return (labels, n_centres + 1);
        }
        if !narrow {
            open.retain(|&a| labels[a as usize] == UNSET);
        }
    }
    (labels, n_centres)
}

/// Approximate the leading eigenvectors on a coarse version of the graph.
///
/// Galerkin projection of the operator onto vectors that equal the trivial
/// eigenvector inside one aggregate and zero elsewhere. That keeps the trivial
/// eigenvector exact on the coarse graph.
///
/// ### Params
///
/// * `comp` - Connected component
/// * `trivial` - Its unit-norm trivial eigenvector
/// * `width` - Vectors wanted
/// * `seed` - Random seed
///
/// ### Returns
///
/// `(row-major n x width block, coarse eigenvalue of its last column)`.
/// Columns the coarse graph cannot supply are random.
fn coarse_start<T, R, C>(
    comp: &Component<T, R, C>,
    trivial: &[f64],
    width: usize,
    seed: u64,
) -> Result<(Vec<f32>, f64), ManifoldsError>
where
    T: ManifoldsFloat,
    R: Fn(usize) -> usize + Sync,
    C: Fn(usize) -> usize + Sync,
{
    let (labels, m) = aggregate(comp, COARSE_NODES, seed);

    let mut members: Vec<Vec<u32>> = vec![Vec::new(); m];
    let mut inv_norm = vec![0.0f64; m];
    for (a, &label) in labels.iter().enumerate() {
        members[label as usize].push(a as u32);
        inv_norm[label as usize] += trivial[a] * trivial[a];
    }
    for s in inv_norm.iter_mut() {
        *s = if *s > 0.0 { 1.0 / s.sqrt() } else { 0.0 };
    }

    let mut coarse = vec![0.0f64; m * m];
    coarse
        .par_chunks_exact_mut(m)
        .zip(&members)
        .enumerate()
        .for_each(|(p, (out, members))| {
            for &a in members {
                let a = a as usize;
                for (b, w) in comp.edges(a) {
                    out[labels[b] as usize] += trivial[a] * w.to_f64().unwrap() * trivial[b];
                }
            }
            for (v, &s) in out.iter_mut().zip(&inv_norm) {
                *v *= inv_norm[p] * s;
            }
        });

    let basis = COARSE_BASIS.max(2 * width + 20);
    let params = LanczosParams::new(Some(basis), COARSE_RESTARTS, COARSE_TOL);
    let ritz = lanczos_thick_restart(m, width + 1, seed, params, |x, y| {
        y.par_iter_mut()
            .with_min_len(64)
            .zip(coarse.par_chunks_exact(m))
            .for_each(|(y, row)| *y = f64::dot_simd(row, x));
    })?;

    let found = ritz.values.len() - 1;
    let mut block = vec![0.0f32; comp.n * width];
    block
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(a, row)| {
            let label = labels[a] as usize;
            let scale = trivial[a] * inv_norm[label];
            for (t, v) in row[..found].iter_mut().enumerate() {
                *v = (scale * ritz.vectors[(t + 1) * m + label]) as f32;
            }
        });
    if found < width {
        fill_random(&mut block, width, found, seed);
    }

    let edge = if found < width {
        FILTER_EDGE.0
    } else {
        ritz.values[width]
    };
    Ok((block, edge))
}

////////////////
// Refinement //
////////////////

/// Gram matrix of two row-major blocks, `X^T Y`.
///
/// ### Params
///
/// * `x` - Row-major block with `p` columns
/// * `p` - Columns of `x`
/// * `y` - Row-major block with `q` columns and as many rows as `x`
/// * `q` - Columns of `y`
///
/// ### Returns
///
/// The `p x q` product.
fn gram(x: &[f32], p: usize, y: &[f32], q: usize) -> Mat<f64> {
    let partials: Vec<Vec<f64>> = x
        .par_chunks(BLOCK_ROWS * p)
        .zip(y.par_chunks(BLOCK_ROWS * q))
        .map(|(x, y)| {
            let mut acc = vec![0.0f64; p * q];
            for (x, y) in x.chunks_exact(p).zip(y.chunks_exact(q)) {
                for (out, &u) in acc.chunks_exact_mut(q).zip(x) {
                    for (s, &v) in out.iter_mut().zip(y) {
                        *s += u as f64 * v as f64;
                    }
                }
            }
            acc
        })
        .collect();
    Mat::from_fn(p, q, |i, j| partials.iter().map(|a| a[i * q + j]).sum())
}

/// Remove the trivial eigenvector from every column of a block.
///
/// ### Params
///
/// * `block` - Row-major block, updated in place
/// * `width` - Its columns
/// * `trivial` - Unit-norm trivial eigenvector
fn deflate(block: &mut [f32], width: usize, trivial: &[f64]) {
    let partials: Vec<Vec<f64>> = block
        .par_chunks(BLOCK_ROWS * width)
        .zip(trivial.par_chunks(BLOCK_ROWS))
        .map(|(block, trivial)| {
            let mut acc = vec![0.0f64; width];
            for (row, &t) in block.chunks_exact(width).zip(trivial) {
                for (s, &v) in acc.iter_mut().zip(row) {
                    *s += t * v as f64;
                }
            }
            acc
        })
        .collect();
    let coeffs: Vec<f64> = (0..width)
        .map(|j| partials.iter().map(|a| a[j]).sum())
        .collect();

    block
        .par_chunks_exact_mut(width)
        .zip(trivial)
        .for_each(|(row, &t)| {
            for (v, &c) in row.iter_mut().zip(&coeffs) {
                *v -= (t * c) as f32;
            }
        });
}

/// Damp the eigenvectors below `edge` with a Chebyshev polynomial.
///
/// The polynomial stays within 1 on `[-1, edge]` and grows steeply above it.
///
/// ### Params
///
/// * `comp` - Connected component
/// * `x` - Row-major starting block
/// * `width` - Its columns
/// * `edge` - Eigenvalue from which vectors pass, clamped to [`FILTER_EDGE`]
///
/// ### Returns
///
/// `(filtered block, degree used)`.
///
/// ### References
///
/// Zhou & Saad, SIAM J. Matrix Anal. Appl., 2007
fn chebyshev_filter<T, R, C>(
    comp: &Component<T, R, C>,
    mut x: Vec<f32>,
    width: usize,
    edge: f64,
) -> (Vec<f32>, usize)
where
    T: ManifoldsFloat,
    R: Fn(usize) -> usize + Sync,
    C: Fn(usize) -> usize + Sync,
{
    let edge = edge.clamp(FILTER_EDGE.0, FILTER_EDGE.1);
    let alpha = (2.0 / (edge + 1.0)) as f32;
    let beta = ((1.0 - edge) / (edge + 1.0)) as f32;

    // T_q(x) = cosh(q acosh x), taken where the operator is largest, at 1
    let growth = ((3.0 - edge) / (1.0 + edge)).acosh();
    let degree = (((2.0 * FILTER_GAIN).ln() / growth) as usize).clamp(1, FILTER_DEGREE);

    let mut y = vec![0.0f32; x.len()];
    comp.apply_block(&x, &mut y, width, alpha, beta, 0.0);
    for _ in 1..degree {
        comp.apply_block(&y, &mut x, width, 2.0 * alpha, 2.0 * beta, -1.0);
        std::mem::swap(&mut x, &mut y);
    }
    (y, degree)
}

/// Outcome of one Rayleigh-Ritz step.
struct Ritz {
    /// Ritz values, descending. Fewer than the block is wide if some of its
    /// columns were linearly dependent.
    values: Vec<f64>,
    /// Largest residual norm over the wanted pairs.
    residual: f64,
}

/// Sequential product of two small matrices.
///
/// ### Params
///
/// * `a` - Left factor
/// * `b` - Right factor
///
/// ### Returns
///
/// `a b`
fn mul(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    out
}

/// Replace a block by the best eigenvector approximations within its span.
///
/// The block is whitened through the eigendecomposition of its Gram matrix
/// rather than a Cholesky factor, so linearly dependent columns drop out
/// instead of failing the factorisation.
///
/// ### Params
///
/// * `comp` - Connected component
/// * `block` - Row-major block. Receives unit-norm Ritz vectors by descending
///   Ritz value, zeros in the columns beyond the rank
/// * `width` - Its columns
/// * `n_vectors` - Leading pairs the residual covers
///
/// ### Returns
///
/// The [`Ritz`] values and residual.
fn rayleigh_ritz<T, R, C>(
    comp: &Component<T, R, C>,
    block: &mut [f32],
    width: usize,
    n_vectors: usize,
) -> Result<Ritz, ManifoldsError>
where
    T: ManifoldsFloat,
    R: Fn(usize) -> usize + Sync,
    C: Fn(usize) -> usize + Sync,
{
    let g = gram(block, width, block, width);
    // the filter scales columns very differently, so compare them normalised
    let scale: Vec<f64> = (0..width)
        .map(|i| {
            if g[(i, i)] > 0.0 {
                1.0 / g[(i, i)].sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let scaled = Mat::from_fn(width, width, |i, j| scale[i] * g[(i, j)] * scale[j]);
    let (lambda, u) = symmetric_eigen_descending(scaled.as_ref(), width)?;
    let rank = lambda
        .iter()
        .filter(|&&l| l > RANK_TOL * lambda[0].max(0.0))
        .count();
    if rank == 0 {
        block.fill(0.0);
        return Ok(Ritz {
            values: Vec::new(),
            residual: 0.0,
        });
    }
    let whiten = Mat::from_fn(width, rank, |i, j| scale[i] * u[(i, j)] / lambda[j].sqrt());

    let mut product = vec![0.0f32; block.len()];
    comp.apply_block(block, &mut product, width, 1.0, 0.0, 0.0);
    let h = gram(block, width, &product, width);
    let projected = mul(
        whiten.transpose(),
        mul(h.as_ref(), whiten.as_ref()).as_ref(),
    );
    let projected = Mat::from_fn(rank, rank, |i, j| {
        0.5 * (projected[(i, j)] + projected[(j, i)])
    });
    let (values, v) = symmetric_eigen_descending(projected.as_ref(), rank)?;
    let coeffs = mul(whiten.as_ref(), v.as_ref());
    // row-major, so each output column is one pass over the row
    let coeffs: Vec<f64> = (0..rank)
        .flat_map(|t| (0..width).map(move |i| (i, t)))
        .map(|at| coeffs[at])
        .collect();

    let wanted = n_vectors.min(rank);
    let partials: Vec<Vec<f64>> = block
        .par_chunks_mut(BLOCK_ROWS * width)
        .zip(product.par_chunks(BLOCK_ROWS * width))
        .map(|(block, product)| {
            let mut squares = vec![0.0f64; wanted];
            let mut rotated = vec![0.0f32; width];
            for (x, sx) in block
                .chunks_exact_mut(width)
                .zip(product.chunks_exact(width))
            {
                for (t, c) in coeffs.chunks_exact(width).enumerate() {
                    let y: f64 = x.iter().zip(c).map(|(&x, &c)| x as f64 * c).sum();
                    rotated[t] = y as f32;
                    if t < wanted {
                        let sy: f64 = sx.iter().zip(c).map(|(&x, &c)| x as f64 * c).sum();
                        squares[t] += (sy - values[t] * y).powi(2);
                    }
                }
                x.copy_from_slice(&rotated);
            }
            squares
        })
        .collect();
    let residual = (0..wanted)
        .map(|t| partials.iter().map(|p| p[t]).sum::<f64>().sqrt())
        .fold(0.0, f64::max);

    Ok(Ritz { values, residual })
}
