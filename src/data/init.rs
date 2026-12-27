//! Module containing functions to initialise embeddings. This ranges from
//! random initialisation, PCA-based initialisation and spectral initialisation
//! to the original NCVis graph-smoothed start.

use ann_search_rs::utils::gemm::clear_upper_vector_state;
use faer::{Mat, MatRef};
use rand::{
    rngs::StdRng,
    {Rng, SeedableRng},
};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use std::collections::VecDeque;

use crate::data::spectral_solver::{leading_eigenvectors, Component};
use crate::data::structures::*;
use crate::prelude::*;
use crate::training::ncvis_optimiser::NcvisGraph;
use crate::utils::math::*;

/// Range for spectral-based initialisation (based on uwot UMAP)
pub const SPECTRAL_RANGE: f64 = 10.0;

/// Range for randomly generated initialisation (based on uwot UMAP)
pub const RANDOM_RANGE: f64 = 10.0;

/// Range for PCA-based initialisation (based on uwot UMAP)
pub const PCA_RANGE: f64 = 1.0;

/// Component count above which the spectral meta-layout is abandoned.
///
/// `component_spectral_meta` builds a *dense* affinity graph over component
/// centroids, costing `O(n_components^2)` edges plus an
/// `O(n_components^2 * n_features)` distance loop before the Lanczos solve. At a
/// few hundred components that is free; at a few thousand it dwarfs the rest of
/// the initialisation.
///
/// The fallback above this threshold is deliberately NOT
/// `component_simplex_meta`: that gives a non-zero centroid to only the first
/// `2 * n_comp` components and leaves the rest at the origin, which would pile
/// thousands of components on top of each other.
const SPECTRAL_META_MAX_COMPONENTS: usize = 2_000;

/////////////
// Helpers //
/////////////

/// Different initialisation methods for the UMAP
#[derive(Clone, Debug)]
pub enum EmbdInit<T> {
    /// Spectral initialisation
    SpectralInit {
        /// Optional range parameters that overrides defaults
        range: Option<T>,
    },
    /// Random initialisation
    RandomInit {
        /// Optional range parameters that overrides defaults
        range: Option<T>,
    },
    /// PCA initialisation
    PcaInit {
        /// Optional range parameters that overrides defaults
        range: Option<T>,
        /// Shall randomised SVD be used
        randomised: bool,
    },
    /// Recursive label-propagation initialisation (umap-learn 0.6). Needs the
    /// UMAP curve, so only the UMAP entry point runs it, via
    /// [`crate::data::recursive_init::recursive_layout`].
    RecursiveInit {
        /// Optional range parameters that overrides defaults
        range: Option<T>,
    },
}

/// Parse the respective initialisation
///
/// ### Params
///
/// * `s` - String that defines the initialisation method
/// * `randomised` - Shall randomised SVD be used when initialising via PCA
/// * `range` - Optional range of the initialisation
///
/// ### Returns
///
/// The Option of a EmbdInit
pub fn parse_initialisation<T>(s: &str, randomised: bool, range: Option<T>) -> Option<EmbdInit<T>>
where
    T: ManifoldsFloat,
{
    match s.to_lowercase().as_str() {
        "spectral" => Some(EmbdInit::SpectralInit { range }),
        "pca" => Some(EmbdInit::PcaInit { randomised, range }),
        "random" => Some(EmbdInit::RandomInit { range }),
        "recursive" => Some(EmbdInit::RecursiveInit { range }),
        _ => None,
    }
}

//////////////
// Spectral //
//////////////

/// Rows sampled to tell a directed graph from a symmetric one.
///
/// A graph that is directed by construction is asymmetric in most of its rows,
/// so a small sample settles it. Not tuned.
const SYMMETRY_SAMPLE: usize = 1024;

/// Relative weight difference up to which two directions of an edge count as
/// equal, to allow for `f32` round-off.
const SYMMETRY_TOL: f64 = 1e-5;

/////////////
// Helpers //
/////////////

/// Graph in CSR form for the spectral path.
///
/// Weights stay in the caller's float type and columns are `u32`, so an f32
/// graph costs 8 bytes per edge. [`reorder_spectral_graph`] turns the graph
/// built for the component search into the one every solve reads.
struct SpectralGraph<T> {
    /// Row pointers, `n + 1` long
    indptr: Vec<usize>,
    /// Column of each edge
    indices: Vec<u32>,
    /// Weight of each edge
    data: Vec<T>,
    /// Square root of each vertex's degree, `0` for isolated ones. Empty until
    /// [`reorder_spectral_graph`] fills it.
    sqrt_degree: Vec<f64>,
}

/// Build the spectral CSR from a COO graph via a counting sort on rows
///
/// Entries keep their COO order within a row. That order fixes the summation
/// order of the degrees and the matvec, so it is part of the reproducibility
/// contract.
///
/// ### Params
///
/// * `graph` - Graph in COO format
///
/// ### Returns
///
/// The graph in CSR form, self-loops and all, with `sqrt_degree` still empty.
fn spectral_graph_from_coo<T>(graph: &CoordinateList<T>) -> Result<SpectralGraph<T>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let n = graph.n_samples;
    if n > u32::MAX as usize {
        return Err(ManifoldsError::TooManyVertices { n });
    }
    let nnz = graph.row_indices.len();

    let mut indptr = vec![0usize; n + 1];
    for &i in &graph.row_indices {
        indptr[i + 1] += 1;
    }
    for i in 0..n {
        indptr[i + 1] += indptr[i];
    }

    let mut indices = vec![0u32; nnz];
    let mut data = vec![T::zero(); nnz];
    let mut cursor = indptr[..n].to_vec();

    for ((&i, &j), &w) in graph
        .row_indices
        .iter()
        .zip(&graph.col_indices)
        .zip(&graph.values)
    {
        let p = cursor[i];
        indices[p] = j as u32;
        data[p] = w;
        cursor[i] += 1;
    }

    Ok(SpectralGraph {
        indptr,
        indices,
        data,
        sqrt_degree: Vec::new(),
    })
}

/// Check a sample of rows for edges without an equal reverse edge
///
/// ### Params
///
/// * `graph` - Graph in CSR form, before pruning
///
/// ### Returns
///
/// `false` if any sampled edge has no counterpart of the same weight. Repeated
/// edges can also give `false`.
fn looks_symmetric<T>(graph: &SpectralGraph<T>) -> bool
where
    T: ManifoldsFloat,
{
    let n = graph.indptr.len() - 1;
    let row = |i: usize| {
        let range = graph.indptr[i]..graph.indptr[i + 1];
        graph.indices[range.clone()].iter().zip(&graph.data[range])
    };
    (0..n)
        .into_par_iter()
        .step_by(n.div_ceil(SYMMETRY_SAMPLE).max(1))
        .all(|i| {
            row(i).all(|(&j, &w)| {
                let w = w.to_f64().unwrap();
                row(j as usize)
                    .find(|(&k, _)| k as usize == i)
                    .is_some_and(|(_, r)| (r.to_f64().unwrap() - w).abs() <= SYMMETRY_TOL * w.abs())
            })
        })
}

/// Add the reverse of every edge to a directed graph
///
/// ### Params
///
/// * `graph` - Directed graph in COO format
///
/// ### Returns
///
/// `A + A^T`. Edges present in both directions appear twice and sum up.
fn add_reverse_edges<T>(graph: &CoordinateList<T>) -> CoordinateList<T>
where
    T: ManifoldsFloat,
{
    CoordinateList {
        row_indices: [&graph.row_indices[..], &graph.col_indices].concat(),
        col_indices: [&graph.col_indices[..], &graph.row_indices].concat(),
        values: [&graph.values[..], &graph.values].concat(),
        n_samples: graph.n_samples,
    }
}

/// Connected-component decomposition of a graph
///
struct Components {
    /// Vertex indices belonging to each component, in BFS order
    members: Vec<Vec<usize>>,
    /// Component label of each vertex
    labels: Vec<u32>,
}

/// Find connected components using BFS
///
/// The traversal order (ascending start vertex, FIFO queue, CSR row order)
/// fixes both the component ordering and the vertex ordering within each
/// component.
///
/// Note this follows edges in the row-to-column direction only. On a symmetric
/// graph that gives true connected components; on a directed graph it gives
/// forward reachability.
///
/// ### Params
///
/// * `graph` - Graph in CSR form
///
/// ### Returns
///
/// The component decomposition, including per-vertex label.
fn find_connected_components<T>(graph: &SpectralGraph<T>) -> Components {
    let n = graph.indptr.len() - 1;

    let mut labels = vec![u32::MAX; n];
    let mut members = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n {
        if labels[start] != u32::MAX {
            continue;
        }

        let label = members.len() as u32;
        let mut component = Vec::new();
        queue.clear();
        queue.push_back(start);
        labels[start] = label;

        while let Some(node) = queue.pop_front() {
            component.push(node);
            for &neighbour in &graph.indices[graph.indptr[node]..graph.indptr[node + 1]] {
                let neighbour = neighbour as usize;
                if labels[neighbour] == u32::MAX {
                    labels[neighbour] = label;
                    queue.push_back(neighbour);
                }
            }
        }

        members.push(component);
    }

    Components { members, labels }
}

/// Reorder the graph by component, drop the edges the operator does not use
/// and normalise the rest
///
/// Vertex `members[c][a]` becomes row `offset_c + a`, where `offset_c` is the
/// size of the components before `c`. Every component is then one contiguous
/// block, and within it the BFS order puts neighbours close together, which
/// keeps the gathers of the sparse products in cache. The local index of a
/// vertex is its BFS position, on a connected graph too, so the random start
/// of the solver falls on other vertices than in input order.
///
/// Kept are the off-diagonal, within-component edges, in their original order
/// within each row, and degrees sum exactly those. Cross-component edges only
/// exist on a directed graph, where BFS reachability is asymmetric. What is
/// left is scaled to `D^(-1/2) A D^(-1/2)`.
///
/// ### Params
///
/// * `graph` - Graph in CSR form, as built for the component search
/// * `comps` - Component decomposition of `graph`
///
/// ### Returns
///
/// The reordered, pruned and normalised graph, `sqrt_degree` filled.
fn reorder_spectral_graph<T>(graph: &SpectralGraph<T>, comps: &Components) -> SpectralGraph<T>
where
    T: ManifoldsFloat,
{
    let labels = &comps.labels;
    let order: Vec<usize> = comps.members.concat();
    let n = order.len();
    let mut position = vec![0u32; n];
    for (p, &i) in order.iter().enumerate() {
        position[i] = p as u32;
    }
    let kept = |i: usize| {
        let range = graph.indptr[i]..graph.indptr[i + 1];
        graph.indices[range.clone()]
            .iter()
            .zip(&graph.data[range])
            .map(|(&j, &w)| (j as usize, w.to_f64().unwrap()))
            .filter(move |&(j, _)| j != i && labels[j] == labels[i])
    };

    let (counts, sqrt_degree): (Vec<usize>, Vec<f64>) = order
        .par_iter()
        .map(|&i| {
            let (count, degree) = kept(i).fold((0, 0.0f64), |(c, d), (_, w)| (c + 1, d + w));
            (count, if degree > 1e-8 { degree.sqrt() } else { 0.0 })
        })
        .unzip();

    let mut indptr = vec![0usize; n + 1];
    for (p, &c) in counts.iter().enumerate() {
        indptr[p + 1] = indptr[p] + c;
    }
    let mut indices = vec![0u32; indptr[n]];
    let mut data = vec![T::zero(); indptr[n]];

    // disjoint output slices per row chunk, so the chunks write in parallel
    let mut parts = Vec::with_capacity(n.div_ceil(SPMV_ROW_CHUNK));
    let (mut rest_i, mut rest_d) = (&mut indices[..], &mut data[..]);
    for start in (0..n).step_by(SPMV_ROW_CHUNK) {
        let end = (start + SPMV_ROW_CHUNK).min(n);
        let len = indptr[end] - indptr[start];
        let (part_i, tail_i) = std::mem::take(&mut rest_i).split_at_mut(len);
        let (part_d, tail_d) = std::mem::take(&mut rest_d).split_at_mut(len);
        (rest_i, rest_d) = (tail_i, tail_d);
        parts.push((start..end, part_i, part_d));
    }
    parts.into_par_iter().for_each(|(rows, part_i, part_d)| {
        let mut at = 0;
        for p in rows {
            for (j, w) in kept(order[p]) {
                let q = position[j];
                let d = sqrt_degree[p] * sqrt_degree[q as usize];
                part_i[at] = q;
                part_d[at] = T::from_f64(if d > 0.0 { w / d } else { 0.0 }).unwrap();
                at += 1;
            }
        }
    });

    SpectralGraph {
        indptr,
        indices,
        data,
        sqrt_degree,
    }
}

/// Place a block of rows in BFS order back at the vertices they belong to
///
/// ### Params
///
/// * `flat` - Row-major `n x n_comp` coordinates, row `p` for `order[p]`
/// * `order` - Vertex of each row
/// * `n_comp` - Number of embedding dimensions
///
/// ### Returns
///
/// One vector per vertex, in vertex order.
fn unorder<T>(flat: &[T], order: &[usize], n_comp: usize) -> Vec<Vec<T>>
where
    T: ManifoldsFloat,
{
    let mut out = vec![Vec::new(); order.len()];
    for (row, &i) in flat.chunks_exact(n_comp).zip(order) {
        out[i] = row.to_vec();
    }
    out
}

/// Spectral embedding coordinates for one connected component
///
/// The leading eigenvectors of `D^(-1/2) A D^(-1/2)` restricted to the
/// component, the trivial top one skipped. See [`leading_eigenvectors`].
///
/// There are two random fallbacks. A component with `n <= n_comp + 1` vertices
/// is too small for the decomposition and is filled at random wholesale.
/// Beyond that, the solver can return fewer eigenvectors than were asked for,
/// in which case only the dimensions it did not supply are filled at random.
///
/// ### Params
///
/// * `graph` - Graph from [`reorder_spectral_graph`]
/// * `offset` - First row of the component
/// * `n` - Number of vertices in the component
/// * `n_comp` - Number of embedding dimensions
/// * `seed` - Random seed
///
/// ### Returns
///
/// Raw coordinates, row-major `n x n_comp`, in the graph's row order.
fn component_spectral_raw<T>(
    graph: &SpectralGraph<T>,
    offset: usize,
    n: usize,
    n_comp: usize,
    seed: u64,
) -> Result<Vec<T>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let mut embedding = vec![T::zero(); n * n_comp];

    if n <= n_comp + 1 {
        let mut rng = StdRng::seed_from_u64(seed);
        for v in embedding.iter_mut() {
            *v = T::from_f64(rng.random_range(-1.0..1.0)).unwrap();
        }
        return Ok(embedding);
    }

    let component = Component {
        indptr: &graph.indptr[offset..=offset + n],
        indices: &graph.indices,
        data: &graph.data,
        sqrt_degree: &graph.sqrt_degree[offset..offset + n],
        n,
        offset,
    };
    let vectors = leading_eigenvectors(&component, n_comp, seed)?;

    for comp_idx in 0..n_comp {
        if let Some(vector) = vectors.get(comp_idx) {
            for (i, &v) in vector.iter().enumerate() {
                embedding[i * n_comp + comp_idx] = T::from_f64(v).unwrap();
            }
        } else {
            let mut rng = StdRng::seed_from_u64(seed + comp_idx as u64);
            for i in 0..n {
                embedding[i * n_comp + comp_idx] =
                    T::from_f64(rng.random_range(-1.0..1.0)).unwrap();
            }
        }
    }

    Ok(embedding)
}

/// Spectral embedding coordinates of a connected COO graph
///
/// Used for the small dense affinity graph of the component meta-layout.
///
/// ### Params
///
/// * `graph` - Connected graph in COO format
/// * `n_comp` - Number of embedding dimensions
/// * `seed` - Random seed
///
/// ### Returns
///
/// Raw embedding coordinates, one vector per vertex
fn single_component_spectral_raw<T>(
    graph: &CoordinateList<T>,
    n_comp: usize,
    seed: u64,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let csr = spectral_graph_from_coo(graph)?;
    let comps = find_connected_components(&csr);
    let csr = reorder_spectral_graph(&csr, &comps);
    let flat = component_spectral_raw(&csr, 0, graph.n_samples, n_comp, seed)?;
    Ok(unorder(&flat, &comps.members.concat(), n_comp))
}

/// Initialise embedding for graphs with multiple connected components
///
/// Lays the component centroids out relative to each other via
/// [`component_meta_layout`], then embeds each component around its own
/// centroid: spectrally when it has at least `2 * n_comp` vertices, uniformly
/// at random otherwise. The result is centred and rescaled to `range` so it
/// matches the single-component path's contract.
///
/// ### Params
///
/// * `graph` - Graph from [`reorder_spectral_graph`]
/// * `comps` - Component decomposition it was reordered by
/// * `n_comp` - Number of embedding dimensions
/// * `seed` - Random seed
/// * `range` - Scaling range for embedding
/// * `data` - Optional `MatRef` to the data.
///
/// ### Returns
///
/// Initial embedding coordinates
fn multi_component_init<T>(
    graph: &SpectralGraph<T>,
    comps: &Components,
    n_comp: usize,
    seed: u64,
    range: T,
    data: Option<MatRef<T>>,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let n = comps.labels.len();
    let mut embedding = vec![vec![T::zero(); n_comp]; n];
    let mut rng = StdRng::seed_from_u64(seed);

    // Position component centroids relative to each other, unit max-abs.
    // Final scaling to `range` happens at the end.
    let meta = component_meta_layout(&comps.members, n_comp, data, seed)?;

    let mut offset = 0;
    for (label, component) in comps.members.iter().enumerate() {
        let start = offset;
        offset += component.len();
        let centroid = &meta[label];
        let data_range = meta_data_range(&meta, label);

        if component.len() < 2 * n_comp {
            // Too small for spectral: uniform random within data_range of centroid
            for &global in component {
                for d in 0..n_comp {
                    let u = T::from_f64(rng.random_range(-1.0..1.0)).unwrap();
                    embedding[global][d] = centroid[d] + u * data_range;
                }
            }
            continue;
        }

        // Spectral embedding within the component, expanded to data_range
        let sub =
            component_spectral_raw(graph, start, component.len(), n_comp, seed + label as u64)?;

        let max_abs = sub.iter().fold(T::zero(), |acc, &x| {
            let a = x.abs();
            if a > acc {
                a
            } else {
                acc
            }
        });
        let expansion = if max_abs > T::from_f64(1e-8).unwrap() {
            data_range / max_abs
        } else {
            T::one()
        };

        for (coords, &global) in sub.chunks_exact(n_comp).zip(component) {
            for d in 0..n_comp {
                embedding[global][d] = centroid[d] + coords[d] * expansion;
            }
        }
    }

    // Centre and scale to `range`, matching the single-component path's contract
    let n_t = T::from_usize(n).unwrap();
    for d in 0..n_comp {
        let mean = embedding.iter().map(|v| v[d]).sum::<T>() / n_t;
        for row in &mut embedding {
            row[d] -= mean;
        }
    }
    let max_abs = embedding
        .iter()
        .flat_map(|v| v.iter())
        .fold(T::zero(), |acc, &x| {
            let a = x.abs();
            if a > acc {
                a
            } else {
                acc
            }
        });
    if max_abs > T::from_f64(1e-8).unwrap() {
        let s = range / max_abs;
        for row in &mut embedding {
            for v in row {
                *v *= s;
            }
        }
    }

    Ok(embedding)
}

/// Compute centroid layout for connected components
///
/// Positions component centroids in embedding space, picking one of three
/// placements:
///
/// * At most `2 * n_comp` components, or no feature matrix: simplex placement.
/// * More than that, with a feature matrix: spectral embedding of the
///   inter-component affinity graph.
/// * More than [`SPECTRAL_META_MAX_COMPONENTS`], with a feature matrix: random
///   scatter, since the dense affinity graph the spectral path needs is no
///   longer affordable.
///
/// Normalises the result so the maximum absolute value is 1.
///
/// ### Params
///
/// * `components` - Vector of component vertex indices
/// * `n_comp` - Number of embedding dimensions
/// * `data` - Optional feature matrix; without it the simplex placement is the
///   only option, as both other paths need centroids in feature space
/// * `seed` - Random seed
///
/// ### Returns
///
/// Centroid coordinates, one vector per component, normalised to unit max-abs
fn component_meta_layout<T>(
    components: &[Vec<usize>],
    n_comp: usize,
    data: Option<MatRef<T>>,
    seed: u64,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let n_components = components.len();

    let mut meta = if n_components <= 2 * n_comp {
        component_simplex_meta(n_components, n_comp)
    } else {
        match data {
            Some(_) if n_components > SPECTRAL_META_MAX_COMPONENTS => {
                component_scatter_meta(n_components, n_comp, seed)
            }
            Some(d) => component_spectral_meta(components, n_comp, d, seed)?,
            None => component_simplex_meta(n_components, n_comp),
        }
    };

    let mut max_abs = meta
        .iter()
        .flat_map(|v| v.iter())
        .fold(T::zero(), |acc, &x| {
            let a = x.abs();
            if a > acc {
                a
            } else {
                acc
            }
        });

    // spectral meta can still degenerate; fall back rather than collapse.
    if max_abs <= T::from_f64(1e-8).unwrap() {
        meta = component_simplex_meta(n_components, n_comp);
        max_abs = meta
            .iter()
            .flat_map(|v| v.iter())
            .fold(T::zero(), |acc, &x| {
                let a = x.abs();
                if a > acc {
                    a
                } else {
                    acc
                }
            });
    }

    if max_abs > T::from_f64(1e-8).unwrap() {
        for row in &mut meta {
            for v in row {
                *v /= max_abs;
            }
        }
    }
    Ok(meta)
}

/// Place component centroids on a simplex
///
/// Assigns centroids by stacking rows of the identity matrix and their
/// negations, taking the first `n_components` rows. Used when the number of
/// components is at most `2 * n_comp`.
///
/// ### Params
///
/// * `n_components` - Number of connected components
/// * `n_comp` - Number of embedding dimensions
///
/// ### Returns
///
/// Centroid coordinates, one vector per component
fn component_simplex_meta<T>(n_components: usize, n_comp: usize) -> Vec<Vec<T>>
where
    T: ManifoldsFloat,
{
    let k = n_components.div_ceil(2);
    let mut meta = vec![vec![T::zero(); n_comp]; n_components];
    for label in 0..n_components {
        let (idx, sign) = if label < k {
            (label, T::one())
        } else {
            (label - k, -T::one())
        };
        if idx < n_comp {
            meta[label][idx] = sign;
        }
    }
    meta
}

/// Scatter component centroids pseudo-randomly over the unit cube
///
/// Fallback for when there are too many components to afford the dense
/// affinity graph `component_spectral_meta` needs. It carries no information
/// about how components relate, but it is `O(n_components * n_comp)` and,
/// unlike the simplex placement, gives every component its own position instead
/// of stacking all but the first `2 * n_comp` at the origin.
///
/// ### Params
///
/// * `n_components` - Number of connected components
/// * `n_comp` - Number of embedding dimensions
/// * `seed` - Random seed
///
/// ### Returns
///
/// Centroid coordinates, one vector per component
fn component_scatter_meta<T>(n_components: usize, n_comp: usize, seed: u64) -> Vec<Vec<T>>
where
    T: ManifoldsFloat,
{
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n_components)
        .map(|_| {
            (0..n_comp)
                .map(|_| T::from_f64(rng.random_range(-1.0..1.0)).unwrap())
                .collect()
        })
        .collect()
}

/// Place component centroids via spectral embedding of their affinity graph
///
/// Computes per-component centroids in feature space, builds a fully connected
/// affinity graph between them using `exp(-d^2)`, and embeds that graph
/// spectrally. Used when the number of components exceeds `2 * n_comp`.
///
/// ### Params
///
/// * `components` - Vector of component vertex indices
/// * `n_comp` - Number of embedding dimensions
/// * `data` - Feature matrix used to compute centroids
/// * `seed` - Random seed
///
/// ### Returns
///
/// Centroid coordinates, one vector per component
fn component_spectral_meta<T>(
    components: &[Vec<usize>],
    n_comp: usize,
    data: MatRef<T>,
    seed: u64,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let n_components = components.len();
    let n_features = data.ncols();

    let mut centroids = vec![vec![T::zero(); n_features]; n_components];
    for (l, comp) in components.iter().enumerate() {
        let inv = T::one() / T::from_usize(comp.len()).unwrap();
        for &i in comp {
            for f in 0..n_features {
                centroids[l][f] += data[(i, f)];
            }
        }
        for f in 0..n_features {
            centroids[l][f] *= inv;
        }
    }

    // squared distances between centroids, with the max for normalisation.
    // without normalising, exp(-d^2) on separated clusters underflows the
    // affinity to exactly zero and the whole meta-layout collapses
    // completely...
    let mut sq_dists = vec![vec![T::zero(); n_components]; n_components];
    let mut max_d2 = T::zero();
    for a in 0..n_components {
        for b in (a + 1)..n_components {
            let mut d2 = T::zero();
            for f in 0..n_features {
                let diff = centroids[a][f] - centroids[b][f];
                d2 += diff * diff;
            }
            sq_dists[a][b] = d2;
            sq_dists[b][a] = d2;
            if d2 > max_d2 {
                max_d2 = d2;
            }
        }
    }
    let scale = if max_d2 > T::from_f64(1e-12).unwrap() {
        T::one() / max_d2
    } else {
        T::one()
    };

    let mut row_indices = Vec::new();
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    for a in 0..n_components {
        for b in 0..n_components {
            if a == b {
                continue;
            }
            let aff = T::from_f64((-(sq_dists[a][b] * scale).to_f64().unwrap()).exp()).unwrap();
            row_indices.push(a);
            col_indices.push(b);
            values.push(aff);
        }
    }

    let affinity = CoordinateList {
        row_indices,
        col_indices,
        values,
        n_samples: n_components,
    };
    single_component_spectral_raw(&affinity, n_comp, seed)
}

/// Compute the spread radius for a component centroid
///
/// Returns half the maximum distance from the given centroid to any other
/// centroid. Used to scale per-component embeddings so they do not overlap.
///
/// ### Params
///
/// * `meta` - Centroid coordinates, one vector per component
/// * `label` - Index of the component whose radius is computed
///
/// ### Returns
///
/// Half the maximum distance to any other centroid
fn meta_data_range<T>(meta: &[Vec<T>], label: usize) -> T
where
    T: ManifoldsFloat,
{
    let mut max_d = T::zero();
    for other in 0..meta.len() {
        let mut d2 = T::zero();
        for d in 0..meta[label].len() {
            let diff = meta[label][d] - meta[other][d];
            d2 += diff * diff;
        }
        let dist = d2.sqrt();
        if dist > max_d {
            max_d = dist;
        }
    }
    max_d / T::from_f64(2.0).unwrap()
}

/// Finalise spectral embedding by centring, scaling and adding noise
///
/// Post-processes raw eigenvector coordinates by centring each dimension,
/// scaling to the specified range, and adding small Gaussian noise for
/// numerical stability.
///
/// ### Params
///
/// * `embedding` - Raw embedding coordinates
/// * `n_comp` - Number of dimensions
/// * `range` - Target range for scaling
/// * `seed` - Random seed for noise
///
/// ### Returns
///
/// Finalised embedding coordinates
fn finalise_spectral_embedding<T>(
    mut embedding: Vec<Vec<T>>,
    n_comp: usize,
    range: T,
    seed: u64,
) -> Vec<Vec<T>>
where
    T: ManifoldsFloat,
{
    let n = embedding.len();
    let n_t = T::from_usize(n).unwrap();

    // Centre each component
    for comp in 0..n_comp {
        let mean: T = embedding.iter().map(|v| v[comp]).sum::<T>() / n_t;

        for i in 0..n {
            embedding[i][comp] -= mean;
        }
    }

    // Scale so max absolute value is range
    let max_abs: T = embedding
        .iter()
        .flat_map(|v| v.iter())
        .fold(T::zero(), |acc, &x| {
            let abs_x = x.abs();
            if abs_x > acc {
                abs_x
            } else {
                acc
            }
        });

    if max_abs > T::from_f64(1e-8).unwrap() {
        let scale = range / max_abs;
        for row in &mut embedding {
            for val in row {
                *val *= scale;
            }
        }
    }

    // Add small noise for numerical stability
    let mut rng = StdRng::seed_from_u64(seed + 9999);
    let noise_std = T::from_f64(1e-4).unwrap();

    for row in &mut embedding {
        for val in row {
            let noise = T::from_f64(rng.sample::<f64, _>(StandardNormal)).unwrap() * noise_std;
            *val += noise;
        }
    }

    embedding
}

//////////////////////////
// Main spectral layout //
//////////////////////////

/// Compute spectral layout initialisation for graph
///
/// Uses the leading eigenvectors of the normalised adjacency
/// `D^(-1/2) A D^(-1/2)` (the trivial top one skipped) as embedding
/// coordinates. Handles disconnected graphs by placing components separately
/// and performing spectral embedding within each component.
///
/// The eigensolver needs a symmetric operator, so a directed graph, such as a
/// raw kNN graph or UMAP's with `mix_weight` below 1, is replaced by `A + A^T`.
///
/// Peak memory beyond the caller's graph is two CSR copies of the edges (`u32`
/// columns, weights in `T`) while the graph is reordered, then one, plus three
/// `f32` blocks of `n` rows, 8 columns wide for up to four dimensions.
///
/// ### Params
///
/// * `graph` - Weighted graph in COO format
/// * `n_comp` - Number of embedding dimensions
/// * `seed` - Random seed for reproducibility
/// * `range` - Optional scaling range (defaults to [`SPECTRAL_RANGE`])
/// * `data` - Optional feature matrix, used only on the disconnected path to
///   place component centroids relative to each other. Without it that
///   placement falls back to a simplex
///
/// ### Returns
///
/// Initial embedding coordinates for each vertex
pub fn spectral_layout<T>(
    graph: &CoordinateList<T>,
    n_comp: usize,
    seed: u64,
    range: Option<T>,
    data: Option<MatRef<T>>,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let range = range.unwrap_or(T::from_f64(SPECTRAL_RANGE).unwrap());
    let mut csr = spectral_graph_from_coo(graph)?;
    if !looks_symmetric(&csr) {
        csr = spectral_graph_from_coo(&add_reverse_edges(graph))?;
    }
    let comps = find_connected_components(&csr);
    let ordered = reorder_spectral_graph(&csr, &comps);
    drop(csr);
    let csr = ordered;

    if comps.members.len() > 1 {
        return multi_component_init(&csr, &comps, n_comp, seed, range, data);
    }

    let flat = component_spectral_raw(&csr, 0, graph.n_samples, n_comp, seed)?;
    drop(csr);
    let raw = unorder(&flat, &comps.members[0], n_comp);
    Ok(finalise_spectral_embedding(raw, n_comp, range, seed))
}

////////////
// Random //
////////////

/// Random initialisation fallback
///
/// Provides random uniform initialisation matching Python UMAP behaviour.
/// Uses a uniform distribution, NOT Gaussian near origin.
///
/// ### Params
///
/// * `n_samples` - Number of samples to initialise
/// * `n_comp` - Dimensionality of the embedding
/// * `seed` - Random seed
/// * `range` - Half-width of the distribution. Defaults to [`RANDOM_RANGE`].
///
/// ### Returns
///
/// Random embedding coordinates uniformly distributed in [-`range`, `range`]
pub fn random_layout<T>(n_samples: usize, n_comp: usize, seed: u64, range: Option<T>) -> Vec<Vec<T>>
where
    T: ManifoldsFloat,
{
    let range = range
        .unwrap_or(T::from_f64(RANDOM_RANGE).unwrap())
        .to_f64()
        .unwrap();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut embedding = vec![vec![T::zero(); n_comp]; n_samples];

    // Use uniform distribution [-10, 10] like Python UMAP, not Gaussian
    for i in 0..n_samples {
        for j in 0..n_comp {
            embedding[i][j] = T::from_f64(rng.random_range(-range..range)).unwrap();
        }
    }

    embedding
}

///////////
// NCVis //
///////////

/// Number of neighbour-sum passes in the NCVis initialisation. The original's
/// default `n_init_epochs`.
pub const NCVIS_INIT_ITER: usize = 20;

/// Centre every column of a row-major layout and scale it to unit standard
/// deviation (population, as in NCVis). A constant column is only centred.
///
/// Moments accumulate sequentially in `f64`, so the result does not depend on
/// the Rayon pool size.
///
/// ### Params
///
/// * `data` - Row-major layout, `n * n_dim` long, modified in place
/// * `n_dim` - Number of columns
fn standardise_columns<T>(data: &mut [T], n_dim: usize)
where
    T: ManifoldsFloat,
{
    let n = (data.len() / n_dim) as f64;
    let mut mean = vec![0.0f64; n_dim];
    for row in data.chunks_exact(n_dim) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v.to_f64().unwrap();
        }
    }
    mean.iter_mut().for_each(|m| *m /= n);

    let mut var = vec![0.0f64; n_dim];
    for row in data.chunks_exact(n_dim) {
        for ((s, v), m) in var.iter_mut().zip(row).zip(&mean) {
            let delta = v.to_f64().unwrap() - m;
            *s += delta * delta;
        }
    }
    let inv_sd: Vec<f64> = var
        .iter()
        .map(|&s| {
            let sd = (s / n).sqrt();
            if sd > 0.0 {
                1.0 / sd
            } else {
                1.0
            }
        })
        .collect();

    data.par_chunks_mut(n_dim).for_each(|row| {
        for ((v, m), f) in row.iter_mut().zip(&mean).zip(&inv_sd) {
            *v = T::from_f64((v.to_f64().unwrap() - m) * f).unwrap();
        }
    });
}

/// Original NCVis initialisation: uniform `[0, 1)` noise smoothed over the
/// graph.
///
/// Each pass replaces every point by the sum of its neighbours and then
/// standardises every axis. The original also multiplies by `1 / k`, which the
/// standardisation cancels, so it is left out. Each pass gathers per row, so it
/// runs in parallel without atomics and is deterministic for a seed.
///
/// ### Params
///
/// * `graph` - Symmetrised, unweighted kNN graph without self loops
/// * `n_dim` - Dimensionality of the embedding
/// * `n_iter` - Number of passes, [`NCVIS_INIT_ITER`] in the original
/// * `seed` - Random seed for the uniform start
///
/// ### Returns
///
/// Layout `[n_samples][n_dim]`. After at least one pass every axis has mean 0
/// and standard deviation 1.
///
/// ### References
///
/// Artemenkov & Panov, WWW, 2020
pub fn ncvis_layout<T>(graph: &NcvisGraph, n_dim: usize, n_iter: usize, seed: u64) -> Vec<Vec<T>>
where
    T: ManifoldsFloat,
{
    let n = graph.offsets.len() - 1;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cur: Vec<T> = (0..n * n_dim)
        .map(|_| T::from_f64(rng.random::<f64>()).unwrap())
        .collect();
    let mut next = vec![T::zero(); n * n_dim];

    for _ in 0..n_iter {
        next.par_chunks_mut(n_dim).enumerate().for_each(|(i, row)| {
            row.fill(T::zero());
            for &j in &graph.targets[graph.offsets[i]..graph.offsets[i + 1]] {
                let j = j as usize;
                for (r, &s) in row.iter_mut().zip(&cur[j * n_dim..(j + 1) * n_dim]) {
                    *r += s;
                }
            }
        });
        standardise_columns(&mut next, n_dim);
        std::mem::swap(&mut cur, &mut next);
    }

    cur.chunks_exact(n_dim).map(|row| row.to_vec()).collect()
}

/////////
// PCA //
/////////

/// Unscaled PCA scores (`U * S`) of the centred data.
///
/// Component ratios are preserved, which is what a global reference embedding
/// (DREAMS) needs; [`pca_layout`] rescales each component on top of this.
///
/// Centring and the SVD always run in `f64`, whatever `T` is: the `f32` SVD
/// returns garbage at large sample counts, collapsing the scores onto a few
/// rows.
///
/// ### Params
///
/// * `data` - Input data matrix (samples × features)
/// * `n_comp` - Number of principal components
/// * `randomised` - Whether to use randomised SVD
/// * `seed` - Random seed
///
/// ### Returns
///
/// PC scores as `[n_samples][n_comp]`, centred. `PcaTooManyComponents` with
/// fewer than two samples, or fewer samples or features than components.
pub fn pca_scores<T>(
    data: MatRef<T>,
    n_comp: usize,
    randomised: bool,
    seed: u64,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let (n_samples, n_features) = (data.nrows(), data.ncols());
    if n_samples < 2 || n_comp > n_samples.min(n_features) {
        return Err(ManifoldsError::PcaTooManyComponents {
            n_comp,
            n_samples,
            n_features,
        });
    }

    // Centre the data
    let mut centred =
        Mat::<f64>::from_fn(n_samples, n_features, |i, j| data[(i, j)].to_f64().unwrap());
    for j in 0..n_features {
        let mean = centred.col(j).iter().sum::<f64>() / n_samples as f64;
        for i in 0..n_samples {
            centred[(i, j)] -= mean;
        }
    }

    // Compute SVD
    let svd_result = if randomised {
        randomised_svd(centred.as_ref(), n_comp, seed as usize, None, None)?
    } else {
        let svd = centred
            .thin_svd()
            .map_err(|_| ManifoldsError::FaerSvdError)?;
        clear_upper_vector_state(faer::get_global_parallelism());
        RandomSvdResults {
            u: svd.U().cloned(),
            v: svd.V().cloned(),
            s: svd.S().column_vector().iter().copied().collect(),
        }
    };

    // PC scores = U * S
    Ok((0..n_samples)
        .map(|i| {
            (0..n_comp)
                .map(|c| T::from_f64(svd_result.u[(i, c)] * svd_result.s[c]).unwrap())
                .collect()
        })
        .collect())
}

/// PCA-based embedding initialisation
///
/// Scales each PC score column independently to a standard deviation of
/// `range` (default `PCA_RANGE`).
///
/// ### Params
///
/// * `data` - Input data matrix (samples × features)
/// * `n_comp` - Number of principal components
/// * `randomised` - Whether to use randomised SVD
/// * `range` - Target standard deviation per component
/// * `seed` - Random seed
///
/// ### Returns
///
/// PCA-based embedding coordinates
pub fn pca_layout<T>(
    data: MatRef<T>,
    n_comp: usize,
    randomised: bool,
    range: Option<T>,
    seed: u64,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
{
    let target_std = range.unwrap_or(T::from_f64(PCA_RANGE).unwrap());
    let mut embedding = pca_scores(data, n_comp, randomised, seed)?;
    let n_samples = embedding.len();

    for comp in 0..n_comp {
        // Compute mean and standard deviation
        let mean = embedding.iter().map(|r| r[comp]).sum::<T>() / T::from(n_samples).unwrap();
        let variance = embedding
            .iter()
            .map(|r| (r[comp] - mean) * (r[comp] - mean))
            .sum::<T>()
            / T::from(n_samples).unwrap();
        let current_std = variance.sqrt();

        // Scale to target std_dev
        let scale_factor = if current_std > T::from_f64(1e-8).unwrap() {
            target_std / current_std
        } else {
            T::one()
        };

        // Apply scaling and centre
        for row in embedding.iter_mut() {
            row[comp] = (row[comp] - mean) * scale_factor;
        }
    }

    Ok(embedding)
}

//////////
// Main //
//////////

/// Initialise embedding coordinates using specified method
///
/// ### Params
///
/// * `init_method` - Initialisation strategy to use
/// * `n_comp` - Target embedding dimensionality (typically 2-3)
/// * `seed` - Random seed for reproducibility
/// * `graph` - Fuzzy simplicial set graph (required for spectral init)
/// * `data` - Original input data. PCA projects it, random reads its sample count
///   and spectral uses it for the meta-layout of disconnected components.
///
/// ### Returns
///
/// Initial embedding coordinates as `Vec<Vec<T>>` where outer vector is samples
/// and inner vector is components
///
/// ### Notes
///
/// * **Spectral**: Uses graph Laplacian eigenvectors, scaled to `range`,
///   [`SPECTRAL_RANGE`] by default
/// * **PCA**: Projects onto principal components, each scaled to a standard
///   deviation of `range`, [`PCA_RANGE`] by default
/// * **Random**: Uniform random values in [-`range`, `range`], [`RANDOM_RANGE`] by
///   default
/// * **Recursive**: not handled here, returns
///   [`ManifoldsError::UnsupportedCombination`]; UMAP calls
///   [`crate::data::recursive_init::recursive_layout`] directly
pub fn initialise_embedding<T>(
    init_method: &EmbdInit<T>,
    n_comp: usize,
    seed: u64,
    graph: &CoordinateList<T>,
    data: MatRef<T>,
) -> Result<Vec<Vec<T>>, ManifoldsError>
where
    T: ManifoldsFloat,
    StandardNormal: Distribution<T>,
{
    match init_method {
        EmbdInit::SpectralInit { range } => {
            spectral_layout(graph, n_comp, seed, *range, Some(data))
        }
        EmbdInit::RandomInit { range } => {
            let n_samples = data.nrows();
            Ok(random_layout(n_samples, n_comp, seed, *range))
        }
        EmbdInit::PcaInit { randomised, range } => {
            Ok(pca_layout(data, n_comp, *randomised, *range, seed)?)
        }
        EmbdInit::RecursiveInit { .. } => Err(ManifoldsError::UnsupportedCombination {
            feature: "the \"recursive\" initialisation",
            context: "this method (UMAP only)",
        }),
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod test_init {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_parse_initialisation() {
        // spectral
        assert!(matches!(
            parse_initialisation::<f32>("spectral", false, None),
            Some(EmbdInit::SpectralInit { range: None })
        ));
        assert!(matches!(
            parse_initialisation::<f32>("SPECTRAL", false, None),
            Some(EmbdInit::SpectralInit { range: None })
        ));
        assert!(matches!(
            parse_initialisation::<f32>("spectral", false, Some(0.01)),
            Some(EmbdInit::SpectralInit { range: Some(0.01) })
        ));
        // random
        assert!(matches!(
            parse_initialisation::<f32>("random", false, None),
            Some(EmbdInit::RandomInit { range: None })
        ));
        assert!(matches!(
            parse_initialisation::<f32>("random", false, Some(0.01)),
            Some(EmbdInit::RandomInit { range: Some(0.01) })
        ));
        //
        assert!(matches!(
            parse_initialisation::<f32>("pca", false, None),
            Some(EmbdInit::PcaInit {
                randomised: false,
                range: None
            })
        ));
        assert!(matches!(
            parse_initialisation::<f32>("pca", true, None),
            Some(EmbdInit::PcaInit {
                randomised: true,
                range: None
            })
        ));
        assert!(matches!(
            parse_initialisation::<f32>("pca", false, Some(0.01)),
            Some(EmbdInit::PcaInit {
                randomised: false,
                range: Some(0.01)
            })
        ));
        // error
        assert!(matches!(
            parse_initialisation::<f32>("recursive", false, None),
            Some(EmbdInit::RecursiveInit { range: None })
        ));
        assert!(parse_initialisation::<f32>("invalid", false, None).is_none());
    }

    #[test]
    fn test_reorder_spectral_graph_ignores_self_loops() {
        // 0 <-> 1 plus a self-loop on 0
        let graph = CoordinateList {
            row_indices: vec![0, 0, 1],
            col_indices: vec![0, 1, 0],
            values: vec![2.0, 1.0, 1.0],
            n_samples: 2,
        };

        let csr = spectral_graph_from_coo(&graph).unwrap();
        let comps = find_connected_components(&csr);
        let csr = reorder_spectral_graph(&csr, &comps);

        assert_eq!(comps.members.len(), 1);
        assert_eq!(csr.indptr, vec![0, 1, 2]);
        assert_eq!(csr.indices, vec![1, 0]);
        assert_relative_eq!(csr.sqrt_degree[0], 1.0);
        assert_relative_eq!(csr.sqrt_degree[1], 1.0);
    }

    #[test]
    fn test_reorder_spectral_graph_isolated_and_cross_edges() {
        // directed: BFS from 0 claims 2, so 1 -> 0 points into an already
        // labelled component and is dropped; 3 is isolated
        let graph = CoordinateList {
            row_indices: vec![0, 1],
            col_indices: vec![2, 0],
            values: vec![1.0, 1.0],
            n_samples: 4,
        };

        let csr = spectral_graph_from_coo(&graph).unwrap();
        let comps = find_connected_components(&csr);
        let csr = reorder_spectral_graph(&csr, &comps);

        // rows reordered to [0, 2, 1, 3]
        assert_eq!(comps.members, vec![vec![0, 2], vec![1], vec![3]]);
        assert_eq!(csr.indptr, vec![0, 1, 1, 1, 1]);
        assert_eq!(csr.indices, vec![1]);
        assert_eq!(csr.sqrt_degree[2], 0.0);
        assert_eq!(csr.sqrt_degree[3], 0.0);
    }

    #[test]
    fn test_spectral_layout_basic() {
        // Create a simple connected graph
        let graph = CoordinateList {
            row_indices: vec![0, 0, 1, 1, 2, 2],
            col_indices: vec![1, 2, 0, 2, 0, 1],
            values: vec![1.0, 0.5, 1.0, 1.0, 0.5, 1.0],
            n_samples: 3,
        };

        let embedding = spectral_layout(&graph, 2, 42, None, None).unwrap();

        assert_eq!(embedding.len(), 3); // 3 vertices
        assert_eq!(embedding[0].len(), 2); // 2 dimensions

        // Check that values are approximately in [-10, 10] range (allowing for noise)
        for point in &embedding {
            for &coord in point {
                assert!((-10.01..=10.01).contains(&coord));
            }
        }

        // Check that embedding is centred (mean ≈ 0, allowing for noise)
        for dim in 0..2 {
            let mean: f64 = embedding.iter().map(|p| p[dim]).sum::<f64>() / 3.0;
            assert_relative_eq!(mean, 0.0, epsilon = 0.01);
        }
    }

    #[test]
    fn test_spectral_layout_range_bound() {
        // Create a simple connected graph
        let graph = CoordinateList {
            row_indices: vec![0, 0, 1, 1, 2, 2],
            col_indices: vec![1, 2, 0, 2, 0, 1],
            values: vec![1.0, 0.5, 1.0, 1.0, 0.5, 1.0],
            n_samples: 3,
        };

        let embedding = spectral_layout(&graph, 2, 42, Some(1.0), None).unwrap();

        assert_eq!(embedding.len(), 3); // 3 vertices
        assert_eq!(embedding[0].len(), 2); // 2 dimensions

        // Check that values are approximately in [-10, 10] range (allowing for noise)
        for point in &embedding {
            for &coord in point {
                assert!((-1.01..=1.01).contains(&coord));
            }
        }

        // Check that embedding is centred (mean ≈ 0, allowing for noise)
        for dim in 0..2 {
            let mean: f64 = embedding.iter().map(|p| p[dim]).sum::<f64>() / 3.0;
            assert_relative_eq!(mean, 0.0, epsilon = 0.01);
        }
    }

    // NOTE: n = 3 with n_comp = 2 trips the `n <= n_comp + 1` guard in
    // `single_component_spectral_raw`, so this covers the random fallback, NOT
    // Lanczos. Real Lanczos determinism lives in `tests/spectral_bench.rs`.
    #[test]
    fn test_spectral_layout_reproducibility() {
        let graph = CoordinateList {
            row_indices: vec![0, 1, 2],
            col_indices: vec![1, 2, 0],
            values: vec![1.0, 1.0, 1.0],
            n_samples: 3,
        };

        let embd1 = spectral_layout(&graph, 2, 42, None, None).unwrap();
        let embd2 = spectral_layout(&graph, 2, 42, None, None).unwrap();

        assert_eq!(embd1, embd2);
    }

    #[test]
    fn test_spectral_layout_higher_dimensions() {
        let graph = CoordinateList {
            row_indices: vec![0, 1, 2, 3],
            col_indices: vec![1, 2, 3, 0],
            values: vec![1.0; 4],
            n_samples: 4,
        };

        let embedding = spectral_layout(&graph, 3, 42, None, None).unwrap();

        assert_eq!(embedding.len(), 4);
        assert_eq!(embedding[0].len(), 3);
    }

    #[test]
    fn test_spectral_layout_disconnected() {
        // Two disjoint edges: {0,1} and {2,3}
        let graph = CoordinateList {
            row_indices: vec![0, 1, 2, 3],
            col_indices: vec![1, 0, 3, 2],
            values: vec![1.0, 1.0, 1.0, 1.0],
            n_samples: 4,
        };

        // No data: forces the simplex meta-layout path
        let embedding = spectral_layout::<f64>(&graph, 2, 42, None, None).unwrap();

        assert_eq!(embedding.len(), 4);
        assert_eq!(embedding[0].len(), 2);

        // Centred and within range
        for dim in 0..2 {
            let mean: f64 = embedding.iter().map(|p| p[dim]).sum::<f64>() / 4.0;
            assert_relative_eq!(mean, 0.0, epsilon = 0.01);
        }
        for point in &embedding {
            for &coord in point {
                assert!((-10.01..=10.01).contains(&coord));
            }
        }
    }

    // NOTE: both components have 2 < 2 * n_comp vertices, so this covers the
    // random placement branch of `multi_component_init`, NOT Lanczos. Real
    // multi-component determinism lives in `tests/spectral_bench.rs`.
    #[test]
    fn test_spectral_layout_disconnected_reproducibility() {
        let graph = CoordinateList {
            row_indices: vec![0, 1, 2, 3],
            col_indices: vec![1, 0, 3, 2],
            values: vec![1.0, 1.0, 1.0, 1.0],
            n_samples: 4,
        };

        let embd1 = spectral_layout::<f64>(&graph, 2, 42, None, None).unwrap();
        let embd2 = spectral_layout::<f64>(&graph, 2, 42, None, None).unwrap();

        assert_eq!(embd1, embd2);
    }

    #[test]
    fn test_random_layout_basic() {
        let embedding = random_layout::<f64>(10, 2, 42, None);

        assert_eq!(embedding.len(), 10);
        assert_eq!(embedding[0].len(), 2);

        // Check range [-10, 10]
        for point in &embedding {
            for &coord in point {
                assert!((-10.01..=10.01).contains(&coord));
            }
        }
    }

    #[test]
    fn test_random_layout_basic_rangebound() {
        let embedding = random_layout::<f64>(10, 2, 42, Some(1.0));

        assert_eq!(embedding.len(), 10);
        assert_eq!(embedding[0].len(), 2);

        // Check range [-10, 10]
        for point in &embedding {
            for &coord in point {
                assert!((-1.01..=1.01).contains(&coord));
            }
        }
    }

    #[test]
    fn test_random_layout_reproducibility() {
        let embd1 = random_layout::<f64>(10, 2, 42, None);
        let embd2 = random_layout::<f64>(10, 2, 42, None);

        assert_eq!(embd1, embd2);
    }

    #[test]
    fn test_random_layout_different_seeds() {
        let embd1 = random_layout::<f64>(10, 2, 42, None);
        let embd2 = random_layout::<f64>(10, 2, 999, None);

        assert_ne!(embd1, embd2);
    }

    #[test]
    fn test_random_layout_dimensions() {
        let embedding = random_layout::<f32>(5, 3, 42, None);

        assert_eq!(embedding.len(), 5);
        assert_eq!(embedding[0].len(), 3);
    }

    #[test]
    fn test_spectral_layout_single_vertex() {
        let graph: CoordinateList<f32> = CoordinateList {
            row_indices: vec![],
            col_indices: vec![],
            values: vec![],
            n_samples: 1,
        };

        let embedding = spectral_layout(&graph, 2, 42, None, None).unwrap();

        assert_eq!(embedding.len(), 1);
        assert_eq!(embedding[0].len(), 2);
    }

    #[test]
    fn test_pca_layout_basic() {
        // Data with variance in multiple dimensions
        let data = faer::mat![
            [1.0, 2.0, 1.0],
            [2.0, 3.0, 2.0],
            [3.0, 4.0, 1.5],
            [4.0, 5.0, 2.5],
            [5.0, 6.0, 2.0],
        ];
        let embedding = pca_layout(data.as_ref(), 2, false, None, 42).unwrap();
        assert_eq!(embedding.len(), 5);
        assert_eq!(embedding[0].len(), 2);

        // Check mean is approximately zero
        for dim in 0..2 {
            let mean: f64 = embedding.iter().map(|p| p[dim]).sum::<f64>() / 5.0;
            assert_relative_eq!(mean, 0.0, epsilon = 1e-6);
        }

        // Check at least first component has std approximately PCA_RANGE
        let mean_0: f64 = embedding.iter().map(|p| p[0]).sum::<f64>() / 5.0;
        let variance_0: f64 = embedding
            .iter()
            .map(|p| (p[0] - mean_0).powi(2))
            .sum::<f64>()
            / 5.0;
        let std_0 = variance_0.sqrt();
        assert_relative_eq!(std_0, PCA_RANGE, epsilon = 1e-4);
    }

    #[test]
    fn test_pca_layout_custom_range() {
        let data = faer::mat![
            [1.0, 2.0, 1.0],
            [2.0, 3.0, 2.0],
            [3.0, 4.0, 1.5],
            [4.0, 5.0, 2.5],
            [5.0, 6.0, 2.0],
        ];
        let custom_range = 1.0;
        let embedding = pca_layout(data.as_ref(), 2, false, Some(custom_range), 42).unwrap();
        assert_eq!(embedding.len(), 5);
        assert_eq!(embedding[0].len(), 2);

        let mean_0: f64 = embedding.iter().map(|p| p[0]).sum::<f64>() / 5.0;
        let variance_0: f64 = embedding
            .iter()
            .map(|p| (p[0] - mean_0).powi(2))
            .sum::<f64>()
            / 5.0;
        let std_0 = variance_0.sqrt();
        assert_relative_eq!(std_0, custom_range, epsilon = 1e-4);
    }

    #[test]
    fn test_pca_layout_reproducibility() {
        let data = faer::mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0],];

        let embd1 = pca_layout(data.as_ref(), 2, false, None, 42).unwrap();
        let embd2 = pca_layout(data.as_ref(), 2, false, None, 42).unwrap();

        assert_eq!(embd1, embd2);
    }

    #[test]
    fn test_pca_layout_randomised() {
        let data = faer::mat![
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ];

        let embd_standard = pca_layout(data.as_ref(), 2, false, None, 42).unwrap();
        let embd_randomised = pca_layout(data.as_ref(), 2, true, None, 42).unwrap();

        assert_eq!(embd_standard.len(), 3);
        assert_eq!(embd_randomised.len(), 3);
    }

    #[test]
    fn test_initialise_embedding_spectral() {
        let graph = CoordinateList {
            row_indices: vec![0, 1],
            col_indices: vec![1, 0],
            values: vec![1.0, 1.0],
            n_samples: 2,
        };
        let data = faer::mat![[1.0, 2.0], [3.0, 4.0],];

        let embedding = initialise_embedding(
            &EmbdInit::SpectralInit { range: None },
            2,
            42,
            &graph,
            data.as_ref(),
        )
        .unwrap();

        assert_eq!(embedding.len(), 2);
        assert_eq!(embedding[0].len(), 2);
    }

    #[test]
    fn test_initialise_embedding_spectral_disconnected() {
        // Two disjoint edges, exercised through the full dispatch so the data
        // matrix is forwarded into the multi-component path
        let graph = CoordinateList {
            row_indices: vec![0, 1, 2, 3],
            col_indices: vec![1, 0, 3, 2],
            values: vec![1.0, 1.0, 1.0, 1.0],
            n_samples: 4,
        };
        let data = faer::mat![[1.0, 2.0], [1.5, 2.5], [8.0, 9.0], [8.5, 9.5],];

        let embedding = initialise_embedding(
            &EmbdInit::SpectralInit { range: None },
            2,
            42,
            &graph,
            data.as_ref(),
        )
        .unwrap();

        assert_eq!(embedding.len(), 4);
        assert_eq!(embedding[0].len(), 2);
    }

    #[test]
    fn test_initialise_embedding_random() {
        let graph = CoordinateList {
            row_indices: vec![],
            col_indices: vec![],
            values: vec![],
            n_samples: 3,
        };
        let data = faer::mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0],];

        let embedding = initialise_embedding(
            &EmbdInit::RandomInit { range: None },
            2,
            42,
            &graph,
            data.as_ref(),
        )
        .unwrap();

        assert_eq!(embedding.len(), 3);
        assert_eq!(embedding[0].len(), 2);
    }

    #[test]
    fn test_initialise_embedding_pca() {
        let graph = CoordinateList {
            row_indices: vec![],
            col_indices: vec![],
            values: vec![],
            n_samples: 3,
        };
        let data = faer::mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0],];

        let embedding = initialise_embedding(
            &EmbdInit::PcaInit {
                randomised: false,
                range: None,
            },
            2,
            42,
            &graph,
            data.as_ref(),
        )
        .unwrap();

        assert_eq!(embedding.len(), 3);
        assert_eq!(embedding[0].len(), 2);
    }

    #[test]
    fn test_spectral_layout_disconnected_within_component_spectral() {
        // Two disjoint 5-cycles: {0,1,2,3,4} and {5,6,7,8,9}. Each component is
        // large enough (5 >= 2 * n_comp) to take the within-component spectral
        // branch rather than random placement.
        let graph = CoordinateList {
            row_indices: vec![
                0, 1, 1, 2, 2, 3, 3, 4, 4, 0, // first cycle
                5, 6, 6, 7, 7, 8, 8, 9, 9, 5, // second cycle
            ],
            col_indices: vec![
                1, 0, 2, 1, 3, 2, 4, 3, 0, 4, // first cycle
                6, 5, 7, 6, 8, 7, 9, 8, 5, 9, // second cycle
            ],
            values: vec![1.0; 20],
            n_samples: 10,
        };

        let embedding = spectral_layout::<f64>(&graph, 2, 42, None, None).unwrap();

        assert_eq!(embedding.len(), 10);
        assert_eq!(embedding[0].len(), 2);

        // Centred and within range
        for dim in 0..2 {
            let mean: f64 = embedding.iter().map(|p| p[dim]).sum::<f64>() / 10.0;
            assert_relative_eq!(mean, 0.0, epsilon = 0.01);
        }
        for point in &embedding {
            for &coord in point {
                assert!((-10.01..=10.01).contains(&coord));
            }
        }

        // The two components should occupy separable regions: the spread of
        // component-1 centroids vs component-2 centroids should be non-trivial
        let c1: Vec<f64> = (0..5).map(|i| embedding[i][0]).collect();
        let c2: Vec<f64> = (5..10).map(|i| embedding[i][0]).collect();
        let mean1: f64 = c1.iter().sum::<f64>() / 5.0;
        let mean2: f64 = c2.iter().sum::<f64>() / 5.0;
        assert!((mean1 - mean2).abs() > 1e-3);
    }

    #[test]
    fn test_pca_scores_rejects_too_many_components() {
        for (n, p) in [(1, 5), (50, 1)] {
            let data = Mat::<f64>::from_fn(n, p, |i, j| ((i * 7 + j * 3) % 11) as f64);
            for randomised in [false, true] {
                assert!(matches!(
                    pca_scores(data.as_ref(), 2, randomised, 42),
                    Err(ManifoldsError::PcaTooManyComponents { n_comp: 2, .. })
                ));
            }
        }
    }

    #[test]
    fn test_ncvis_layout_standardised_and_reproducible() {
        use crate::training::ncvis_optimiser::symmetrise_knn;

        // ring of 50 points, two neighbours each side
        let n = 50;
        let knn: Vec<Vec<usize>> = (0..n)
            .map(|i| vec![(i + 1) % n, (i + 2) % n, (i + n - 1) % n, (i + n - 2) % n])
            .collect();
        let graph = symmetrise_knn(&knn).unwrap();

        let a = ncvis_layout::<f64>(&graph, 2, NCVIS_INIT_ITER, 42);
        let b = ncvis_layout::<f64>(&graph, 2, NCVIS_INIT_ITER, 42);
        let c = ncvis_layout::<f64>(&graph, 2, NCVIS_INIT_ITER, 43);
        assert_eq!(a, b);
        assert_ne!(a, c);

        assert_eq!(a.len(), n);
        for dim in 0..2 {
            let mean = a.iter().map(|p| p[dim]).sum::<f64>() / n as f64;
            let var = a.iter().map(|p| (p[dim] - mean).powi(2)).sum::<f64>() / n as f64;
            assert_relative_eq!(mean, 0.0, epsilon = 1e-10);
            assert_relative_eq!(var, 1.0, epsilon = 1e-10);
        }
    }
}
