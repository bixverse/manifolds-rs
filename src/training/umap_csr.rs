//! Host-side pieces shared by the parallel CPU and device-resident UMAP Adam
//! optimisers (cubecl and MLX): the CSR layout of the graph, the gradient
//! constants, the stateless edge sampling and radial coefficient tables of
//! the pipelined CPU passes, the per-epoch Adam schedule, and CPU mirrors of
//! the kernels for the unit tests.

use rayon::prelude::*;

use crate::data::graph::row_slices_mut;
use crate::prelude::*;
use crate::training::umap_optimisers::UmapOptimParams;
#[cfg(all(test, any(feature = "gpu", mlx_available)))]
use crate::utils::density::DENS_EPS;
use crate::utils::prefetch::prefetch_read;

////////////
// Consts //
////////////

/// Symmetric clamp on the per-negative-sample repulsive gradient coefficient.
/// Prevents blow-up when a negative sample lands arbitrarily close to the
/// source point.
pub(crate) const GRAD_CLIP_VAL: f64 = 4.0;

/// Additive epsilon on the repulsive `dist_sq` to keep the denominator finite
/// when a negative sample coincides with the source point.
pub(crate) const GRAD_REP_EPS: f64 = 0.001;

/// Attractive gradients are skipped when the pairwise `dist_sq` falls below
/// this threshold, avoiding a division by zero when two endpoints have
/// collapsed onto each other.
pub(crate) const GRAD_DIST_SQ_THRESHOLD: f64 = 1e-8;

///////////////////
// Host-side CSR //
///////////////////

/// Host-side CSR representation of the symmetrised UMAP graph, ready to be
/// uploaded to the device (cubecl or MLX). Each undirected edge `(i, j, w)`
/// appears twice in the CSR arrays, once under node `i` and once under node
/// `j`. [`UmapCsrGraph::from_graph`] gives both entries one edge index, the
/// entry-row build gives each its own.
pub struct UmapCsrGraph<T> {
    /// Number of nodes.
    pub n: usize,
    /// Number of edges: undirected ones from [`UmapCsrGraph::from_graph`],
    /// entries from the entry-row build.
    pub n_edges: usize,
    /// CSR row pointers `[n + 1]`.
    pub node_edge_offsets: Vec<u32>,
    /// Edge index per `(node, edge)` entry `[n_entries]`.
    pub csr_edge_idx: Vec<u32>,
    /// Other endpoint per `(node, edge)` entry `[n_entries]`.
    pub csr_other_node: Vec<u32>,
    /// Sampling period per edge `[n_edges]`. `max_weight / w` for
    /// non-zero-weight edges; a large sentinel value for zero-weight edges so
    /// that they effectively never tick.
    pub epochs_per_sample: Vec<T>,
    /// Graph weight per edge `[n_edges]`. Only densMAP needs it, to undo the
    /// bias from visiting edges at a rate proportional to their weight.
    pub mu: Vec<T>,
}

impl<T> UmapCsrGraph<T>
where
    T: ManifoldsFloat,
{
    /// Build a CSR layout from an adjacency-list graph.
    ///
    /// The `i < j` filter deduplicates entries when the input graph is
    /// symmetric, and silently drops self-loops.
    ///
    /// ### Params
    ///
    /// * `graph` - Adjacency list `graph[i] = [(j, w), ...]`. Weights `w` are
    ///   assumed non-negative.
    ///
    /// ### Returns
    ///
    /// A CSR representation on success. `ManifoldsError::NoData` if the graph
    /// has no nodes; `ManifoldsError::NoGraphEdges` if no edges survive the
    /// `i < j` filter; `TooManyVertices` / `TooManyEdges` if the graph does
    /// not fit `u32` indices.
    pub fn from_graph(graph: &[Vec<(usize, T)>]) -> Result<Self, ManifoldsError> {
        Self::from_graph_ordered(graph, None)
    }

    /// Build a CSR layout from an adjacency-list graph, relabelling the nodes
    /// on the way.
    ///
    /// Node `order[new]` of `graph` becomes node `new` of the CSR, and edges
    /// are numbered in the new node order. Relabelling here rather than on the
    /// adjacency list avoids a second copy of the graph.
    ///
    /// ### Params
    ///
    /// * `graph` - Adjacency list `graph[i] = [(j, w), ...]`. Weights `w` are
    ///   assumed non-negative.
    /// * `order` - Optional permutation, `order[new] = old`. `None` keeps the
    ///   input labels, identical to [`UmapCsrGraph::from_graph`].
    ///
    /// ### Returns
    ///
    /// A CSR representation in the new labels, with the same errors as
    /// [`UmapCsrGraph::from_graph`].
    pub fn from_graph_ordered(
        graph: &[Vec<(usize, T)>],
        order: Option<&[usize]>,
    ) -> Result<Self, ManifoldsError> {
        let n = graph.len();
        if let Some(order) = order {
            assert_eq!(order.len(), n, "order must be a permutation of the nodes");
        }
        let rank = order.map(|order| {
            let mut rank = vec![0usize; n];
            for (new, &old) in order.iter().enumerate() {
                rank[old] = new;
            }
            rank
        });
        let old_of = |new: usize| order.map_or(new, |o| o[new]);
        let new_of = |old: usize| rank.as_ref().map_or(old, |r| r[old]);

        if n == 0 {
            return Err(ManifoldsError::NoData);
        }

        if n > u32::MAX as usize {
            return Err(ManifoldsError::TooManyVertices { n });
        }

        // two passes over the adjacency list instead of an intermediate edge
        // list: at ~10^8 edges that list alone is several GB
        let mut node_edge_offsets = vec![0u32; n + 1];
        let mut n_edges = 0usize;
        for i in 0..n {
            for &(j, _) in &graph[old_of(i)] {
                let j = new_of(j);
                if i < j {
                    node_edge_offsets[i + 1] += 1;
                    node_edge_offsets[j + 1] += 1;
                    n_edges += 1;
                }
            }
        }

        if n_edges == 0 {
            return Err(ManifoldsError::NoGraphEdges);
        }
        if 2 * n_edges > u32::MAX as usize {
            return Err(ManifoldsError::TooManyEdges { n_edges });
        }

        for i in 0..n {
            node_edge_offsets[i + 1] += node_edge_offsets[i];
        }

        let mut csr_edge_idx = vec![0u32; 2 * n_edges];
        let mut csr_other_node = vec![0u32; 2 * n_edges];
        let mut mu: Vec<T> = Vec::with_capacity(n_edges);

        let mut cursor = node_edge_offsets[..n].to_vec();
        for i in 0..n {
            for &(j, w) in &graph[old_of(i)] {
                let j = new_of(j);
                if i < j {
                    let edge_idx = mu.len() as u32;
                    mu.push(w);

                    let pos_i = cursor[i] as usize;
                    csr_edge_idx[pos_i] = edge_idx;
                    csr_other_node[pos_i] = j as u32;
                    cursor[i] += 1;

                    let pos_j = cursor[j] as usize;
                    csr_edge_idx[pos_j] = edge_idx;
                    csr_other_node[pos_j] = i as u32;
                    cursor[j] += 1;
                }
            }
        }
        drop(cursor);

        let zero = T::zero();
        let one = T::one();
        let large_epoch = T::from(1e8).unwrap();
        let max_weight = mu
            .iter()
            .fold(zero, |acc, &w| if w > acc { w } else { acc });

        let epochs_per_sample: Vec<T> = mu
            .iter()
            .map(|&w| {
                let norm = w / max_weight;
                if norm > zero {
                    one / norm
                } else {
                    large_epoch
                }
            })
            .collect();

        Ok(Self {
            n,
            n_edges,
            node_edge_offsets,
            csr_edge_idx,
            csr_other_node,
            epochs_per_sample,
            mu,
        })
    }
}

impl<T> UmapCsrGraph<T>
where
    T: ManifoldsFloat,
{
    /// Build a CSR layout in which every entry is its own edge.
    ///
    /// Unlike [`UmapCsrGraph::from_graph`] nothing pairs `(i, j)` with
    /// `(j, i)`, so there is no transpose and the build runs in parallel;
    /// `csr_edge_idx` is the identity and `n_edges` counts entries. Every
    /// per-entry quantity (rate, weight) matches `from_graph` when the graph
    /// has symmetric weights and rows sorted by column. For the optimisers that
    /// read nothing per undirected edge: the parallel CPU, GPU and MLX Adam,
    /// the v06 optimisers and ibUMAP on the device, and the recursive
    /// initialisation.
    ///
    /// ### Params
    ///
    /// * `n` - Number of nodes
    /// * `row` - Entries `(j, w)` of row `i`; self-loops are dropped
    ///
    /// ### Returns
    ///
    /// The CSR, with the errors of [`UmapCsrGraph::from_graph`].
    pub(crate) fn from_entry_rows<I>(
        n: usize,
        row: impl Fn(usize) -> I + Sync,
    ) -> Result<Self, ManifoldsError>
    where
        I: Iterator<Item = (usize, T)>,
    {
        if n == 0 {
            return Err(ManifoldsError::NoData);
        }
        if n > u32::MAX as usize {
            return Err(ManifoldsError::TooManyVertices { n });
        }
        let degree: Vec<usize> = (0..n)
            .into_par_iter()
            .map(|i| row(i).filter(|&(j, _)| j != i).count())
            .collect();
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0usize);
        for d in degree {
            offsets.push(offsets[offsets.len() - 1] + d);
        }
        let n_edges = offsets[n];
        if n_edges == 0 {
            return Err(ManifoldsError::NoGraphEdges);
        }
        if n_edges > u32::MAX as usize {
            return Err(ManifoldsError::TooManyEdges { n_edges });
        }

        let mut csr_other_node = vec![0u32; n_edges];
        let mut mu = vec![T::zero(); n_edges];
        row_slices_mut(&mut csr_other_node, &offsets)
            .into_par_iter()
            .zip(row_slices_mut(&mut mu, &offsets))
            .enumerate()
            .for_each(|(i, (other, w_out))| {
                for ((o, w), (j, wj)) in other
                    .iter_mut()
                    .zip(w_out.iter_mut())
                    .zip(row(i).filter(|&(j, _)| j != i))
                {
                    *o = j as u32;
                    *w = wj;
                }
            });

        let max_weight = mu
            .par_iter()
            .copied()
            .reduce(T::zero, |a, b| if b > a { b } else { a });
        let large_epoch = T::from(1e8).unwrap();
        let epochs_per_sample = mu
            .par_iter()
            .map(|&w| {
                let norm = w / max_weight;
                if norm > T::zero() {
                    T::one() / norm
                } else {
                    large_epoch
                }
            })
            .collect();

        Ok(Self {
            n,
            n_edges,
            node_edge_offsets: offsets.iter().map(|&x| x as u32).collect(),
            csr_edge_idx: (0..n_edges as u32).collect(),
            csr_other_node,
            epochs_per_sample,
            mu,
        })
    }
}

/// Check that a graph and an embedding have the same number of nodes.
///
/// The entry-row build sizes the CSR from the embedding, so a graph of another
/// length would index out of bounds, unchecked on the device.
///
/// ### Params
///
/// * `n_graph` - Rows of the adjacency list
/// * `n_embd` - Points of the embedding
///
/// ### Returns
///
/// `Ok(())`, or `GraphSizeMismatch`.
pub(crate) fn check_graph_size(n_graph: usize, n_embd: usize) -> Result<(), ManifoldsError> {
    if n_graph == n_embd {
        Ok(())
    } else {
        Err(ManifoldsError::GraphSizeMismatch { n_graph, n_embd })
    }
}

/////////////////////////////
// Stateless edge sampling //
/////////////////////////////

/// Fractional bits of the fixed-point edge firing rates: a rate of
/// `1 << RATE_BITS` is one firing per epoch.
pub(crate) const RATE_BITS: u32 = 31;

/// Mantissa bits that index a [`RadialTable`] within one octave of squared
/// distance. Not tuned: `2^7` bins per octave keep the interpolation error
/// far below the sampling noise and a table small enough for L1.
const TABLE_BITS: u32 = 7;

/// Biased `f32` exponents covered by the attraction tables, squared
/// distances in `[2^-30, 2^10)`. Graph neighbours sit inside it; outside,
/// the coefficient is computed directly.
pub(crate) const ATTR_TABLE_EXP: (u32, u32) = (97, 137);

/// Biased `f32` exponents covered by the repulsion tables, squared distances
/// in `[2^-40, 2^20)`.
pub(crate) const REP_TABLE_EXP: (u32, u32) = (87, 147);

/// Most nodes per negative-sample target window. Negatives are uniform over
/// all nodes, so once the embedding outgrows the GPU's last-level cache every
/// repulsive gather goes to DRAM. Above this many nodes the targets are split
/// into equal windows, one launch each, apart from the CSR walk, so each
/// launch's gathers stay inside a cache-sized slice of the embedding (24 MiB
/// for 2D `f32`). At or below it the negatives stay in the gradient kernel.
/// Not tuned beyond one device.
#[cfg(any(feature = "gpu", mlx_available))]
pub(crate) const NEG_WINDOW_NODES: u32 = 3 << 20;

/// Nodes per rayon task in the pipelined per-node passes. Each task runs its
/// nodes through a two-stage pipeline, so it wants enough nodes to keep that
/// full, and few enough to balance across cores. Not tuned.
pub(crate) const NODE_CHUNK: usize = 64;

/// Increment of the Weyl sequence that draws a node's negatives, `2^32`
/// over the golden ratio.
pub(crate) const WEYL_STEP: u32 = 0x9e37_79b9;

/// Salt mixed into the seed for the negative-sample hash key, so it does not
/// share a stream with seeded generators.
const HASH_SALT: u32 = 0x6a09_e667;

/// 32-bit integer hash (Wellons' lowbias32). All arithmetic is wrapping
/// `u32`, so the device kernels reproduce it exactly.
///
/// ### Params
///
/// * `x` - Input
///
/// ### Returns
///
/// The hash.
#[inline(always)]
pub(crate) fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Key of the negative-sample hash for a seed.
///
/// ### Params
///
/// * `seed` - Random seed
///
/// ### Returns
///
/// The key mixed into every node's negative stream.
pub(crate) fn negative_hash_key(seed: u64) -> u32 {
    hash32((seed ^ (seed >> 32)) as u32 ^ HASH_SALT)
}

/// Start of a node's negative Weyl sequence in an epoch.
///
/// ### Params
///
/// * `key` - Key from [`negative_hash_key`]
/// * `node` - Source node
/// * `epoch` - Epoch
///
/// ### Returns
///
/// The sequence state before the first draw.
#[inline(always)]
pub(crate) fn weyl_start(key: u32, node: u32, epoch: u32) -> u32 {
    hash32(hash32(key ^ node) ^ epoch)
}

/// Fixed-point firing rate of an edge,
/// `ceil(min(1, 1 / epochs_per_sample) * 2^RATE_BITS)`. Rounding up keeps
/// edges whose firings fall exactly on an epoch on time.
///
/// ### Params
///
/// * `epochs_per_sample` - Sampling period of the edge
///
/// ### Returns
///
/// The rate, `0` for an edge that never fires.
pub(crate) fn firing_rate(epochs_per_sample: f64) -> u32 {
    if epochs_per_sample <= 0.0 {
        return 0;
    }
    ((1.0 / epochs_per_sample).min(1.0) * (1u64 << RATE_BITS) as f64).ceil() as u32
}

/// Whether an edge fires in `epoch >= 1`: it has fired `floor(epoch * r)`
/// times by the end of the epoch, so it fires when the fractional part of
/// `epoch * r` is below `r`.
///
/// ### Params
///
/// * `rate` - Fixed-point firing rate from [`firing_rate`]
/// * `epoch` - Epoch
///
/// ### Returns
///
/// `true` if the edge fires.
#[inline(always)]
pub(crate) fn fires(rate: u32, epoch: u64) -> bool {
    (epoch * rate as u64) & ((1u64 << RATE_BITS) - 1) < rate as u64
}

/// Negatives drawn at an edge's `fired`-th firing: every negative due since
/// the previous firing at `c = num / den` per firing, the first due one
/// interval in. Integer arithmetic, so the device kernels count the same.
///
/// ### Params
///
/// * `fired` - Firing count of the edge, from 1
/// * `num`, `den` - Mean negatives per firing as a fraction
///
/// ### Returns
///
/// `floor(k c) - floor((k - 1) c)`, one fewer at the first firing.
#[inline(always)]
fn negatives_for_firing(fired: u64, num: u64, den: u64) -> usize {
    let count = fired * num / den - (fired - 1) * num / den;
    count.saturating_sub((fired == 1) as u64) as usize
}

/// A gradient coefficient tabulated over squared distance, indexed by the
/// bits of the `f32` squared distance: the exponent picks the octave, the top
/// [`TABLE_BITS`] mantissa bits the bin, the rest interpolate.
pub(crate) struct RadialTable {
    /// `(exp_hi - exp_lo) * (2^TABLE_BITS + 1)` values, octave-major
    values: Vec<f32>,
    /// First biased exponent covered
    exp_lo: u32,
    /// One past the last biased exponent covered
    exp_hi: u32,
}

impl RadialTable {
    /// Tabulate `f` over the octaves `exp`.
    ///
    /// ### Params
    ///
    /// * `exp` - Biased `f32` exponent range `[lo, hi)`
    /// * `f` - Coefficient as a function of squared distance
    ///
    /// ### Returns
    ///
    /// The table.
    pub(crate) fn new(exp: (u32, u32), f: impl Fn(f64) -> f64) -> Self {
        let bins = 1usize << TABLE_BITS;
        let mut values = Vec::with_capacity((exp.1 - exp.0) as usize * (bins + 1));
        for e in exp.0..exp.1 {
            let power = 2f64.powi(e as i32 - 127);
            for k in 0..=bins {
                values.push(f(power * (1.0 + k as f64 / bins as f64)) as f32);
            }
        }
        Self {
            values,
            exp_lo: exp.0,
            exp_hi: exp.1,
        }
    }

    /// Coefficient at squared distance `t`, from the table where it covers
    /// `t` and from `direct` elsewhere.
    ///
    /// ### Params
    ///
    /// * `t` - Squared distance, non-negative
    /// * `direct` - Exact coefficient, for `t` outside the table
    ///
    /// ### Returns
    ///
    /// The coefficient.
    #[inline(always)]
    pub(crate) fn coeff<T: ManifoldsFloat>(&self, t: T, direct: impl Fn(f64) -> f64) -> T {
        let bits = t.to_f32().unwrap().to_bits();
        let e = bits >> 23;
        if e < self.exp_lo || e >= self.exp_hi {
            return T::from_f64(direct(t.to_f64().unwrap())).unwrap();
        }
        let shift = 23 - TABLE_BITS;
        let mant = bits & 0x7f_ffff;
        let off = (e - self.exp_lo) as usize * ((1 << TABLE_BITS) + 1) + (mant >> shift) as usize;
        let frac = (mant & ((1 << shift) - 1)) as f32 * (1.0 / (1u32 << shift) as f32);
        let (lo, hi) = (self.values[off], self.values[off + 1]);
        T::from_f32(lo + frac * (hi - lo)).unwrap()
    }
}

/// Mean negatives per edge firing of the parallel Adam (CPU, GPU and MLX).
///
/// Both endpoints of an edge draw, each half of `neg_sample_rate`, so an
/// undirected edge draws `neg_sample_rate` in total and no node's repulsion
/// depends on its row number. The attraction must then be `-2ab` per entry, not
/// doubled: umap-learn's SGD pulls each endpoint twice per
/// `neg_sample_rate` negatives.
///
/// ### Params
///
/// * `neg_sample_rate` - Negatives per positive
///
/// ### Returns
///
/// `(numerator, denominator)`.
pub(crate) fn adam_neg_per_firing(neg_sample_rate: usize) -> (u32, u32) {
    (neg_sample_rate as u32, 2)
}

/// Per-thread scratch of a pipelined per-node pass: the resolved samples of
/// two nodes, so the next node's rows are prefetched while the current one's
/// forces are computed.
pub(crate) struct SampleScratch {
    /// CSR positions of the edges that fire, per pipeline slot
    pub fired: [Vec<u32>; 2],
    /// Negative-sample rows, per pipeline slot
    pub neg: [Vec<u32>; 2],
    /// `(n_fired, n_neg)` per pipeline slot
    pub counts: [(usize, usize); 2],
}

impl SampleScratch {
    /// Scratch for nodes of degree up to `max_deg`.
    ///
    /// ### Params
    ///
    /// * `max_deg` - Largest node degree of the graph
    /// * `neg_per_firing` - Mean negatives per firing as `(num, den)`
    ///
    /// ### Returns
    ///
    /// Zeroed scratch.
    pub(crate) fn new(max_deg: usize, neg_per_firing: (u32, u32)) -> Self {
        // one firing draws at most floor(num / den) + 1 negatives
        let n_neg = max_deg * ((neg_per_firing.0 / neg_per_firing.1) as usize + 1);
        Self {
            fired: [vec![0; max_deg], vec![0; max_deg]],
            neg: [vec![0; n_neg], vec![0; n_neg]],
            counts: [(0, 0); 2],
        }
    }
}

/// Everything a pipelined pass reads to resolve one node's samples for an
/// epoch: which edges fire, how many negatives they draw and where those
/// land.
pub(crate) struct SampleSource<'a, T> {
    /// CSR row pointers `[n + 1]`
    pub offsets: &'a [u32],
    /// Other endpoint per CSR entry
    pub targets: &'a [u32],
    /// Fixed-point firing rate per CSR entry
    pub rates: &'a [u32],
    /// Mean negatives per firing as `(num, den)`
    pub neg_per_firing: (u32, u32),
    /// Key from [`negative_hash_key`]
    pub key: u32,
    /// Flat positions the neighbour rows index
    pub pts: &'a [T],
    /// Flat positions the negative rows index
    pub neg_pts: &'a [T],
    /// Embedding dimension
    pub n_dim: usize,
}

impl<T> SampleSource<'_, T> {
    /// Resolve `node`'s samples for `epoch` into `slot`, prefetching every
    /// row they will read.
    ///
    /// Negatives are a Weyl sequence started at [`weyl_start`], each draw
    /// mapped to the `x / 2^32` quantile of `[start, start + span)` in
    /// `neg_pts`.
    ///
    /// ### Params
    ///
    /// * `sc` - Scratch to write into
    /// * `slot` - Pipeline slot, `0` or `1`
    /// * `node` - Source node
    /// * `epoch` - Epoch; nothing fires in epoch `0`
    /// * `start` - First negative row
    /// * `span` - Number of candidate negative rows
    #[inline(always)]
    pub(crate) fn resolve(
        &self,
        sc: &mut SampleScratch,
        slot: usize,
        node: usize,
        epoch: u64,
        start: usize,
        span: u64,
    ) {
        let (s, e) = (self.offsets[node] as usize, self.offsets[node + 1] as usize);
        let fired = &mut sc.fired[slot];
        let mut n_fired = 0;
        if epoch >= 1 {
            // branch-free compaction: whether an edge fires is close to
            // random, so a branch here mispredicts
            for p in s..e {
                fired[n_fired] = p as u32;
                n_fired += fires(self.rates[p], epoch) as usize;
            }
        }
        let mut total = 0;
        for &p in &fired[..n_fired] {
            let row = self.targets[p as usize] as usize;
            prefetch_read(&self.pts[row * self.n_dim]);
            let count = (epoch * self.rates[p as usize] as u64) >> RATE_BITS;
            let (num, den) = self.neg_per_firing;
            total += negatives_for_firing(count, num as u64, den as u64);
        }
        let mut x = weyl_start(self.key, node as u32, epoch as u32);
        let neg = &mut sc.neg[slot];
        for slot_neg in &mut neg[..total] {
            x = x.wrapping_add(WEYL_STEP);
            let row = start + ((x as u64 * span) >> 32) as usize;
            *slot_neg = row as u32;
            prefetch_read(&self.neg_pts[row * self.n_dim]);
        }
        sc.counts[slot] = (n_fired, total);
    }
}

impl<T> UmapCsrGraph<T>
where
    T: ManifoldsFloat,
{
    /// Fixed-point firing rate of every CSR entry, in CSR order.
    ///
    /// ### Returns
    ///
    /// `firing_rate(epochs_per_sample)` of each entry's edge.
    pub(crate) fn firing_rates(&self) -> Vec<u32> {
        self.csr_edge_idx
            .par_iter()
            .map(|&e| firing_rate(self.epochs_per_sample[e as usize].to_f64().unwrap()))
            .collect()
    }

    /// Largest number of CSR entries of any node.
    ///
    /// ### Returns
    ///
    /// The maximum degree.
    pub(crate) fn max_degree(&self) -> usize {
        self.node_edge_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0)
    }
}

//////////////////////
// Adam LR schedule //
//////////////////////

/// Per-epoch Adam scalars, computed on the host.
///
/// Linear learning-rate decay `lr * (1 - epoch / n_epochs)`, fused with the
/// bias correction `sqrt(1 - beta2^t) / (1 - beta1^t)` at `t = epoch + 1`.
///
/// ### Params
///
/// * `params` - Adam and UMAP hyperparameters
/// * `epoch` - Current epoch index (0-based)
/// * `n_epochs` - Total epochs of the run
///
/// ### Returns
///
/// `(lr_alpha, epsc)`: the fused step size and the bias-corrected
/// `sqrt(1 - beta2^t) * eps`.
pub fn adam_epoch_scalars<T>(params: &UmapOptimParams<T>, epoch: usize, n_epochs: usize) -> (T, T)
where
    T: ManifoldsFloat,
{
    let one = T::one();
    let lr_alpha = params.lr * (one - T::from(epoch).unwrap() / T::from(n_epochs).unwrap());
    let t = T::from(epoch + 1).unwrap();
    let beta1t = params.beta1.powf(t);
    let beta2t = params.beta2.powf(t);
    let sqrt_b2t1 = (one - beta2t).sqrt();
    let ad_scale = sqrt_b2t1 / (one - beta1t);
    (lr_alpha * ad_scale, sqrt_b2t1 * params.eps)
}

/////////////////////////////
// CPU equivalence testers //
/////////////////////////////

/// Host-side mirror of the densMAP state the gradient kernel reads.
#[cfg(all(test, any(feature = "gpu", mlx_available)))]
pub(crate) struct CpuDensRef<T> {
    /// Embedding log radii `[n]`, from `cpu_dens_radii`.
    pub(crate) re: Vec<T>,
    /// Per-node kernel sums `[n]`, from `cpu_dens_radii`.
    pub(crate) phi_sum: Vec<T>,
    /// Per-node correlation sensitivities `[n]`.
    pub(crate) weight: Vec<T>,
    /// `lambda * mu_tot / (re_std * (n - 1))`.
    pub(crate) coeff: T,
}

/// Host-side reference implementation of `umap_dens_radii`. Same iteration
/// order as the kernel.
#[cfg(all(test, any(feature = "gpu", mlx_available)))]
pub(crate) fn cpu_dens_radii<T>(
    embd_flat: &[T],
    csr: &UmapCsrGraph<T>,
    n_dim: usize,
    params: &UmapOptimParams<T>,
) -> (Vec<T>, Vec<T>)
where
    T: ManifoldsFloat,
{
    let n = csr.n;
    let mut re = vec![T::zero(); n];
    let mut phi_sum = vec![T::zero(); n];
    let dens_eps = T::from(DENS_EPS).unwrap();

    for node in 0..n {
        let base_self = node * n_dim;
        let start = csr.node_edge_offsets[node] as usize;
        let end = csr.node_edge_offsets[node + 1] as usize;

        let mut sum_sq = T::zero();
        let mut sum_phi = T::zero();

        for pos in start..end {
            let other = csr.csr_other_node[pos] as usize;
            let base_other = other * n_dim;

            let mut dist_sq = T::zero();
            for d in 0..n_dim {
                let diff = embd_flat[base_self + d] - embd_flat[base_other + d];
                dist_sq += diff * diff;
            }

            let dist_sq_b = dist_sq.powf(params.b);
            let phi = T::one() / (T::one() + params.a * dist_sq_b);

            sum_sq += phi * dist_sq;
            sum_phi += phi;
        }

        re[node] = (dens_eps + sum_sq / sum_phi.max(T::epsilon())).ln();
        phi_sum[node] = sum_phi;
    }

    (re, phi_sum)
}

/// Host-side reference implementation of `umap_grad_accum`: the same stateless
/// samples, summed serially. The plane walk sums in another order, and `powf`
/// and FMAs may compile differently on the GPU, so compare with a tolerance.
#[cfg(all(test, any(feature = "gpu", mlx_available)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_grad_accum<T>(
    embd_flat: &[T],
    csr: &UmapCsrGraph<T>,
    n_dim: usize,
    epoch: usize,
    key: u32,
    neg_sample_rate: usize,
    params: &UmapOptimParams<T>,
    dens: Option<&CpuDensRef<T>>,
) -> Vec<T>
where
    T: ManifoldsFloat,
{
    let n = csr.n;
    let mut grad = vec![T::zero(); n * n_dim];

    let two = T::from(2.0).unwrap();
    let one = T::one();
    let zero = T::zero();
    let dist_sq_threshold = T::from(GRAD_DIST_SQ_THRESHOLD).unwrap();
    let rep_eps = T::from(GRAD_REP_EPS).unwrap();
    let clip_val = T::from(GRAD_CLIP_VAL).unwrap();
    let two_a_b = two * params.a * params.b;
    let two_gamma_b = two * params.gamma * params.b;
    let rates = csr.firing_rates();

    for node in 0..n {
        let base_self = node * n_dim;
        let start = csr.node_edge_offsets[node] as usize;
        let end = csr.node_edge_offsets[node + 1] as usize;

        let mut total = 0;
        for pos in start..end {
            if epoch == 0 || !fires(rates[pos], epoch as u64) {
                continue;
            }
            let edge_idx = csr.csr_edge_idx[pos] as usize;

            let other = csr.csr_other_node[pos] as usize;
            let base_other = other * n_dim;

            let mut dist_sq = zero;
            for d in 0..n_dim {
                let diff = embd_flat[base_self + d] - embd_flat[base_other + d];
                dist_sq += diff * diff;
            }

            if dist_sq >= dist_sq_threshold {
                let dist_sq_b = dist_sq.powf(params.b);
                let denom = one + params.a * dist_sq_b;
                let grad_coeff = two_a_b * dist_sq_b / (dist_sq * denom);

                for d in 0..n_dim {
                    let delta = embd_flat[base_other + d] - embd_flat[base_self + d];
                    grad[base_self + d] += grad_coeff * delta;
                }

                if let Some(dens) = dens {
                    let phi = one / denom;
                    let dphi_term = params.a * params.b * dist_sq_b / dist_sq * phi;
                    let common = one - params.b * (one - phi);

                    let dr_self =
                        (phi / dens.phi_sum[node]) * (common / dens.re[node].exp() + dphi_term);
                    let dr_other =
                        (phi / dens.phi_sum[other]) * (common / dens.re[other].exp() + dphi_term);

                    let cor = dens.coeff
                        * (dens.weight[node] * dr_self + dens.weight[other] * dr_other)
                        / csr.mu[edge_idx];
                    let two_cor = two * cor;

                    for d in 0..n_dim {
                        let delta = embd_flat[base_self + d] - embd_flat[base_other + d];
                        let g = (two_cor * delta).max(-clip_val).min(clip_val);
                        grad[base_self + d] += g;
                    }
                }
            }

            let fired = (epoch as u64 * rates[pos] as u64) >> RATE_BITS;
            let (num, den) = adam_neg_per_firing(neg_sample_rate);
            total += negatives_for_firing(fired, num as u64, den as u64);
        }

        let mut x = weyl_start(key, node as u32, epoch as u32);
        for _ in 0..total {
            x = x.wrapping_add(WEYL_STEP);
            let k = ((x as u64 * n as u64) >> 32) as usize;
            if k == node {
                continue;
            }
            let base_k = k * n_dim;
            let mut dist_sq_k = zero;
            for d in 0..n_dim {
                let diff = embd_flat[base_self + d] - embd_flat[base_k + d];
                dist_sq_k += diff * diff;
            }
            let dist_sq_safe = dist_sq_k + rep_eps;
            let dist_sq_b = dist_sq_safe.powf(params.b);
            let denom = dist_sq_safe * (one + params.a * dist_sq_b);
            let grad_coeff = (two_gamma_b / denom).min(clip_val);
            for d in 0..n_dim {
                let delta = embd_flat[base_self + d] - embd_flat[base_k + d];
                grad[base_self + d] += grad_coeff * delta;
            }
        }
    }

    grad
}

/// Host-side reference implementation of `umap_adam_update` for one epoch.
#[cfg(all(test, any(feature = "gpu", mlx_available)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_adam_update<T>(
    node_grad: &[T],
    has_update: &[u32],
    m: &mut [T],
    v: &mut [T],
    embd: &mut [T],
    n: usize,
    n_dim: usize,
    params: &UmapOptimParams<T>,
    epoch: usize,
    n_epochs: usize,
) where
    T: ManifoldsFloat,
{
    let one = T::one();
    let lr_alpha = params.lr * (one - T::from(epoch).unwrap() / T::from(n_epochs).unwrap());
    let t = T::from(epoch + 1).unwrap();
    let beta1t = params.beta1.powf(t);
    let beta2t = params.beta2.powf(t);
    let sqrt_b2t1 = (one - beta2t).sqrt();
    let ad_scale = sqrt_b2t1 / (one - beta1t);
    let epsc = sqrt_b2t1 * params.eps;
    let one_minus_beta1 = one - params.beta1;
    let one_minus_beta2 = one - params.beta2;
    let fused = lr_alpha * ad_scale;

    for node in 0..n {
        if has_update[node] == 0 {
            continue;
        }
        for d in 0..n_dim {
            let i = node * n_dim + d;
            let g = node_grad[i];

            let m_new = m[i] + one_minus_beta1 * (g - m[i]);
            m[i] = m_new;

            let v_new = v[i] + one_minus_beta2 * (g * g - v[i]);
            v[i] = v_new;

            embd[i] += fused * m_new / (v_new.sqrt() + epsc);
        }
    }
}
