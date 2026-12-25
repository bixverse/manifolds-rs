//! Mid-run relabelling of the points for the device t-SNE optimisers.
//!
//! The attraction gathers the position of every graph neighbour, and with the
//! points in input order those reads scatter over the whole buffer. Once the
//! clusters have formed, relabelling the points along a Hilbert curve over the
//! layout puts most neighbours close together in memory. The trajectory only
//! changes through the order of the floating point sums.

use rayon::prelude::*;

use crate::data::graph::coo_to_adjacency_list;
use crate::data::structures::CoordinateList;
use crate::prelude::*;
use crate::training::tsne_optimiser::TsneOptimParams;
use crate::utils::math::hilbert_order;

////////////
// Consts //
////////////

/// Point count from which the points are relabelled. Below it the host work
/// is not earned back.
const RELABEL_MIN_N: usize = 20_000;

/// Epochs between the end of the early exaggeration and the relabelling, for
/// the clusters to settle first. The run time is not sensitive to it.
const RELABEL_DELAY: usize = 50;

/// Fewest epochs that must remain for the relabelling to pay for itself.
const RELABEL_MIN_REMAINING: usize = 200;

/// The epoch before which to relabel the points.
///
/// ### Params
///
/// * `n` - Number of points
/// * `params` - Optimisation hyperparameters
///
/// ### Returns
///
/// The epoch, or `None` if relabelling would not pay.
pub(crate) fn relabel_epoch<T>(n: usize, params: &TsneOptimParams<T>) -> Option<usize> {
    let at = params.early_exag_iter + RELABEL_DELAY;
    (n >= RELABEL_MIN_N && at + RELABEL_MIN_REMAINING <= params.n_epochs).then_some(at)
}

/// Affinity graph in CSR form, as the update kernels read it.
pub(crate) struct DeviceCsr<T> {
    /// Row pointers `[n + 1]`
    pub indptr: Vec<u32>,
    /// Neighbours `[nnz]`
    pub indices: Vec<u32>,
    /// Affinities `[nnz]`
    pub values: Vec<T>,
}

impl<T: ManifoldsFloat> DeviceCsr<T> {
    /// Build the CSR from the affinity graph, relabelled if an order is given.
    ///
    /// An edgeless graph gets one unused entry, so its buffers still bind.
    ///
    /// ### Params
    ///
    /// * `graph` - Affinity graph, in the input labels
    /// * `order` - Permutation `order[new] = old`. Rows are then sorted by
    ///   neighbour, so that a row reads forwards through memory. `None` keeps
    ///   the labels and the entry order.
    ///
    /// ### Returns
    ///
    /// The CSR graph.
    pub fn from_coo(graph: &CoordinateList<T>, order: Option<&[usize]>) -> Self {
        let adj = coo_to_adjacency_list(graph);
        let rows: Vec<Vec<(u32, T)>> = match order {
            None => adj
                .into_par_iter()
                .map(|row| row.into_iter().map(|(j, w)| (j as u32, w)).collect())
                .collect(),
            Some(order) => {
                let mut rank = vec![0u32; order.len()];
                for (new, &old) in order.iter().enumerate() {
                    rank[old] = new as u32;
                }
                order
                    .par_iter()
                    .map(|&old| {
                        let mut row: Vec<(u32, T)> =
                            adj[old].iter().map(|&(j, w)| (rank[j], w)).collect();
                        row.sort_unstable_by_key(|e| e.0);
                        row
                    })
                    .collect()
            }
        };

        let mut indptr = Vec::with_capacity(rows.len() + 1);
        let mut nnz = 0u32;
        indptr.push(0);
        for row in &rows {
            nnz += row.len() as u32;
            indptr.push(nnz);
        }
        let (mut indices, mut values): (Vec<u32>, Vec<T>) = rayon::join(
            || {
                rows.par_iter()
                    .flat_map_iter(|r| r.iter().map(|e| e.0))
                    .collect()
            },
            || {
                rows.par_iter()
                    .flat_map_iter(|r| r.iter().map(|e| e.1))
                    .collect()
            },
        );
        if indices.is_empty() {
            indices.push(0);
            values.push(T::zero());
        }
        Self {
            indptr,
            indices,
            values,
        }
    }
}

/// Order the current layout along a Hilbert curve.
///
/// ### Params
///
/// * `pos` - Interleaved positions `[2n]`
///
/// ### Returns
///
/// Permutation `order[new] = old`.
pub(crate) fn layout_order<T: ManifoldsFloat>(pos: &[T]) -> Vec<usize> {
    let points: Vec<Vec<T>> = pos.par_chunks_exact(2).map(|p| p.to_vec()).collect();
    hilbert_order(&points)
}

/// Reorder interleaved per-point pairs.
///
/// ### Params
///
/// * `v` - Pairs in the old labels `[2n]`
/// * `order` - Permutation `order[new] = old`
///
/// ### Returns
///
/// The pairs in the new labels `[2n]`.
pub(crate) fn permute_pairs<T: ManifoldsFloat>(v: &[T], order: &[usize]) -> Vec<T> {
    order
        .par_iter()
        .flat_map_iter(|&old| [v[2 * old], v[2 * old + 1]])
        .collect()
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relabelled_csr_is_the_same_graph() {
        let graph = CoordinateList {
            row_indices: vec![0, 0, 1, 2, 2, 3],
            col_indices: vec![1, 2, 0, 3, 0, 2],
            values: vec![0.1f32, 0.2, 0.1, 0.3, 0.2, 0.3],
            n_samples: 4,
        };
        let edges = |csr: &DeviceCsr<f32>, order: &[usize]| {
            let mut out = Vec::new();
            for i in 0..4 {
                let (lo, hi) = (csr.indptr[i] as usize, csr.indptr[i + 1] as usize);
                for e in lo..hi {
                    let j = csr.indices[e] as usize;
                    out.push((order[i], order[j], csr.values[e].to_bits()));
                }
            }
            out.sort_unstable();
            out
        };
        let order = [2, 0, 3, 1];
        let plain = DeviceCsr::from_coo(&graph, None);
        let moved = DeviceCsr::from_coo(&graph, Some(&order));
        assert_eq!(plain.indices, [1, 2, 0, 3, 0, 2]);
        assert_eq!(edges(&plain, &[0, 1, 2, 3]), edges(&moved, &order));
        for i in 0..4 {
            let row = moved.indptr[i] as usize..moved.indptr[i + 1] as usize;
            assert!(moved.indices[row].is_sorted());
        }
    }

    #[test]
    fn test_relabel_epoch_needs_size_and_epochs() {
        let mut params = TsneOptimParams::<f32>::default();
        assert!(relabel_epoch(RELABEL_MIN_N, &params).is_some());
        assert!(relabel_epoch(RELABEL_MIN_N - 1, &params).is_none());
        params.n_epochs = params.early_exag_iter + RELABEL_DELAY;
        assert!(relabel_epoch(RELABEL_MIN_N, &params).is_none());
    }
}
