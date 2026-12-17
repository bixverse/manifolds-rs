//! GPU-accelerated UMAP Adam optimiser. Mirrors
//! `optimise_embedding_adam_parallel` but device-resident throughout: state is
//! uploaded once, the gradient accumulation on stateless edge sampling runs
//! per epoch (one launch per negative-target window), then the Adam step, and
//! the embedding is read back once at the end.

#![allow(missing_docs)] // cubecl weirdness

use cubecl::prelude::*;
use cubecl::Device;
use cubecl_utils_rs::prelude::*;

use crate::prelude::*;
pub use crate::training::umap_csr::UmapCsrGraph;
use crate::training::umap_csr::*;
use crate::training::umap_optimisers::UmapOptimParams;
use crate::utils::density::{correlation_stats, DENS_EPS};
use crate::utils::math::hilbert_order;

////////////
// Consts //
////////////

/// Node count from which the optimiser relabels nodes along a Hilbert curve.
/// Below it the whole embedding stays in cache anyway and the reorder buys
/// little, and small runs keep the input labels, so their results do not
/// change at a given seed. Not tuned.
pub(crate) const HILBERT_MIN_N: usize = 100_000;

/// Most nodes per negative-sample target window. Negatives are uniform over
/// all nodes, so once the embedding outgrows the GPU's last-level cache every
/// repulsive gather goes to DRAM. Above this many nodes the targets are split
/// into equal windows, one launch each, apart from the CSR walk, so each
/// launch's gathers stay inside a cache-sized slice of the embedding (24 MiB
/// for 2D `f32`). At or below it the negatives stay in `umap_grad_accum`.
/// Not tuned beyond one device.
pub(crate) const NEG_WINDOW_NODES: u32 = 3 << 20;

///////////
// Enums //
///////////

/// Type of UMAP optimiser to use
#[derive(Default)]
pub enum UmapOptimiserGpu {
    /// A GPU-accelerated version of the Adam optimiser
    #[default]
    AdamGpu,
    /// Parallel version of Adam
    AdamParallel,
    /// Adam
    Adam,
    /// Stochastic gradient descent
    Sgd,
    /// Lock-free parallel stochastic gradient descent (hogwild)
    SgdParallel,
    /// umap-learn 0.6 Adam on the CPU
    AdamV06,
    /// umap-learn 0.6 Adam on the GPU
    AdamV06Gpu,
    /// Adam on MLX (Apple Silicon); the kNN graph stays on wgpu
    #[cfg(mlx_available)]
    AdamMlx,
    /// umap-learn 0.6 Adam on MLX (Apple Silicon); the kNN graph stays on wgpu
    #[cfg(mlx_available)]
    AdamV06Mlx,
    /// ibUMAP's FFT field repulsion on the CPU (`fft_tsne` feature)
    #[cfg(feature = "fft_tsne")]
    Ibumap(crate::training::ibumap_optimiser::IbumapField),
    /// ibUMAP's FFT field repulsion on the GPU
    IbumapGpu,
    /// ibUMAP's FFT field repulsion on MLX (Apple Silicon)
    #[cfg(mlx_available)]
    IbumapMlx,
}

/// Parse the UMAP Optimiser to use
///
/// ### Params
///
/// * `s` - String defining the optimiser. Choice of `"adam"`, `"adam_parallel"`,
///   `"sgd"`, `"sgd_parallel"`, `"adam_v06"` (umap-learn 0.6 Adam, CPU),
///   `"adam_v06_gpu"` (the same on the GPU) or `"adam_gpu"` (default), plus
///   `"adam_mlx"` and `"adam_v06_mlx"` when the MLX backend is compiled in, and
///   the CPU `"ibumap"` and `"ibumap_moments"` with the `fft_tsne` feature,
///   `"ibumap_gpu"`, and `"ibumap_mlx"` with MLX.
///
/// ### Returns
///
/// Option of Optimiser
pub fn parse_umap_optimiser_gpu(s: &str) -> Option<UmapOptimiserGpu> {
    match s.to_lowercase().as_str() {
        "adam_gpu" => Some(UmapOptimiserGpu::AdamGpu),
        "adam" => Some(UmapOptimiserGpu::Adam),
        "sgd" => Some(UmapOptimiserGpu::Sgd),
        "sgd_parallel" => Some(UmapOptimiserGpu::SgdParallel),
        "adam_parallel" => Some(UmapOptimiserGpu::AdamParallel),
        "adam_v06" => Some(UmapOptimiserGpu::AdamV06),
        "adam_v06_gpu" => Some(UmapOptimiserGpu::AdamV06Gpu),
        #[cfg(mlx_available)]
        "adam_mlx" => Some(UmapOptimiserGpu::AdamMlx),
        #[cfg(mlx_available)]
        "adam_v06_mlx" => Some(UmapOptimiserGpu::AdamV06Mlx),
        #[cfg(feature = "fft_tsne")]
        "ibumap" => Some(UmapOptimiserGpu::Ibumap(
            crate::training::ibumap_optimiser::IbumapField::Displacement,
        )),
        #[cfg(feature = "fft_tsne")]
        "ibumap_moments" => Some(UmapOptimiserGpu::Ibumap(
            crate::training::ibumap_optimiser::IbumapField::Moments,
        )),
        "ibumap_gpu" => Some(UmapOptimiserGpu::IbumapGpu),
        #[cfg(mlx_available)]
        "ibumap_mlx" => Some(UmapOptimiserGpu::IbumapMlx),
        _ => None,
    }
}

////////////
// Consts //
////////////

/// Preferred workgroup size for every kernel in this module, before device
/// clamping by [`umap_workgroup_size`].
///
/// `umap_grad_accum` dominates the epoch loop and is a gather-heavy walk over a
/// node's CSR slice, so it wants several SIMD groups resident per cube to hide
/// gather latency. It uses no shared memory, so a wider cube costs nothing in
/// occupancy. The value is a trade-off against the tail waste of a partially
/// filled cube, and worth retuning per backend.
// Differs from the 32 `ann-search-rs` exports on purpose, see above. Not tuned
// across backends.
const UMAP_WORKGROUP_SIZE: u32 = 256;

/////////////////////
// Device geometry //
/////////////////////

/// Resolve the workgroup size for a device.
///
/// Takes `UMAP_WORKGROUP_SIZE` as the preference and hands it to
/// [`resolve_workgroup_size`], which caps it at the device's unit and cube-dim
/// limits and rounds down to a whole number of planes so no cube ever runs a
/// partial SIMD group.
///
/// ### Params
///
/// * `limits` - Device limits for the target device
///
/// ### Returns
///
/// Workgroup size in units, a multiple of the device plane size.
pub fn umap_workgroup_size(limits: &GpuLimits) -> u32 {
    resolve_workgroup_size(UMAP_WORKGROUP_SIZE, limits)
}

/// Block until every queued launch on `client` has finished.
///
/// ### Params
///
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// `Ok(())`, or the device error wrapped in `ManifoldsError`.
pub(crate) fn sync_client(client: &Client) -> Result<(), ManifoldsError> {
    cubecl::future::block_on(client.sync())
        .map_err(|e| ManifoldsError::from(CubeclUtilsErrors::from(e)))
}

/// Plan and validate the three dispatch geometries the epoch loop uses.
///
/// All three are constant across a run, so they are resolved once at upload and
/// the per-epoch launchers stay infallible. [`grid_2d`] packs x-fast row-major,
/// which every kernel body in this module decodes by hand as
/// `CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X`.
///
/// ### Params
///
/// * `n` - Number of nodes
/// * `n_dim` - Embedding dimensionality
/// * `wg` - Resolved workgroup size
/// * `limits` - Device limits for the target device
///
/// ### Returns
///
/// `(node grid, element grid)` on success, or the limit breach that
/// would otherwise have made a kernel silently do nothing.
fn plan_grids(
    n: usize,
    n_dim: usize,
    wg: u32,
    limits: &GpuLimits,
) -> Result<(CubeCount, CubeCount), ManifoldsError> {
    let plan = |kernel: &'static str, total: usize| -> Result<CubeCount, ManifoldsError> {
        let (gx, gy) = grid_2d((total as u32).div_ceil(wg), limits)?;
        Ok(checked_cube_count(kernel, gx, gy, 1, limits)?)
    };

    Ok((
        plan("umap_grad_accum", n)?,
        plan("umap_adam_update", n * n_dim)?,
    ))
}

//////////////////
// Device state //
//////////////////

/// All GPU-resident state for the UMAP optimiser. Built once via
/// [`UmapGpuState::upload`], mutated in place by the per-epoch kernels.
pub struct UmapGpuState<T>
where
    T: ManifoldsFloatGpu,
{
    /// Current embedding `[n, n_dim]`, updated every epoch by the Adam step.
    pub embd: GpuTensor<T>,
    /// First Adam moment `[n, n_dim]`, updated every epoch.
    pub m: GpuTensor<T>,
    /// Second Adam moment `[n, n_dim]`, updated every epoch.
    pub v: GpuTensor<T>,
    /// Per-node gradient scratch `[n, n_dim]`, overwritten every epoch.
    pub node_grad: GpuTensor<T>,

    /// CSR row pointers `[n + 1]`, uploaded once.
    pub node_edge_offsets: GpuTensor<u32>,
    /// CSR edge indices, one per CSR entry, uploaded once. densMAP only, a
    /// `[1]` dummy otherwise.
    pub csr_edge_idx: GpuTensor<u32>,
    /// CSR other endpoints, one per CSR entry, uploaded once.
    pub csr_other_node: GpuTensor<u32>,

    /// Fixed-point firing rate per CSR entry, uploaded once.
    pub rates: GpuTensor<u32>,

    /// Per-node flag `[n]`, `1` if any edge fired this epoch, else `0`.
    /// Overwritten by `umap_grad_accum`; read by `umap_adam_update` to skip
    /// nodes with no active edges.
    pub has_update: GpuTensor<u32>,

    /// Negatives each node draws this epoch `[n]`, written by
    /// `umap_grad_accum` and read by the later `umap_neg_window` launches.
    pub neg_total: GpuTensor<u32>,
    /// Nodes per negative-sample target window, `n` split evenly into windows
    /// of at most [`NEG_WINDOW_NODES`]. A single window (`>= n`) keeps the
    /// negatives in `umap_grad_accum`; otherwise each window is its own
    /// `umap_neg_window` launch.
    pub neg_window: u32,

    /// Whether the device has one fixed plane size dividing `wg_size`, so
    /// plain UMAP can walk the CSR one row per plane in `umap_grad_accum`.
    pub plane_rows: bool,

    /// Number of nodes.
    pub n: usize,
    /// Embedding dimensionality.
    pub n_dim: usize,
    /// Number of edges `mu` holds: undirected edges for a CSR from
    /// `UmapCsrGraph::from_graph`, CSR entries for one from `from_entry_rows`.
    pub n_edges: usize,
    /// Total number of optimisation epochs.
    pub n_epochs: usize,
    /// Workgroup size for every launch, resolved once from the device by
    /// [`umap_workgroup_size`]. Also passed as the comptime `wg_size`.
    pub wg_size: u32,
    /// One cube per `wg_size` nodes. Used by the gradient, density and gradient
    /// norm kernels. Validated against the device limits at upload.
    pub cubes_node: CubeCount,
    /// One cube per `wg_size` embedding elements, for the Adam step.
    pub cubes_elem: CubeCount,
    /// Per-node partial `sum_d grad[node, d]^2` `[n]`, written by
    /// `umap_grad_norm_sq` and reduced on the host for progress logging.
    pub grad_norm_partial: GpuTensor<T>,

    /// Whether the densMAP buffers below are real (`[n]`) or `[1]` dummies.
    /// The gradient kernel takes this as a comptime flag, so plain UMAP is
    /// compiled without any density code at all.
    pub dens_enabled: bool,
    /// Z-scored original log local radii `[n]`, uploaded once.
    pub dens_r: GpuTensor<T>,
    /// Embedding log local radii `[n]`, rewritten by `umap_dens_radii` every
    /// density epoch.
    pub dens_re: GpuTensor<T>,
    /// `sum_j phi_ij` per node `[n]`, rewritten alongside `dens_re`.
    pub dens_phi_sum: GpuTensor<T>,
    /// Per-node correlation sensitivity `[n]`, rewritten by
    /// `umap_dens_weights` once the host has the epoch statistics.
    pub dens_weight: GpuTensor<T>,
    /// Graph weight per edge `[n_edges]`, uploaded once. densMAP only, a `[1]`
    /// dummy otherwise.
    pub mu: GpuTensor<T>,
}

impl<T> UmapGpuState<T>
where
    T: ManifoldsFloatGpu,
{
    /// Build device state from CPU inputs. All buffers are uploaded; no
    /// kernels run.
    ///
    /// ### Params
    ///
    /// * `embd` - Initial embedding `[n][n_dim]`, uploaded as a flat
    ///   row-major buffer
    /// * `csr` - Host-side CSR representation of the symmetrised UMAP graph
    /// * `params` - Adam and UMAP hyperparameters
    /// * `dens` - densMAP state, or `None`. When `None` the four density
    ///   buffers are allocated at length `1` rather than `n`, since the
    ///   gradient kernel is compiled without the code that reads them
    /// * `client` - CubeCL compute client for the target device
    ///
    /// ### Returns
    ///
    /// Device state on success. `ManifoldsError::NoData` if `embd` is empty,
    /// or a `CubeclUtilsError` if a buffer or a dispatch grid does not fit the
    /// device.
    pub fn upload(
        embd: &[Vec<T>],
        csr: &UmapCsrGraph<T>,
        params: &UmapOptimParams<T>,
        dens: Option<&DensState<T>>,
        client: &Client,
    ) -> Result<Self, ManifoldsError> {
        let n = embd.len();
        if n == 0 {
            return Err(ManifoldsError::NoData);
        }
        let n_dim = embd[0].len();
        let n_edges = csr.n_edges;
        let n_entries = csr.csr_other_node.len();
        let n_epochs = params.epochs(n);

        let mut embd_flat: Vec<T> = Vec::with_capacity(n * n_dim);
        for point in embd {
            embd_flat.extend_from_slice(point);
        }

        let zeros = vec![T::zero(); n * n_dim];

        // dummy length-1 allocations keep the bindings valid without paying
        // four extra [n] buffers on the plain UMAP path
        let dens_enabled = dens.is_some();
        let dens_len = if dens_enabled { n } else { 1 };
        let dens_zeros = vec![T::zero(); dens_len];
        let dens_r: Vec<T> = match dens {
            Some(state) => state.r.clone(),
            None => vec![T::zero(); 1],
        };

        let limits = GpuLimits::from_client(client);
        let wg_size = umap_workgroup_size(&limits);
        let (cubes_node, cubes_elem) = plan_grids(n, n_dim, wg_size, &limits)?;

        Ok(Self {
            embd: GpuTensor::from_slice(&embd_flat, vec![n, n_dim], client)?,
            m: GpuTensor::from_slice(&zeros, vec![n, n_dim], client)?,
            v: GpuTensor::from_slice(&zeros, vec![n, n_dim], client)?,
            node_grad: GpuTensor::from_slice(&zeros, vec![n, n_dim], client)?,

            node_edge_offsets: GpuTensor::from_slice(&csr.node_edge_offsets, vec![n + 1], client)?,
            csr_edge_idx: match dens_enabled {
                true => GpuTensor::from_slice(&csr.csr_edge_idx, vec![n_entries], client)?,
                false => GpuTensor::from_slice(&[0u32], vec![1], client)?,
            },
            csr_other_node: GpuTensor::from_slice(&csr.csr_other_node, vec![n_entries], client)?,

            rates: GpuTensor::from_slice(&csr.firing_rates(), vec![n_entries], client)?,

            has_update: GpuTensor::from_slice(&vec![0u32; n], vec![n], client)?,
            neg_total: GpuTensor::from_slice(&vec![0u32; n], vec![n], client)?,
            plane_rows: plane_partitions(wg_size, &limits).is_some(),
            neg_window: {
                let n_windows = n.div_ceil(NEG_WINDOW_NODES as usize);
                n.div_ceil(n_windows) as u32
            },

            grad_norm_partial: GpuTensor::from_slice(&vec![T::zero(); n], vec![n], client)?,

            dens_enabled,
            dens_r: GpuTensor::from_slice(&dens_r, vec![dens_len], client)?,
            dens_re: GpuTensor::from_slice(&dens_zeros, vec![dens_len], client)?,
            dens_phi_sum: GpuTensor::from_slice(&dens_zeros, vec![dens_len], client)?,
            dens_weight: GpuTensor::from_slice(&dens_zeros, vec![dens_len], client)?,
            mu: match dens_enabled {
                true => GpuTensor::from_slice(&csr.mu, vec![n_edges], client)?,
                false => GpuTensor::from_slice(&[T::zero()], vec![1], client)?,
            },

            n,
            n_dim,
            n_edges,
            n_epochs,
            wg_size,
            cubes_node,
            cubes_elem,
        })
    }
}

///////////////////////
// Density (densMAP) //
///////////////////////

/// Embedding local radii for densMAP. One thread per node.
///
/// Walks the node's full CSR slice, ignoring the edge sampling schedule: the
/// radii are a property of the whole graph, and the reference recomputes them
/// over every edge each epoch. Writes `dens_re[node] = log(eps + sum phi*dsq /
/// sum phi)` and `dens_phi_sum[node]`. No atomics, no shared memory, so the
/// same grid mapping as `umap_grad_accum` works unchanged.
///
/// ### Params
///
/// * `embd` - Current embedding `[n, n_dim]`
/// * `node_edge_offsets` - CSR row pointers `[n + 1]`
/// * `csr_other_node` - CSR other-endpoint indices `[2 * n_edges]`
/// * `dens_re` - Per-node log radius output `[n]`, overwritten
/// * `dens_phi_sum` - Per-node kernel sum output `[n]`, overwritten
/// * `n` - Number of nodes
/// * `n_dim` - Embedding dimensionality
/// * `a`, `b` - UMAP curve parameters
/// * `dens_eps` - Additive shift inside the log
/// * `tiny` - Floor on the kernel sum, for nodes left isolated by edge pruning
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimensionality; comptime, matches `n_dim`. Loops
///   over it are `#[unroll]`ed. The crate targets 2D embeddings; a large
///   `n_dim` would pay for this in code size
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> node
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn umap_dens_radii<F: Float + CubeElement + LaunchArg>(
    embd: &Tensor<F>,
    node_edge_offsets: &Tensor<u32>,
    csr_other_node: &Tensor<u32>,
    dens_re: &mut Tensor<F>,
    dens_phi_sum: &mut Tensor<F>,
    n: u32,
    n_dim: u32,
    a: F,
    b: F,
    dens_eps: F,
    tiny: F,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
) {
    let node = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if node >= n {
        terminate!();
    }

    let base_self = node * n_dim;
    let start = node_edge_offsets[node as usize];
    let end = node_edge_offsets[(node + 1u32) as usize];

    let mut sum_sq = F::new(0.0_f32);
    let mut sum_phi = F::new(0.0_f32);

    let mut pos = start;
    while pos < end {
        let other = csr_other_node[pos as usize];
        let base_other = other * n_dim;

        let mut dist_sq = F::new(0.0_f32);
        #[unroll]
        for d in 0..n_dim_ct {
            let diff = embd[(base_self + d) as usize] - embd[(base_other + d) as usize];
            dist_sq += diff * diff;
        }

        let dist_sq_b = F::powf(dist_sq, b);
        let phi = F::new(1.0_f32) / (F::new(1.0_f32) + a * dist_sq_b);

        sum_sq += phi * dist_sq;
        sum_phi += phi;

        pos += 1u32;
    }

    let mut denom = sum_phi;
    if denom < tiny {
        denom = tiny;
    }

    dens_re[node as usize] = F::ln(dens_eps + sum_sq / denom);
    dens_phi_sum[node as usize] = sum_phi;
}

/// Per-node correlation sensitivity for densMAP. One thread per node.
///
/// `weight[i] = r[i] - cov * (re[i] - re_mean) / re_std^2`. The three scalars
/// come from the host, which computes them in `f64` after reading `dens_re`
/// back; doing the reduction on device would mean summing `n` log-radii in
/// `f32`, and this is exactly the subtract-the-mean pattern that loses all its
/// significant digits there.
///
/// ### Params
///
/// * `dens_r` - Z-scored original log radii `[n]`
/// * `dens_re` - Embedding log radii `[n]`
/// * `dens_weight` - Output `[n]`, overwritten
/// * `n` - Number of nodes
/// * `re_mean` - Mean of `dens_re`
/// * `inv_var` - `1 / re_std^2`
/// * `cov` - Sample covariance of `dens_re` with `dens_r`
/// * `wg_size` - Workgroup size; comptime
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> node
#[cube(launch_unchecked)]
pub fn umap_dens_weights<F: Float + CubeElement + LaunchArg>(
    dens_r: &Tensor<F>,
    dens_re: &Tensor<F>,
    dens_weight: &mut Tensor<F>,
    n: u32,
    re_mean: F,
    inv_var: F,
    cov: F,
    #[comptime] wg_size: u32,
) {
    let node = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if node >= n {
        terminate!();
    }

    dens_weight[node as usize] =
        dens_r[node as usize] - cov * (dens_re[node as usize] - re_mean) * inv_var;
}

//////////
// Hash //
//////////

/// High 32 bits of the 64-bit product `a * b`, from 16-bit limbs (WGSL has
/// no `u64`).
///
/// ### Params
///
/// * `a`, `b` - Factors
///
/// ### Returns
///
/// `(a * b) >> 32`.
#[cube]
pub(crate) fn mul_hi(a: u32, b: u32) -> u32 {
    let mask = 0xffffu32;
    let a_lo = a & mask;
    let a_hi = a >> 16u32;
    let b_lo = b & mask;
    let b_hi = b >> 16u32;
    let lo_lo = a_lo * b_lo;
    let hi_lo = a_hi * b_lo;
    let lo_hi = a_lo * b_hi;
    let cross = (lo_lo >> 16u32) + (hi_lo & mask) + (lo_hi & mask);
    a_hi * b_hi + (hi_lo >> 16u32) + (lo_hi >> 16u32) + (cross >> 16u32)
}

/// Device twin of [`crate::training::umap_csr::hash32`]: Wellons' lowbias32 on wrapping `u32`.
///
/// ### Params
///
/// * `x` - Input
///
/// ### Returns
///
/// The hash.
#[cube]
pub(crate) fn hash32_gpu(x: u32) -> u32 {
    let mut h = x;
    h ^= h >> 16u32;
    h *= 0x7feb_352du32;
    h ^= h >> 15u32;
    h *= 0x846c_a68bu32;
    h ^ (h >> 16u32)
}

/// Negatives an edge draws at this firing: `neg_rate`, one fewer at its
/// first. Device twin of the CPU's `negatives_for_firing` with a whole
/// `neg_rate`.
///
/// ### Params
///
/// * `epoch` - Current epoch
/// * `rate` - Fixed-point firing rate of the edge
/// * `lo` - `epoch * rate`, wrapping
/// * `neg_rate` - Negatives per firing
///
/// ### Returns
///
/// The negative count.
#[cube]
fn negatives_at_firing(epoch: u32, rate: u32, lo: u32, neg_rate: u32) -> u32 {
    let k = (mul_hi(epoch, rate) << 1u32) | (lo >> 31u32);
    let mut c = neg_rate;
    if k == 1u32 && neg_rate > 0u32 {
        c -= 1u32;
    }
    c
}

/////////////
// Kernels //
/////////////

/// Per-node gradient accumulation. One thread per node.
///
/// Each thread walks its CSR slice, pulls the node towards every neighbour
/// whose edge fires this epoch, then draws its negatives as one Weyl
/// sequence: the same stateless samples as the CPU's
/// `optimise_embedding_adam_parallel`. An edge fires when the fractional part
/// of `epoch * rate` drops below `rate`; its `k`th firing draws
/// `neg_sample_rate` negatives (one fewer at the first), counted from the
/// lower endpoint only, so each undirected edge draws once. Only negatives
/// below `neg_hi` are gathered here (see `NEG_WINDOW_NODES`). Writes
/// `node_grad[node]` in full, the negative count to `neg_total[node]`, and
/// sets `has_update[node]` to `1` iff at least one edge fired. No atomics, no
/// shared memory, no schedule state.
///
/// ### Params
///
/// * `embd` - Current embedding `[n, n_dim]`
/// * `node_edge_offsets` - CSR row pointers `[n + 1]`
/// * `csr_edge_idx` - CSR edge index per entry; densMAP only
/// * `csr_other_node` - CSR other-endpoint indices `[2 * n_edges]`
/// * `rates` - Fixed-point firing rate per CSR entry `[2 * n_edges]`
/// * `node_grad` - Per-node gradient output `[n, n_dim]`
/// * `has_update` - Per-node active flag output `[n]`
/// * `n` - Number of nodes
/// * `n_dim` - Embedding dimensionality
/// * `epoch` - Current epoch
/// * `key` - Negative-sample hash key, from `negative_hash_key`
/// * `neg_rate` - Negatives per firing
/// * `neg_hi` - Negatives below it are gathered here: `n` with a single
///   target window, `0` when `umap_neg_window` draws them all
/// * `neg_total` - Negatives per node output `[n]`, for `umap_neg_window`
/// * `a`, `b` - UMAP curve parameters
/// * `two_a_b` - Precomputed `2 * a * b`
/// * `two_gamma_b` - Precomputed `2 * gamma * b`
/// * `clip_val` - Symmetric clamp on the repulsive gradient coefficient
/// * `rep_eps` - Additive epsilon on repulsive `dist_sq`
/// * `dist_sq_threshold` - Below this, attractive gradient is skipped
/// * `mu` - Graph weight per edge `[n_edges]`; densMAP only
/// * `dens_re` - Embedding log radii `[n]`; densMAP only
/// * `dens_phi_sum` - Per-node kernel sums `[n]`; densMAP only
/// * `dens_weight` - Per-node correlation sensitivities `[n]`; densMAP only
/// * `dens_coeff` - `lambda * mu_tot / (re_std * (n - 1))`; densMAP only
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimensionality; comptime, matches `n_dim`. Loops
///   over it are `#[unroll]`ed, which keeps the per-thread `grad` array
///   constant-indexed and therefore register-resident. The crate targets 2D
///   embeddings; a large `n_dim` would pay for this in code size
/// * `dens_enabled` - Whether to add the densMAP term; comptime, so plain UMAP
///   compiles to a kernel with none of the density code and never touches the
///   four dummy density bindings
/// * `plane_rows` - Walk the CSR one row per plane, lanes striding the row's
///   entries, so the CSR reads coalesce; comptime. Needs a fixed plane size
///   dividing `wg_size` and no density term
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> node
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn umap_grad_accum<F: Float + CubeElement + LaunchArg>(
    embd: &Tensor<F>,
    node_edge_offsets: &Tensor<u32>,
    csr_edge_idx: &Tensor<u32>,
    csr_other_node: &Tensor<u32>,
    rates: &Tensor<u32>,
    node_grad: &mut Tensor<F>,
    has_update: &mut Tensor<u32>,
    n: u32,
    n_dim: u32,
    epoch: u32,
    key: u32,
    neg_rate: u32,
    neg_hi: u32,
    neg_total: &mut Tensor<u32>,
    a: F,
    b: F,
    two_a_b: F,
    two_gamma_b: F,
    clip_val: F,
    rep_eps: F,
    dist_sq_threshold: F,
    mu: &Tensor<F>,
    dens_re: &Tensor<F>,
    dens_phi_sum: &Tensor<F>,
    dens_weight: &Tensor<F>,
    dens_coeff: F,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
    #[comptime] dens_enabled: bool,
    #[comptime] plane_rows: bool,
) {
    let node = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    let base_self = node * n_dim;
    let zero = F::new(0.0_f32);
    let two = F::new(2.0_f32);

    let mut grad = Array::<F>::new(n_dim_ct as usize);
    #[unroll]
    for d in 0..n_dim_ct {
        grad[d as usize] = zero;
    }

    let mut active = 0u32;
    let mut total = 0u32;
    if plane_rows {
        // one row at a time per plane: the lanes stride the row's entries so
        // the CSR reads are coalesced, and lane r keeps row r. Every lane
        // takes part, so nodes past `n` stop only after the walk.
        let mut own = Array::<F>::new(n_dim_ct as usize);
        #[unroll]
        for d in 0..n_dim_ct {
            own[d as usize] = zero;
        }
        if node < n {
            #[unroll]
            for d in 0..n_dim_ct {
                own[d as usize] = embd[(base_self + d) as usize];
            }
        }
        if epoch >= 1u32 {
            let lane = UNIT_POS_PLANE;
            let row0 = node - lane;
            let mut rs = Array::<F>::new(n_dim_ct as usize);
            let mut acc = Array::<F>::new(n_dim_ct as usize);
            let mut po = Array::<F>::new(n_dim_ct as usize);
            for r in 0..PLANE_DIM {
                let row = row0 + r;
                if row >= n {
                    break;
                }
                #[unroll]
                for d in 0..n_dim_ct {
                    rs[d as usize] = plane_shuffle(own[d as usize], r);
                    acc[d as usize] = zero;
                }
                let mut cnt = 0u32;
                let mut act = 0u32;
                let row_end = node_edge_offsets[(row + 1u32) as usize];
                let mut pos = node_edge_offsets[row as usize] + lane;
                while pos < row_end {
                    let rate = rates[pos as usize];
                    let lo = epoch * rate;
                    if (lo & 0x7fff_ffffu32) < rate {
                        act = 1u32;
                        let other = csr_other_node[pos as usize];
                        let base_other = other * n_dim;
                        let mut dist_sq = zero;
                        #[unroll]
                        for d in 0..n_dim_ct {
                            po[d as usize] = embd[(base_other + d) as usize];
                            let diff = rs[d as usize] - po[d as usize];
                            dist_sq += diff * diff;
                        }
                        if dist_sq >= dist_sq_threshold {
                            let dist_sq_b = F::powf(dist_sq, b);
                            let denom = F::new(1.0_f32) + a * dist_sq_b;
                            let grad_coeff = two_a_b * dist_sq_b / (dist_sq * denom);
                            #[unroll]
                            for d in 0..n_dim_ct {
                                acc[d as usize] +=
                                    two * grad_coeff * (po[d as usize] - rs[d as usize]);
                            }
                        }
                        if other > row {
                            cnt += negatives_at_firing(epoch, rate, lo, neg_rate);
                        }
                    }
                    pos += PLANE_DIM;
                }
                let row_total = plane_sum(cnt);
                let row_active = plane_max(act);
                #[unroll]
                for d in 0..n_dim_ct {
                    let g = plane_sum(acc[d as usize]);
                    if lane == r {
                        grad[d as usize] = g;
                    }
                }
                if lane == r {
                    total = row_total;
                    active = row_active;
                }
            }
        }
    } else if node < n {
        let start = node_edge_offsets[node as usize];
        let end = node_edge_offsets[(node + 1u32) as usize];
        if epoch >= 1u32 {
            let mut pos = start;
            while pos < end {
                let rate = rates[pos as usize];
                let lo = epoch * rate;
                if (lo & 0x7fff_ffffu32) < rate {
                    active = 1u32;
                    let other = csr_other_node[pos as usize];
                    let base_other = other * n_dim;

                    let mut dist_sq = F::new(0.0_f32);
                    #[unroll]
                    for d in 0..n_dim_ct {
                        let diff = embd[(base_self + d) as usize] - embd[(base_other + d) as usize];
                        dist_sq += diff * diff;
                    }

                    if dist_sq >= dist_sq_threshold {
                        let dist_sq_b = F::powf(dist_sq, b);
                        let denom = F::new(1.0_f32) + a * dist_sq_b;
                        let grad_coeff = two_a_b * dist_sq_b / (dist_sq * denom);

                        #[unroll]
                        for d in 0..n_dim_ct {
                            let delta =
                                embd[(base_other + d) as usize] - embd[(base_self + d) as usize];
                            grad[d as usize] += two * grad_coeff * delta;
                        }

                        // densMAP. The outer factor 2 mirrors the attractive term:
                        // this CSR walk visits each undirected edge once per endpoint,
                        // where the reference visits it from both COO directions.
                        // Signed along (y_self - y_other), opposite to the attractive
                        // delta, since this is ascent on the correlation.
                        if dens_enabled {
                            let edge_idx = csr_edge_idx[pos as usize];
                            let phi = F::new(1.0_f32) / denom;
                            let dphi_term = a * b * dist_sq_b / dist_sq * phi;
                            let common = F::new(1.0_f32) - b * (F::new(1.0_f32) - phi);

                            let dr_self = (phi / dens_phi_sum[node as usize])
                                * (common / F::exp(dens_re[node as usize]) + dphi_term);
                            let dr_other = (phi / dens_phi_sum[other as usize])
                                * (common / F::exp(dens_re[other as usize]) + dphi_term);

                            let cor = dens_coeff
                                * (dens_weight[node as usize] * dr_self
                                    + dens_weight[other as usize] * dr_other)
                                / mu[edge_idx as usize];
                            let two_cor = two * cor;

                            #[unroll]
                            for d in 0..n_dim_ct {
                                let delta = embd[(base_self + d) as usize]
                                    - embd[(base_other + d) as usize];
                                let mut g = two_cor * delta;
                                if g > clip_val {
                                    g = clip_val;
                                }
                                if g < -clip_val {
                                    g = -clip_val;
                                }
                                grad[d as usize] += two * g;
                            }
                        }
                    }
                    // negatives once per undirected edge, from its lower endpoint
                    if other > node {
                        total += negatives_at_firing(epoch, rate, lo, neg_rate);
                    }
                }
                pos += 1u32;
            }
        }
    }
    if node >= n {
        terminate!();
    }

    repulse_window::<F>(
        embd,
        &mut grad,
        node,
        base_self,
        total,
        n,
        n_dim,
        epoch,
        key,
        0u32,
        neg_hi,
        a,
        b,
        two_gamma_b,
        clip_val,
        rep_eps,
        n_dim_ct,
    );

    #[unroll]
    for d in 0..n_dim_ct {
        node_grad[(base_self + d) as usize] = grad[d as usize];
    }
    has_update[node as usize] = active;
    neg_total[node as usize] = total;
}

/// Repulsion from the node's negatives that land in the window `[lo, hi)`.
///
/// Replays the node's whole Weyl sequence for the epoch, the same draws as the
/// CPU's `optimise_embedding_adam_parallel`, but gathers only the targets in
/// the window. Splitting the target range into windows over several launches
/// keeps each launch's random gathers inside a slice of the embedding small
/// enough to stay cache-resident; the draws themselves cost a hash and a
/// multiply each.
///
/// ### Params
///
/// * `embd` - Current embedding `[n, n_dim]`
/// * `grad` - The node's gradient, accumulated in place
/// * `node` - Node index
/// * `base_self` - `node * n_dim`
/// * `total` - Negatives the node draws this epoch
/// * `n` - Number of nodes
/// * `n_dim` - Embedding dimensionality
/// * `epoch` - Current epoch
/// * `key` - Negative-sample hash key
/// * `lo`, `hi` - Target window
/// * `a`, `b` - UMAP curve parameters
/// * `two_gamma_b` - Precomputed `2 * gamma * b`
/// * `clip_val` - Upper clamp on the repulsive gradient coefficient
/// * `rep_eps` - Additive epsilon on repulsive `dist_sq`
/// * `n_dim_ct` - Embedding dimensionality; comptime
#[cube]
#[allow(clippy::too_many_arguments)]
fn repulse_window<F: Float + CubeElement>(
    embd: &Tensor<F>,
    grad: &mut Array<F>,
    node: u32,
    base_self: u32,
    total: u32,
    n: u32,
    n_dim: u32,
    epoch: u32,
    key: u32,
    lo: u32,
    hi: u32,
    a: F,
    b: F,
    two_gamma_b: F,
    clip_val: F,
    rep_eps: F,
    #[comptime] n_dim_ct: u32,
) {
    let mut x = hash32_gpu(hash32_gpu(key ^ node) ^ epoch);
    let mut q = 0u32;
    while q < total {
        x += 0x9e37_79b9u32;
        let k = mul_hi(x, n);
        if k != node && k >= lo && k < hi {
            let base_k = k * n_dim;
            let mut dist_sq_k = F::new(0.0_f32);
            #[unroll]
            for d in 0..n_dim_ct {
                let diff = embd[(base_self + d) as usize] - embd[(base_k + d) as usize];
                dist_sq_k += diff * diff;
            }
            let dist_sq_safe = dist_sq_k + rep_eps;
            let dist_sq_b = F::powf(dist_sq_safe, b);
            let denom = dist_sq_safe * (F::new(1.0_f32) + a * dist_sq_b);
            let mut grad_coeff = two_gamma_b / denom;
            if grad_coeff > clip_val {
                grad_coeff = clip_val;
            }
            #[unroll]
            for d in 0..n_dim_ct {
                let delta = embd[(base_self + d) as usize] - embd[(base_k + d) as usize];
                grad[d as usize] += grad_coeff * delta;
            }
        }
        q += 1u32;
    }
}

/// Repulsion for one negative-target window, added onto `node_grad`. One
/// thread per node; runs after `umap_grad_accum`, which wrote each node's
/// negative count to `neg_total`.
///
/// ### Params
///
/// * `embd` - Current embedding `[n, n_dim]`
/// * `neg_total` - Negatives per node this epoch `[n]`
/// * `node_grad` - Per-node gradient `[n, n_dim]`, accumulated in place
/// * `n` - Number of nodes
/// * `n_dim` - Embedding dimensionality
/// * `epoch` - Current epoch
/// * `key` - Negative-sample hash key
/// * `lo`, `hi` - Target window
/// * `a`, `b` - UMAP curve parameters
/// * `two_gamma_b` - Precomputed `2 * gamma * b`
/// * `clip_val` - Upper clamp on the repulsive gradient coefficient
/// * `rep_eps` - Additive epsilon on repulsive `dist_sq`
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimensionality; comptime, matches `n_dim`
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> node
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn umap_neg_window<F: Float + CubeElement + LaunchArg>(
    embd: &Tensor<F>,
    neg_total: &Tensor<u32>,
    node_grad: &mut Tensor<F>,
    n: u32,
    n_dim: u32,
    epoch: u32,
    key: u32,
    lo: u32,
    hi: u32,
    a: F,
    b: F,
    two_gamma_b: F,
    clip_val: F,
    rep_eps: F,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
) {
    let node = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if node >= n {
        terminate!();
    }
    let total = neg_total[node as usize];
    if total == 0u32 {
        terminate!();
    }
    let base_self = node * n_dim;
    let mut grad = Array::<F>::new(n_dim_ct as usize);
    #[unroll]
    for d in 0..n_dim_ct {
        grad[d as usize] = node_grad[(base_self + d) as usize];
    }
    repulse_window::<F>(
        embd,
        &mut grad,
        node,
        base_self,
        total,
        n,
        n_dim,
        epoch,
        key,
        lo,
        hi,
        a,
        b,
        two_gamma_b,
        clip_val,
        rep_eps,
        n_dim_ct,
    );
    #[unroll]
    for d in 0..n_dim_ct {
        node_grad[(base_self + d) as usize] = grad[d as usize];
    }
}

/// Adam moment update and embedding step. One thread per `(node, dim)` pair.
///
/// Skips nodes with `has_update == 0` (no active edge this epoch),
/// preserving their `m`, `v` and embedding state, matching the CPU
/// `optimise_embedding_adam_parallel`.
///
/// ### Params
///
/// * `node_grad` - Gradients `[n, n_dim]` from `umap_grad_accum`
/// * `has_update` - Per-node active flag `[n]`
/// * `m` - First Adam moment `[n, n_dim]`, updated in place
/// * `v` - Second Adam moment `[n, n_dim]`, updated in place
/// * `embd` - Embedding `[n, n_dim]`, updated in place
/// * `n_total` - `n * n_dim`
/// * `n_dim` - Embedding dimensionality
/// * `lr_alpha` - Fused `lr * (1 - epoch / n_epochs) * ad_scale`
/// * `epsc` - Bias-corrected `sqrt(1 - beta2^t) * eps`
/// * `one_minus_beta1` - `1 - beta1`
/// * `one_minus_beta2` - `1 - beta2`
/// * `wg_size` - Workgroup size; comptime
///
/// ### Grid mapping
///
/// * `ABSOLUTE_POS_X` -> flat `(node, dim)` index into the `[n * n_dim]`
///   buffers
#[cube(launch_unchecked)]
pub fn umap_adam_update<F: Float + CubeElement + LaunchArg>(
    node_grad: &Tensor<F>,
    has_update: &Tensor<u32>,
    m: &mut Tensor<F>,
    v: &mut Tensor<F>,
    embd: &mut Tensor<F>,
    n_total: u32,
    n_dim: u32,
    lr_alpha: F,
    epsc: F,
    one_minus_beta1: F,
    one_minus_beta2: F,
    #[comptime] wg_size: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if i >= n_total {
        terminate!();
    }

    let node = i / n_dim;
    if has_update[node as usize] == 0u32 {
        terminate!();
    }

    let g = node_grad[i as usize];

    let m_old = m[i as usize];
    let m_new = m_old + one_minus_beta1 * (g - m_old);
    m[i as usize] = m_new;

    let v_old = v[i as usize];
    let v_new = v_old + one_minus_beta2 * (g * g - v_old);
    v[i as usize] = v_new;

    embd[i as usize] += lr_alpha * m_new / (F::sqrt(v_new) + epsc);
}

/// Advance edge sampling cursors for edges that ticked this epoch. One
/// thread per edge.
///
/// ### Params
///
/// * `epochs_per_sample` - Sampling period per edge `[n_edges]`
/// * `epoch_of_next_sample` - Edge sampling cursors `[n_edges]`, advanced in
///   place for edges with `cursor <= epoch_f`
/// * `n_edges` - Number of unique undirected edges
/// * `epoch_f` - Current epoch as `F`
/// * `wg_size` - Workgroup size; comptime
///
/// ### Grid mapping
///
/// * `ABSOLUTE_POS_X` -> edge index
#[cube(launch_unchecked)]
pub fn umap_edge_schedule_update<F: Float + CubeElement + LaunchArg>(
    epochs_per_sample: &Tensor<F>,
    epoch_of_next_sample: &mut Tensor<F>,
    n_edges: u32,
    epoch_f: F,
    #[comptime] wg_size: u32,
) {
    let e = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if e >= n_edges {
        terminate!();
    }
    if epoch_of_next_sample[e as usize] <= epoch_f {
        epoch_of_next_sample[e as usize] += epochs_per_sample[e as usize];
    }
}

/// Per-node sum of squares of `node_grad`. One thread per node. Writes
/// `partial[node] = sum_d node_grad[node, d]^2`; the host sums the resulting
/// `[n]` buffer to get the squared global gradient norm. Used only for
/// progress logging; not part of the optimisation state.
///
/// ### Params
///
/// * `node_grad` - Per-node gradients `[n, n_dim]` from `umap_grad_accum`
/// * `partial` - Per-node sum-of-squares output `[n]`, overwritten
/// * `n` - Number of nodes
/// * `n_dim` - Embedding dimensionality
/// * `wg_size` - Workgroup size; comptime
/// * `n_dim_ct` - Embedding dimensionality; comptime, matches `n_dim`. Loops
///   over it are `#[unroll]`ed. The crate targets 2D embeddings; a large
///   `n_dim` would pay for this in code size
///
/// ### Grid mapping
///
/// * `(CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X` -> node
#[cube(launch_unchecked)]
pub fn umap_grad_norm_sq<F: Float + CubeElement>(
    node_grad: &Tensor<F>,
    partial: &mut Tensor<F>,
    n: u32,
    n_dim: u32,
    #[comptime] wg_size: u32,
    #[comptime] n_dim_ct: u32,
) {
    let node = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * wg_size + UNIT_POS_X;
    if node >= n {
        terminate!();
    }
    let base = node * n_dim;
    let mut acc = F::new(0.0_f32);
    #[unroll]
    for d in 0..n_dim_ct {
        let g = node_grad[(base + d) as usize];
        acc += g * g;
    }
    partial[node as usize] = acc;
}

//////////////
// Launcher //
//////////////

/// Dispatch `umap_grad_accum` for one epoch, then, with more than one
/// negative-target window, `umap_neg_window` once per window.
///
/// ### Params
///
/// * `client` - CubeCL compute client
/// * `state` - Device-resident optimiser state
/// * `params` - Adam and UMAP hyperparameters
/// * `epoch` - Current epoch index (0-based)
/// * `key` - Negative-sample hash key, from `negative_hash_key`
/// * `dens_coeff` - `lambda * mu_tot / (re_std * (n - 1))` when the density
///   term is live this epoch, `None` otherwise. Passing `None` selects the
///   comptime arm with no density code, which is also the only valid choice
///   when the density buffers are `[1]` dummies
pub fn launch_grad_accum<T>(
    client: &Client,
    state: &UmapGpuState<T>,
    params: &UmapOptimParams<T>,
    epoch: usize,
    key: u32,
    dens_coeff: Option<T>,
) where
    T: ManifoldsFloatGpu,
{
    let two = T::from(2.0).unwrap();
    let wg = state.wg_size;

    let dens_enabled = dens_coeff.is_some();
    let dens_coeff = dens_coeff.unwrap_or_else(T::zero);
    let n = state.n as u32;
    let window = state.neg_window;
    let fused = window >= n;
    let clip = T::from(GRAD_CLIP_VAL).unwrap();
    let rep_eps = T::from(GRAD_REP_EPS).unwrap();

    unsafe {
        umap_grad_accum::launch_unchecked::<T>(
            client,
            state.cubes_node.clone(),
            CubeDim::new_1d(wg),
            state.embd.into_tensor_arg(),
            state.node_edge_offsets.into_tensor_arg(),
            state.csr_edge_idx.into_tensor_arg(),
            state.csr_other_node.into_tensor_arg(),
            state.rates.into_tensor_arg(),
            state.node_grad.into_tensor_arg(),
            state.has_update.into_tensor_arg(),
            state.n as u32,
            state.n_dim as u32,
            epoch as u32,
            key,
            params.neg_sample_rate as u32,
            if fused { n } else { 0u32 },
            state.neg_total.into_tensor_arg(),
            params.a,
            params.b,
            two * params.a * params.b,
            two * params.gamma * params.b,
            clip,
            rep_eps,
            T::from(GRAD_DIST_SQ_THRESHOLD).unwrap(),
            state.mu.into_tensor_arg(),
            state.dens_re.into_tensor_arg(),
            state.dens_phi_sum.into_tensor_arg(),
            state.dens_weight.into_tensor_arg(),
            dens_coeff,
            wg,
            state.n_dim as u32,
            dens_enabled,
            state.plane_rows && !dens_enabled,
        );
    }

    let mut lo = if fused { n } else { 0u32 };
    while lo < n {
        let hi = lo.saturating_add(window).min(n);
        unsafe {
            umap_neg_window::launch_unchecked::<T>(
                client,
                state.cubes_node.clone(),
                CubeDim::new_1d(wg),
                state.embd.into_tensor_arg(),
                state.neg_total.into_tensor_arg(),
                state.node_grad.into_tensor_arg(),
                n,
                state.n_dim as u32,
                epoch as u32,
                key,
                lo,
                hi,
                params.a,
                params.b,
                two * params.gamma * params.b,
                clip,
                rep_eps,
                wg,
                state.n_dim as u32,
            );
        }
        lo = hi;
    }
}

/// Refresh the densMAP radii and weights for one epoch.
///
/// Runs `umap_dens_radii`, reads `dens_re` back to compute the correlation
/// statistics in `f64` on the host, then runs `umap_dens_weights` to write the
/// per-node sensitivities back onto the device. The readback is a hard sync,
/// but it only happens over the final `frac` of the run, and doing the
/// reduction on device would mean summing `n` log-radii in `f32`.
///
/// ### Params
///
/// * `client` - CubeCL compute client
/// * `state` - Device-resident optimiser state
/// * `params` - Adam and UMAP hyperparameters, for `a` and `b`
/// * `dens` - Constant density state
///
/// ### Returns
///
/// `dens_coeff`, ready to hand to [`launch_grad_accum`]. Propagates any
/// readback error from `GpuTensor::read`.
pub fn launch_dens_update<T>(
    client: &Client,
    state: &UmapGpuState<T>,
    params: &UmapOptimParams<T>,
    dens: &DensState<T>,
) -> Result<T, ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    let wg = state.wg_size;

    unsafe {
        umap_dens_radii::launch_unchecked::<T>(
            client,
            state.cubes_node.clone(),
            CubeDim::new_1d(wg),
            state.embd.into_tensor_arg(),
            state.node_edge_offsets.into_tensor_arg(),
            state.csr_other_node.into_tensor_arg(),
            state.dens_re.into_tensor_arg(),
            state.dens_phi_sum.into_tensor_arg(),
            state.n as u32,
            state.n_dim as u32,
            params.a,
            params.b,
            T::from(DENS_EPS).unwrap(),
            T::epsilon(),
            wg,
            state.n_dim as u32,
        );
    }

    let re = state.dens_re.clone().read(client)?;
    let (re_mean, re_std, cov) = correlation_stats(&re, &dens.r, dens.params.var_shift);

    unsafe {
        umap_dens_weights::launch_unchecked::<T>(
            client,
            state.cubes_node.clone(),
            CubeDim::new_1d(wg),
            state.dens_r.into_tensor_arg(),
            state.dens_re.into_tensor_arg(),
            state.dens_weight.into_tensor_arg(),
            state.n as u32,
            re_mean,
            T::one() / (re_std * re_std),
            cov,
            wg,
        );
    }

    let denom = T::from_usize(state.n.saturating_sub(1).max(1)).unwrap();
    Ok(dens.params.lambda * dens.mu_tot / (re_std * denom))
}

/// Dispatch `umap_adam_update` for one epoch. Computes the per-epoch Adam
/// bias-correction and learning-rate schedule on the host and passes them as
/// scalars.
///
/// ### Params
///
/// * `client` - CubeCL compute client
/// * `state` - Device-resident optimiser state
/// * `params` - Adam and UMAP hyperparameters
/// * `epoch` - Current epoch index (0-based)
pub fn launch_adam_update<T>(
    client: &Client,
    state: &UmapGpuState<T>,
    params: &UmapOptimParams<T>,
    epoch: usize,
) where
    T: ManifoldsFloatGpu,
{
    let one = T::one();
    let n_total = (state.n * state.n_dim) as u32;
    let wg = state.wg_size;
    let (lr_alpha, epsc) = adam_epoch_scalars(params, epoch, state.n_epochs);

    unsafe {
        umap_adam_update::launch_unchecked::<T>(
            client,
            state.cubes_elem.clone(),
            CubeDim::new_1d(wg),
            state.node_grad.into_tensor_arg(),
            state.has_update.into_tensor_arg(),
            state.m.into_tensor_arg(),
            state.v.into_tensor_arg(),
            state.embd.into_tensor_arg(),
            n_total,
            state.n_dim as u32,
            lr_alpha,
            epsc,
            one - params.beta1,
            one - params.beta2,
            wg,
        );
    }
}

/// Dispatch `umap_grad_norm_sq`, read the `[n]` partial buffer back and
/// finish the reduction on the host. Synchronous: the readback flushes the
/// command queue, so this should only be called on logging epochs. Reads
/// `state.node_grad` as populated by the most recent `umap_grad_accum`
/// launch; the subsequent `umap_adam_update` does not touch `node_grad`, so
/// calling this after the full per-epoch triple is fine.
///
/// ### Params
///
/// * `client` - CubeCL compute client
/// * `state` - Device-resident optimiser state
///
/// ### Returns
///
/// Global gradient norm `sqrt(sum_{node, d} node_grad[node, d]^2)` on
/// success. Propagates any readback error from `GpuTensor::read`.
pub fn launch_grad_norm<T>(client: &Client, state: &UmapGpuState<T>) -> Result<T, ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    let wg = state.wg_size;

    unsafe {
        umap_grad_norm_sq::launch_unchecked::<T>(
            client,
            state.cubes_node.clone(),
            CubeDim::new_1d(wg),
            state.node_grad.into_tensor_arg(),
            state.grad_norm_partial.into_tensor_arg(),
            state.n as u32,
            state.n_dim as u32,
            wg,
            state.n_dim as u32,
        );
    }

    let partial = state.grad_norm_partial.clone().read(client)?;
    let sum_sq = partial.iter().copied().fold(T::zero(), |a, b| a + b);
    Ok(num_traits::Float::sqrt(sum_sq))
}

//////////
// Main //
//////////

/// Run the full UMAP Adam optimisation on the GPU. Mirrors
/// `optimise_embedding_adam_parallel` but device-resident throughout: state
/// is uploaded once, the gradient (one launch per negative window) and Adam
/// steps run per epoch, and the embedding is read back once at the end.
///
/// Without densMAP and from `HILBERT_MIN_N` nodes, the nodes are relabelled
/// along a Hilbert curve over the initial layout before upload and mapped back
/// on readback. Same result in distribution, but the samples differ from an
/// unordered run at the same seed.
///
/// ### Params
///
/// * `embd` - Initial embedding `[n][n_dim]`, modified in place with the
///   optimised coordinates on return
/// * `graph` - Adjacency-list representation of the symmetrised UMAP graph.
///   Self-loops are silently dropped. Each entry is its own edge, so a
///   weight that differs between `(i, j)` and `(j, i)` applies as given in
///   each direction
/// * `params` - Adam and UMAP hyperparameters
/// * `device` - CubeCL runtime device
/// * `seed` - Random seed for negative sampling, hashed to a `u32` key
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `Ok(())` on success; the optimised embedding is written back into `embd`
/// in place. `ManifoldsError::NoData` if `embd` is empty;
/// `ManifoldsError::NoGraphEdges` if the CSR graph has no surviving edges.
pub fn optimise_embedding_adam_gpu<T>(
    embd: &mut [Vec<T>],
    graph: &[Vec<(usize, T)>],
    params: &UmapOptimParams<T>,
    dens: Option<&DensState<T>>,
    device: Device,
    seed: u64,
    verbose: usize,
) -> Result<(), ManifoldsError>
where
    T: ManifoldsFloatGpu,
{
    let n = embd.len();
    let n_epochs = params.epochs(n);
    if n == 0 {
        return Err(ManifoldsError::NoData);
    }
    let n_dim = embd[0].len();
    let verbosity = parse_verbosity_level(verbose);

    // Relabel nodes along a Hilbert curve over the starting layout, so graph
    // neighbours sit close in memory and the attraction gathers hit cache.
    // densMAP state is indexed in the input labels, so it keeps them.
    let order = (dens.is_none() && n_dim >= 2 && n >= HILBERT_MIN_N).then(|| hilbert_order(embd));
    let rank = order.as_ref().map(|order| {
        let mut rank = vec![0usize; n];
        for (new, &old) in order.iter().enumerate() {
            rank[old] = new;
        }
        rank
    });
    // one entry per directed edge, built in parallel; the sampling reads
    // nothing per undirected edge, as in `optimise_embedding_adam_parallel`
    let csr = UmapCsrGraph::from_entry_rows(n, |i| {
        let old = order.as_ref().map_or(i, |o| o[i]);
        let rank = rank.as_deref();
        graph[old]
            .iter()
            .map(move |&(j, w)| (rank.map_or(j, |r| r[j]), w))
    })?;
    drop(rank);
    let client = device.client();
    let state = match &order {
        Some(order) => {
            let embd_ordered: Vec<Vec<T>> = order.iter().map(|&old| embd[old].clone()).collect();
            UmapGpuState::<T>::upload(&embd_ordered, &csr, params, dens, &client)?
        }
        None => UmapGpuState::<T>::upload(embd, &csr, params, dens, &client)?,
    };
    drop(csr);

    let key = negative_hash_key(seed);

    for epoch in 0..n_epochs {
        // densMAP: refresh the radii and weights before the gradient pass, so
        // both read the same embedding
        let dens_coeff = match dens {
            Some(state_dens) if state_dens.is_active(epoch, n_epochs) => {
                Some(launch_dens_update(&client, &state, params, state_dens)?)
            }
            _ => None,
        };

        launch_grad_accum(&client, &state, params, epoch, key, dens_coeff);
        launch_adam_update(&client, &state, params, epoch);

        if verbosity.normal_verbosity() && ((epoch + 1) % 50 == 0 || epoch + 1 == n_epochs) {
            // launches are async; without the sync the host races ahead and
            // prints every epoch before the device has run them
            sync_client(&client)?;
            print!("  Epoch {}/{}", epoch + 1, n_epochs);
            // the norm needs a readback, so it stays out of the normal path
            if verbosity.detailed_verbosity() {
                print!(" | grad norm = {:.2?}", launch_grad_norm(&client, &state)?);
            }
            println!();
        }
    }

    let final_flat = state.embd.read(&client)?;
    for (new, row) in final_flat.chunks_exact(n_dim).take(n).enumerate() {
        let old = order.as_ref().map_or(new, |o| o[new]);
        embd[old].copy_from_slice(row);
    }

    Ok(())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    // -- CPU / GPU host fixtures --

    type TriangleSetup = (Vec<Vec<f32>>, Vec<Vec<(usize, f32)>>, UmapOptimParams<f32>);

    // Symmetric triangle, weights (0,1)=1.0, (0,2)=0.5, (1,2)=1.0.
    fn triangle_graph() -> Vec<Vec<(usize, f64)>> {
        vec![
            vec![(1, 1.0), (2, 0.5)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(0, 0.5), (1, 1.0)],
        ]
    }

    fn triangle_setup() -> TriangleSetup {
        let embd = vec![vec![0.0_f32, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        let graph = vec![
            vec![(1_usize, 1.0_f32), (2, 0.5)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(0, 0.5), (1, 1.0)],
        ];
        let params = UmapOptimParams {
            a: 1.5,
            b: 0.9,
            lr: 1.0,
            gamma: 1.0,
            n_epochs: Some(10),
            neg_sample_rate: 5,
            min_dist: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-7,
        };
        (embd, graph, params)
    }

    fn build_state(
        device: &WgpuDevice,
    ) -> (
        Client,
        UmapCsrGraph<f32>,
        UmapOptimParams<f32>,
        UmapGpuState<f32>,
    ) {
        let client = <WgpuRuntime>::client(device);
        let (embd, graph, params) = triangle_setup();
        let csr = UmapCsrGraph::from_graph(&graph).unwrap();
        let state = UmapGpuState::<f32>::upload(&embd, &csr, &params, None, &client).unwrap();
        (client, csr, params, state)
    }

    fn try_device() -> Option<WgpuDevice> {
        let device = WgpuDevice::default();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            <WgpuRuntime>::client(&device);
        }))
        .ok()
        .map(|_| device)
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{}: length mismatch", ctx);
        for i in 0..got.len() {
            let d = (got[i] - want[i]).abs();
            assert!(
                d <= tol,
                "{}: elem {}: got {} want {} (diff {})",
                ctx,
                i,
                got[i],
                want[i],
                d,
            );
        }
    }

    // -- CSR --

    #[test]
    fn test_csr_triangle_layout() {
        let g = triangle_graph();
        let csr = UmapCsrGraph::<f64>::from_graph(&g).unwrap();

        assert_eq!(csr.n, 3);
        assert_eq!(csr.n_edges, 3);
        assert_eq!(csr.node_edge_offsets, vec![0, 2, 4, 6]);

        // Edge ordering: (0,1)=edge0, (0,2)=edge1, (1,2)=edge2.
        assert_eq!(csr.csr_edge_idx, vec![0, 1, 0, 2, 1, 2]);
        assert_eq!(csr.csr_other_node, vec![1, 2, 0, 2, 0, 1]);
    }

    #[test]
    fn test_csr_triangle_sampling_periods() {
        let g = triangle_graph();
        let csr = UmapCsrGraph::<f64>::from_graph(&g).unwrap();

        // max_weight = 1.0; epochs_per_sample = max_weight / w.
        assert_eq!(csr.epochs_per_sample, vec![1.0, 2.0, 1.0]);
    }

    // Invariant: degree accumulation must equal 2 * n_edges (each edge
    // contributes to two endpoints).
    #[test]
    fn test_csr_offsets_sum_to_2x_edges() {
        let g = triangle_graph();
        let csr = UmapCsrGraph::<f64>::from_graph(&g).unwrap();
        assert_eq!(
            *csr.node_edge_offsets.last().unwrap() as usize,
            2 * csr.n_edges
        );
    }

    #[test]
    fn test_csr_zero_nodes_error() {
        let g: Vec<Vec<(usize, f64)>> = vec![];
        assert!(matches!(
            UmapCsrGraph::<f64>::from_graph(&g),
            Err(ManifoldsError::NoData)
        ));
    }

    #[test]
    fn test_csr_no_edges_error() {
        let g: Vec<Vec<(usize, f64)>> = vec![vec![], vec![], vec![]];
        assert!(matches!(
            UmapCsrGraph::<f64>::from_graph(&g),
            Err(ManifoldsError::NoGraphEdges)
        ));
    }

    // Self-loops `(i, i, w)` must be dropped by the i < j filter.
    #[test]
    fn test_csr_drops_self_loops() {
        let g: Vec<Vec<(usize, f64)>> = vec![vec![(0, 1.0), (1, 1.0)], vec![(1, 1.0), (0, 1.0)]];
        let csr = UmapCsrGraph::<f64>::from_graph(&g).unwrap();
        assert_eq!(csr.n_edges, 1);
        assert_eq!(csr.csr_other_node, vec![1, 0]);
    }

    // Asymmetric input: only graph[0] specifies edges; still gets a valid CSR.
    #[test]
    fn test_csr_asymmetric_input() {
        let g: Vec<Vec<(usize, f64)>> = vec![vec![(1, 1.0), (2, 0.5)], vec![], vec![]];
        let csr = UmapCsrGraph::<f64>::from_graph(&g).unwrap();
        assert_eq!(csr.n_edges, 2);
        assert_eq!(csr.node_edge_offsets, vec![0, 2, 3, 4]);
    }

    // -- Upload / device state --

    #[test]
    fn test_embedding_roundtrip() {
        let Some(device) = try_device() else { return };
        let (client, _, _, state) = build_state(&device);
        let got = state.embd.clone().read(&client).unwrap();
        let want = vec![0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0];
        assert_eq!(got, want);
    }

    #[test]
    fn test_m_v_node_grad_zeroed() {
        let Some(device) = try_device() else { return };
        let (client, _, _, state) = build_state(&device);
        let zeros = vec![0.0_f32; state.n * state.n_dim];
        assert_eq!(state.m.clone().read(&client).unwrap(), zeros);
        assert_eq!(state.v.clone().read(&client).unwrap(), zeros);
        assert_eq!(state.node_grad.clone().read(&client).unwrap(), zeros);
    }

    #[test]
    fn test_csr_arrays_roundtrip() {
        let Some(device) = try_device() else { return };
        let (client, csr, _, state) = build_state(&device);
        assert_eq!(
            state.node_edge_offsets.clone().read(&client).unwrap(),
            csr.node_edge_offsets
        );
        assert_eq!(
            state.csr_other_node.clone().read(&client).unwrap(),
            csr.csr_other_node
        );
    }

    #[test]
    fn test_firing_rates_roundtrip() {
        let Some(device) = try_device() else { return };
        let (client, csr, _, state) = build_state(&device);
        assert_eq!(
            state.rates.clone().read(&client).unwrap(),
            csr.firing_rates()
        );
    }

    // n_dim != 2 must still work; tests the dim handling end-to-end.
    #[test]
    fn test_upload_3d_embedding() {
        let Some(device) = try_device() else { return };
        let client = <WgpuRuntime>::client(&device);
        let embd = vec![
            vec![0.0_f32, 1.0, 2.0],
            vec![3.0, 4.0, 5.0],
            vec![6.0, 7.0, 8.0],
        ];
        let (_, graph, mut params) = triangle_setup();
        params.n_epochs = Some(5);
        let csr = UmapCsrGraph::from_graph(&graph).unwrap();
        let state = UmapGpuState::<f32>::upload(&embd, &csr, &params, None, &client).unwrap();

        assert_eq!(state.n_dim, 3);
        let got = state.embd.clone().read(&client).unwrap();
        assert_eq!(got, vec![0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    // -- Gradient kernel --

    fn run_grad_kernel(
        device: &WgpuDevice,
        embd: &[Vec<f32>],
        graph: &[Vec<(usize, f32)>],
        params: &UmapOptimParams<f32>,
        epoch: usize,
        key: u32,
    ) -> (Vec<f32>, UmapCsrGraph<f32>) {
        let client = <WgpuRuntime>::client(device);
        let csr = UmapCsrGraph::from_graph(graph).unwrap();
        let state = UmapGpuState::<f32>::upload(embd, &csr, params, None, &client).unwrap();

        launch_grad_accum(&client, &state, params, epoch, key, None);

        let grad = state.node_grad.clone().read(&client).unwrap();
        (grad, csr)
    }

    // -- densMAP kernels --

    /// Build a density state whose original radii genuinely vary, so the
    /// correlation is well defined.
    fn dens_setup(n: usize) -> DensState<f32> {
        let r: Vec<f32> = (0..n).map(|i| i as f32 - (n as f32 - 1.0) / 2.0).collect();
        let norm = (r.iter().map(|x| x * x).sum::<f32>() / (n as f32 - 1.0)).sqrt();

        DensState {
            params: DensParams::new(Some(2.0_f32), Some(1.0), Some(0.1)),
            r: r.iter().map(|x| x / norm).collect(),
            mu_sum: vec![2.0_f32; n],
            mu_tot: 2.0 * n as f32,
        }
    }

    // The radii kernel against its host mirror. Attractive-side arithmetic
    // only, so this is tight.
    #[test]
    fn test_dens_radii_matches_cpu() {
        let Some(device) = try_device() else { return };
        let client = <WgpuRuntime>::client(&device);
        let (embd, graph, params) = triangle_setup();

        let csr = UmapCsrGraph::from_graph(&graph).unwrap();
        let dens = dens_setup(embd.len());
        let state =
            UmapGpuState::<f32>::upload(&embd, &csr, &params, Some(&dens), &client).unwrap();

        launch_dens_update(&client, &state, &params, &dens).unwrap();

        let got_re = state.dens_re.clone().read(&client).unwrap();
        let got_phi = state.dens_phi_sum.clone().read(&client).unwrap();

        let embd_flat: Vec<f32> = embd.iter().flatten().copied().collect();
        let (want_re, want_phi) = cpu_dens_radii(&embd_flat, &csr, embd[0].len(), &params);

        assert_close(&got_re, &want_re, 1e-5, "dens-re");
        assert_close(&got_phi, &want_phi, 1e-5, "dens-phi-sum");
    }

    // The full density gradient path against its host mirror. Negatives off so
    // the only difference from the plain kernel is the density term.
    #[test]
    fn test_grad_with_density_matches_cpu() {
        let Some(device) = try_device() else { return };
        let client = <WgpuRuntime>::client(&device);
        let (embd, graph, mut params) = triangle_setup();
        params.neg_sample_rate = 0;

        let csr = UmapCsrGraph::from_graph(&graph).unwrap();
        let dens = dens_setup(embd.len());
        let state =
            UmapGpuState::<f32>::upload(&embd, &csr, &params, Some(&dens), &client).unwrap();

        let epoch = 5;
        let coeff = launch_dens_update(&client, &state, &params, &dens).unwrap();
        launch_grad_accum(&client, &state, &params, epoch, 42, Some(coeff));

        let got = state.node_grad.clone().read(&client).unwrap();

        // rebuild the same intermediate state on the host
        let embd_flat: Vec<f32> = embd.iter().flatten().copied().collect();
        let (re, phi_sum) = cpu_dens_radii(&embd_flat, &csr, embd[0].len(), &params);
        let (re_mean, re_std, cov) = correlation_stats(&re, &dens.r, dens.params.var_shift);
        let inv_var = 1.0 / (re_std * re_std);
        let weight: Vec<f32> = dens
            .r
            .iter()
            .zip(re.iter())
            .map(|(&r, &e)| r - cov * (e - re_mean) * inv_var)
            .collect();
        let denom = (csr.n.saturating_sub(1).max(1)) as f32;
        let cpu_dens = CpuDensRef {
            re,
            phi_sum,
            weight,
            coeff: dens.params.lambda * dens.mu_tot / (re_std * denom),
        };

        let want = cpu_grad_accum(
            &embd_flat,
            &csr,
            embd[0].len(),
            epoch,
            42,
            params.neg_sample_rate,
            &params,
            Some(&cpu_dens),
        );

        assert_close(&got, &want, 1e-4, "with-density");

        // and it must actually differ from the plain gradient, otherwise the
        // comptime arm silently compiled the density code away
        let (plain, _) = run_grad_kernel(&device, &embd, &graph, &params, epoch, 42);
        let max_diff = got
            .iter()
            .zip(plain.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-6,
            "density term had no effect on the gradient (max diff {max_diff})"
        );
    }

    // Nothing fires at epoch 0, so the gradient is zero.
    #[test]
    fn test_grad_empty_epoch() {
        let Some(device) = try_device() else { return };
        let (embd, graph, params) = triangle_setup();

        let (got, _) = run_grad_kernel(&device, &embd, &graph, &params, 0, 42);
        assert_eq!(got, vec![0.0_f32; embd.len() * embd[0].len()]);
    }

    // Attractive only. neg_sample_rate = 0 + an epoch that activates every
    // edge. Bit-exact equality with the CPU reference: each node accumulates
    // serially in the same order on both sides, with no FP reordering.
    #[test]
    fn test_grad_attractive_only_bit_exact() {
        let Some(device) = try_device() else { return };
        let (embd, graph, mut params) = triangle_setup();
        params.neg_sample_rate = 0;

        // max_weight is 1.0, so epochs_per_sample <= 2.0; epoch 5 fires the
        // period-1 edges.
        let epoch = 5;
        let (got, csr) = run_grad_kernel(&device, &embd, &graph, &params, epoch, 42);

        let embd_flat: Vec<f32> = embd.iter().flatten().copied().collect();
        let want = cpu_grad_accum(
            &embd_flat,
            &csr,
            embd[0].len(),
            epoch,
            42,
            params.neg_sample_rate,
            &params,
            None,
        );

        assert_close(&got, &want, 0.0, "attractive-only");
    }

    // With negatives, matched hash. FP-tolerant: powf and FMAs may compile
    // differently on GPU.
    #[test]
    fn test_grad_with_negatives_matches_cpu() {
        let Some(device) = try_device() else { return };
        let (embd, graph, params) = triangle_setup();

        let epoch = 5;
        let (got, csr) = run_grad_kernel(&device, &embd, &graph, &params, epoch, 42);

        let embd_flat: Vec<f32> = embd.iter().flatten().copied().collect();
        let want = cpu_grad_accum(
            &embd_flat,
            &csr,
            embd[0].len(),
            epoch,
            42,
            params.neg_sample_rate,
            &params,
            None,
        );

        assert_close(&got, &want, 1e-4, "with-negatives");
    }

    // 100 nodes over several planes, uneven degrees and weights, so the
    // plane walk hits rows longer than a plane, empty firings and the
    // partial last plane.
    #[test]
    fn test_grad_multi_plane_matches_cpu() {
        let Some(device) = try_device() else { return };
        let (_, _, params) = triangle_setup();
        let n = 100;
        let embd: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let t = i as f32 * 0.37;
                vec![t.cos() * (1.0 + i as f32 * 0.05), t.sin() * 2.0]
            })
            .collect();
        let mut graph: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for i in 0..n {
            let deg = 1 + (i * 7) % 40;
            for s in 1..=deg {
                let j = (i + s * 3) % n;
                if j == i || graph[i].iter().any(|&(k, _)| k == j) {
                    continue;
                }
                let w = 0.1 + ((i * 31 + j * 17) % 10) as f32 / 10.0;
                graph[i].push((j, w));
                graph[j].push((i, w));
            }
        }
        for row in &mut graph {
            row.sort_by_key(|&(j, _)| j);
        }

        for epoch in [1, 3, 7] {
            let (got, csr) = run_grad_kernel(&device, &embd, &graph, &params, epoch, 42);
            let embd_flat: Vec<f32> = embd.iter().flatten().copied().collect();
            let want = cpu_grad_accum(
                &embd_flat,
                &csr,
                2,
                epoch,
                42,
                params.neg_sample_rate,
                &params,
                None,
            );
            assert_close(&got, &want, 1e-3, "multi-plane");
        }
    }

    // One-node target windows, so every negative goes through its own
    // `umap_neg_window` launch.
    #[test]
    fn test_grad_negative_windows_match_cpu() {
        let Some(device) = try_device() else { return };
        let (embd, graph, params) = triangle_setup();
        let client = <WgpuRuntime>::client(&device);
        let csr = UmapCsrGraph::from_graph(&graph).unwrap();
        let mut state = UmapGpuState::<f32>::upload(&embd, &csr, &params, None, &client).unwrap();
        state.neg_window = 1;

        let epoch = 5;
        launch_grad_accum(&client, &state, &params, epoch, 42, None);
        let got = state.node_grad.clone().read(&client).unwrap();

        let embd_flat: Vec<f32> = embd.iter().flatten().copied().collect();
        let want = cpu_grad_accum(
            &embd_flat,
            &csr,
            embd[0].len(),
            epoch,
            42,
            params.neg_sample_rate,
            &params,
            None,
        );

        assert_close(&got, &want, 1e-4, "negative-windows");
    }

    // Single hand-computed active edge. Pair of points at (0,0) and (3,0),
    // one edge, no negatives. Verifies sign and magnitude of the attractive
    // force without depending on the CPU reference.
    #[test]
    fn test_grad_single_edge_hand_computed() {
        let Some(device) = try_device() else { return };
        let embd = vec![vec![0.0_f32, 0.0], vec![3.0, 0.0]];
        let graph = vec![vec![(1_usize, 1.0_f32)], vec![(0, 1.0)]];
        let params = UmapOptimParams::<f32> {
            a: 1.0,
            b: 1.0,
            lr: 1.0,
            gamma: 1.0,
            n_epochs: Some(10),
            neg_sample_rate: 0,
            min_dist: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-7,
        };

        let (got, _) = run_grad_kernel(&device, &embd, &graph, &params, 5, 42);

        // dist_sq = 9, b = 1, a = 1
        // dist_sq_b = 9
        // denom = 1 + 1*9 = 10
        // grad_coeff = 2*1*1 * 9 / (9 * 10) = 0.2
        // For node 0: delta = embd[1] - embd[0] = (3, 0)
        //   grad[0] = 2 * 0.2 * (3, 0) = (1.2, 0)
        // For node 1: delta = embd[0] - embd[1] = (-3, 0)
        //   grad[1] = 2 * 0.2 * (-3, 0) = (-1.2, 0)
        assert_close(&got, &[1.2, 0.0, -1.2, 0.0], 1e-5, "hand-computed");
    }

    // Determinism. Same inputs, same seed, same epoch -> bit-exact result on
    // a second launch.
    #[test]
    fn test_grad_deterministic() {
        let Some(device) = try_device() else { return };
        let (embd, graph, params) = triangle_setup();

        let (got1, _) = run_grad_kernel(&device, &embd, &graph, &params, 5, 42);
        let (got2, _) = run_grad_kernel(&device, &embd, &graph, &params, 5, 42);
        assert_eq!(got1, got2);
    }

    // -- Adam kernel --

    // Build a state, manually set node_grad / m / v / embd / has_update, run
    // the Adam kernel, return updated (embd, m, v).
    #[allow(clippy::too_many_arguments)]
    fn run_adam(
        device: &WgpuDevice,
        embd: &[f32],
        m: &[f32],
        v: &[f32],
        node_grad: &[f32],
        has_update: &[u32],
        n: usize,
        n_dim: usize,
        params: &UmapOptimParams<f32>,
        epoch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let client = <WgpuRuntime>::client(device);

        // Adam kernel never touches CSR or schedule state, so those buffers
        // are just placeholders sized so nothing indexes out of bounds.
        let placeholder_u32 = GpuTensor::from_slice(&[0u32], vec![1], &client).unwrap();
        let placeholder_f = GpuTensor::from_slice(&[0.0f32], vec![1], &client).unwrap();

        let limits = GpuLimits::from_client(&client);
        let wg_size = umap_workgroup_size(&limits);
        let (cubes_node, cubes_elem) = plan_grids(n, n_dim, wg_size, &limits).unwrap();

        let state = UmapGpuState::<f32> {
            embd: GpuTensor::from_slice(embd, vec![n, n_dim], &client).unwrap(),
            m: GpuTensor::from_slice(m, vec![n, n_dim], &client).unwrap(),
            v: GpuTensor::from_slice(v, vec![n, n_dim], &client).unwrap(),
            node_grad: GpuTensor::from_slice(node_grad, vec![n, n_dim], &client).unwrap(),
            has_update: GpuTensor::from_slice(has_update, vec![n], &client).unwrap(),

            node_edge_offsets: placeholder_u32.clone(),
            csr_edge_idx: placeholder_u32.clone(),
            csr_other_node: placeholder_u32.clone(),
            rates: placeholder_u32.clone(),
            neg_total: placeholder_u32,
            neg_window: NEG_WINDOW_NODES,
            plane_rows: plane_partitions(wg_size, &limits).is_some(),

            grad_norm_partial: placeholder_f.clone(),

            dens_enabled: false,
            dens_r: placeholder_f.clone(),
            dens_re: placeholder_f.clone(),
            dens_phi_sum: placeholder_f.clone(),
            dens_weight: placeholder_f.clone(),
            mu: placeholder_f.clone(),

            wg_size,
            cubes_node,
            cubes_elem,

            n,
            n_dim,
            n_edges: 0,
            n_epochs: params.epochs(n),
        };

        launch_adam_update(&client, &state, params, epoch);

        (
            state.embd.clone().read(&client).unwrap(),
            state.m.clone().read(&client).unwrap(),
            state.v.clone().read(&client).unwrap(),
        )
    }

    fn make_params() -> UmapOptimParams<f32> {
        UmapOptimParams {
            a: 1.5,
            b: 0.9,
            lr: 1.0,
            gamma: 1.0,
            n_epochs: Some(10),
            neg_sample_rate: 5,
            min_dist: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-7,
        }
    }

    // has_update = 0 -> embd, m, v all preserved bit-exact.
    #[test]
    fn test_adam_inactive_node_preserved() {
        let Some(device) = try_device() else { return };
        let params = make_params();

        let embd = vec![1.5_f32, -2.5, 7.0, 8.0];
        let m = vec![0.1_f32, 0.2, 0.3, 0.4];
        let v = vec![0.01_f32, 0.02, 0.03, 0.04];
        let grad = vec![5.0_f32, 5.0, 5.0, 5.0]; // non-zero, would update if active
        let has_update = vec![0_u32, 0];

        let (e, mm, vv) = run_adam(&device, &embd, &m, &v, &grad, &has_update, 2, 2, &params, 3);

        assert_eq!(e, embd);
        assert_eq!(mm, m);
        assert_eq!(vv, v);
    }

    // Hand-computed single Adam step at epoch 0.
    #[test]
    fn test_adam_single_step_hand_computed() {
        let Some(device) = try_device() else { return };
        let mut params = make_params();
        params.lr = 1.0;
        params.beta1 = 0.9;
        params.beta2 = 0.999;
        params.eps = 1e-7;
        params.n_epochs = Some(10);

        let embd = vec![0.0_f32];
        let m = vec![0.0_f32];
        let v = vec![0.0_f32];
        let grad = vec![1.0_f32];
        let has_update = vec![1_u32];

        let (e, mm, vv) = run_adam(&device, &embd, &m, &v, &grad, &has_update, 1, 1, &params, 0);

        // m_new = 0 + (1 - 0.9) * (1 - 0) = 0.1
        // v_new = 0 + (1 - 0.999) * (1 - 0) = 0.001
        // alpha = 1.0 * (1 - 0/10) = 1.0
        // t = 1, beta1^1 = 0.9, beta2^1 = 0.999
        // sqrt(1 - 0.999) = sqrt(0.001) ~= 0.0316228
        // ad_scale = 0.0316228 / (1 - 0.9) = 0.316228
        // epsc = 0.0316228 * 1e-7 ~= 3.16e-9
        // embd += 1.0 * 0.316228 * 0.1 / (sqrt(0.001) + 3.16e-9)
        //       = 0.0316228 / 0.0316228 ~= 1.0
        assert_close(&mm, &[0.1], 1e-6, "m");
        assert_close(&vv, &[0.001], 1e-6, "v");
        assert_close(&e, &[1.0], 1e-4, "embd");
    }

    // Bit-exact match vs CPU reference. Mix of active and inactive nodes.
    #[test]
    fn test_adam_matches_cpu_reference() {
        let Some(device) = try_device() else { return };
        let params = make_params();

        let n = 5;
        let n_dim = 2;
        let embd: Vec<f32> = (0..n * n_dim).map(|i| (i as f32) * 0.5 - 1.0).collect();
        let m: Vec<f32> = (0..n * n_dim).map(|i| (i as f32) * 0.01).collect();
        let v: Vec<f32> = (0..n * n_dim).map(|i| (i as f32) * 0.001 + 1e-6).collect();
        let grad: Vec<f32> = (0..n * n_dim)
            .map(|i| ((i * 7 + 3) % 5) as f32 * 0.1)
            .collect();
        let has_update = vec![1_u32, 0, 1, 1, 0];

        let epoch = 4;

        let (e_gpu, m_gpu, v_gpu) = run_adam(
            &device,
            &embd,
            &m,
            &v,
            &grad,
            &has_update,
            n,
            n_dim,
            &params,
            epoch,
        );

        let mut e_cpu = embd.clone();
        let mut m_cpu = m.clone();
        let mut v_cpu = v.clone();
        cpu_adam_update(
            &grad,
            &has_update,
            &mut m_cpu,
            &mut v_cpu,
            &mut e_cpu,
            n,
            n_dim,
            &params,
            epoch,
            params.epochs(n),
        );

        // FP-tolerant: sqrt and FMAs may compile differently on GPU.
        assert_close(&e_gpu, &e_cpu, 1e-5, "embd");
        assert_close(&m_gpu, &m_cpu, 1e-6, "m");
        assert_close(&v_gpu, &v_cpu, 1e-6, "v");
    }

    #[test]
    fn test_adam_deterministic() {
        let Some(device) = try_device() else { return };
        let params = make_params();

        let n = 3;
        let n_dim = 2;
        let embd = vec![0.5_f32; n * n_dim];
        let m = vec![0.1_f32; n * n_dim];
        let v = vec![0.01_f32; n * n_dim];
        let grad = vec![0.3_f32; n * n_dim];
        let has_update = vec![1_u32; n];

        let (e1, m1, v1) = run_adam(
            &device,
            &embd,
            &m,
            &v,
            &grad,
            &has_update,
            n,
            n_dim,
            &params,
            2,
        );
        let (e2, m2, v2) = run_adam(
            &device,
            &embd,
            &m,
            &v,
            &grad,
            &has_update,
            n,
            n_dim,
            &params,
            2,
        );

        assert_eq!(e1, e2);
        assert_eq!(m1, m2);
        assert_eq!(v1, v2);
    }

    // -- Driver loop --

    // Two triangles connected by a weak edge; final embedding should compress
    // each triangle and leave the bridge distance larger. Mirrors
    // test_optimisation_preserves_graph_structure_adam on the CPU side.
    #[test]
    fn test_gpu_driver_preserves_graph_structure() {
        let Some(_device) = try_device() else { return };

        let graph = vec![
            vec![(1, 1.0_f32), (2, 1.0)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(0, 1.0), (1, 1.0), (3, 0.1)],
            vec![(2, 0.1), (4, 1.0), (5, 1.0)],
            vec![(3, 1.0), (5, 1.0)],
            vec![(3, 1.0), (4, 1.0)],
        ];

        let mut embd = vec![
            vec![0.0_f32, 0.0],
            vec![10.0, 0.0],
            vec![0.0, 10.0],
            vec![10.0, 10.0],
            vec![-5.0, -5.0],
            vec![15.0, 15.0],
        ];

        let mut params = UmapOptimParams::<f32>::default_2d();
        params.n_epochs = Some(200);

        optimise_embedding_adam_gpu::<f32>(
            &mut embd,
            &graph,
            &params,
            None,
            WgpuDevice::default().clone().into(),
            42,
            0,
        )
        .unwrap();

        let dist = |a: &[f32], b: &[f32]| -> f32 {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
        };

        let intra1 =
            (dist(&embd[0], &embd[1]) + dist(&embd[0], &embd[2]) + dist(&embd[1], &embd[2])) / 3.0;
        let intra2 =
            (dist(&embd[3], &embd[4]) + dist(&embd[3], &embd[5]) + dist(&embd[4], &embd[5])) / 3.0;
        let avg_intra = (intra1 + intra2) / 2.0;

        let inter = [
            dist(&embd[0], &embd[3]),
            dist(&embd[0], &embd[4]),
            dist(&embd[0], &embd[5]),
            dist(&embd[1], &embd[3]),
            dist(&embd[1], &embd[4]),
            dist(&embd[1], &embd[5]),
        ];
        let avg_inter: f32 = inter.iter().sum::<f32>() / inter.len() as f32;

        assert!(
            avg_inter > avg_intra * 1.5,
            "Inter-clique dist ({:.2}) should be > 1.5x intra-clique dist ({:.2})",
            avg_inter,
            avg_intra
        );
    }

    // All coords finite after a full run.
    #[test]
    fn test_gpu_driver_no_nan_or_inf() {
        let Some(_device) = try_device() else { return };

        let (mut embd, graph, params) = triangle_setup();
        optimise_embedding_adam_gpu::<f32>(
            &mut embd,
            &graph,
            &params,
            None,
            WgpuDevice::default().clone().into(),
            42,
            0,
        )
        .unwrap();

        for point in &embd {
            for &c in point {
                assert!(c.is_finite(), "non-finite coordinate: {}", c);
            }
        }
    }

    // Same seed -> same result. Confirms nothing sneaks in host-side
    // non-determinism.
    #[test]
    fn test_gpu_driver_deterministic() {
        let Some(_device) = try_device() else { return };

        let (mut embd1, graph, params) = triangle_setup();
        let mut embd2 = embd1.clone();

        optimise_embedding_adam_gpu::<f32>(
            &mut embd1,
            &graph,
            &params,
            None,
            WgpuDevice::default().clone().into(),
            42,
            0,
        )
        .unwrap();
        optimise_embedding_adam_gpu::<f32>(
            &mut embd2,
            &graph,
            &params,
            None,
            WgpuDevice::default().clone().into(),
            42,
            0,
        )
        .unwrap();

        assert_eq!(embd1, embd2);
    }
}
