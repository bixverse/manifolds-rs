# News

Changes to the `manifolds-rs` crate. The Python package `manifolds-rs` has its
own changelog at [`python/CHANGELOG.md`](python/CHANGELOG.md).

## 0.14.1

- Fixed the force balance of `"adam_parallel"` (the default), `"adam_gpu"` and
  `"adam_mlx"`: attraction was twice as strong as it should be for the negatives
  drawn. Affects UMAP and densMAP, and anchor UMAP with these optimisers. Results
  differ at the same seed.

## 0.14.0

**Breaking changes**

- `BarnesHutTree::compute_repulsive_force` and `compute_fa2_repulsion` no longer
  take a traversal stack, and the fields of `Node` and `FftKernels3k` changed.
- `TsneOpt` gains the spline variants, `ManifoldsError` gains `LmcInvalidParams`
  and `LmcDegenerateDistances`. An exhaustive `match` needs new arms.
- Unused public items removed:
  - `FftGrid::contains_points`, `compute_bounds`, `from_embedding`, and
    `choose_grid_size`
  - `matrix_power_naive`, `sparse_ops::csr_row_to_dense`,
    `CoordinateList::to_edge_list`, and `structures::to_dense` (use
    `CompressedSparseData::to_dense`)
  - `compute_smallest_eigenpairs_lanczos`, `compute_potential_distances`
  - `PhateLandmarks::build` (use `build_with_backend`), `power`,
    `power_optimal`, `interpolate`, and
    `DiffusionMapsLandmarks::get_landmark_indices`
  - the `n_edges` and `dens_enabled` fields of `UmapGpuState`

**Features**

- `anchor_tsne` and `anchor_umap`, with `_gpu` versions and MLX keys: t-SNE and
  UMAP with an extra term that keeps the order of large distances, after
  [AnchorMap](https://github.com/jacobgil/anchormap). 2D only.
- New t-SNE repulsion `"fft_spline"`, with `"fft_spline_gpu"` and
  `"fft_spline_mlx"`: closer to the exact forces than `"fft"` and `"fft_3k"`.
- `BarnesHutTree::compute_all_repulsive_forces`: the forces on every point at
  once.

**Changes**

- Faster Barnes-Hut t-SNE, den-SNE and DREAMS. Results differ at the same seed.
- `"fft"`, `"fft_3k"`, `"fft_3k_gpu"` and `"fft_3k_mlx"` fit the grid more closely.
  Results differ at the same seed.
- PaCMAP and LocalMAP are faster and need less memory. Results at the same seed
  differ by rounding, as they do for `"qd"` and ForceAtlas2.
- ann-search-rs 0.15.1, which fixes a slowdown after matrix products on x86-64.
  Results unchanged at the same seed.

## 0.13.0

**Breaking changes**

- `UmapOptimParams::n_epochs` is now `Option<usize>`, also in
  `from_min_dist_spread`. `None`, the default, runs 500 epochs up to 10,000 nodes
  and 200 above. Results differ at the same seed above 10,000 nodes.
- `ManifoldsError` gains `PcaTooManyComponents`.

**Changes**

Results differ at the same seed for all of these:

- `"adam_parallel"`, `"adam_gpu"` and `"adam_mlx"` sample edges and negatives
  without stored state, and both ends of an edge draw negatives.
- The `"adam_v06"` optimisers use hard negatives from 2,000 nodes and rescale the
  initialisation as umap-learn's `init_rescale="balance"`.
- The `"spectral"` initialisation reorders the graph before solving.
- With `mix_weight` below 1, the `"adam_v06"` optimisers and `"adam_parallel"`
  give each direction of an edge its own weight.

**Fixes**

- PCA with more components than samples or features returns an error. PaCMAP and
  LocalMAP no longer panic on data with more than 100 features and fewer than
  100 samples.
- The `"adam_v06"` optimisers no longer collapse the embedding at `gamma = 0`.
- Parallel and device UMAP optimisers return `GraphSizeMismatch` when the graph
  and the embedding differ in length.

## 0.12.0

**Breaking changes**

- `UmapOptimiser` and `UmapOptimiserGpu` gain the ibUMAP variants.
- `NearestNeighbourParams::new` takes `nnd_n_clusters` after `nnd_n_trees`,
  `NearestNeighbourParamsGpu::new` takes `n_clusters` after `rho`.

**Features**

- ibUMAP optimisers, a dense FFT repulsion in place of negative sampling:
  `"ibumap"` and `"ibumap_moments"` (with `fft_tsne`), `"ibumap_gpu"` and
  `"ibumap_mlx"`. 2D only, no densMAP.
- `"nndescent_mlx"` splits data that outgrows the device into k-means clusters,
  as `"nndescent_gpu"` already did. `n_clusters` / `nnd_n_clusters` force it.

**Changes**

- `"spectral"` converges on large graphs and symmetrises directed ones first.
  Results differ at the same seed for every method that uses it.
- `"adam_gpu"` and `"adam_mlx"` relabel nodes from 100k up (not with densMAP).
  Results differ at the same seed from that size.
- ann-search-rs 0.15.0. IVF, KmKNN, spectral landmarks and split
  `"nndescent_gpu"` builds can differ at the same seed.

## 0.11.0

**Breaking changes**

- `NearestNeighbourParams::new` takes trailing `pipnn` and `pipnn_ef_search`,
  `NearestNeighbourParamsGpu::new` trailing `pipnn` and `beam_width`.

**Features**

- kNN backends `"pipnn"`, `"pipnn_gpu"` and `"pipnn_mlx"`: a lower-memory
  alternative to NN-Descent. Euclidean and cosine only.
- ann-search-rs 0.14.0. Existing backends unchanged at the same seed.

## 0.10.3

- New optimiser `"adam_v06_mlx"`: the umap-learn 0.6 Adam on MLX.

## 0.10.2

- `ncvis` takes `initialisation = "ncvis"`, the original NCVis start. PCA stays
  the default.

## 0.10.1

- Fix: `"adam_gpu"` printed every epoch at once at verbosity 1, before running
  them. Same results at the same seed.
- The `"adam_v06"` optimisers print their epochs. `optimise_embedding_adam_v06`
  and its `_gpu` version take a trailing `verbose`.

## 0.10.0

**Breaking changes**

Different coordinates than 0.9.1 at the same seed for every embedding:

- The `min_dist` / `spread` curve fit runs to convergence (UMAP family).
- The fuzzy graph's bandwidth search targets `log2(k + 1)`, as uwot and
  umap-learn (UMAP family, ForceAtlas2).
- ann-search-rs 0.13.1: IVF and KmKNN train with e-means, NN-Descent builds its
  graph differently. PHATE and diffusion maps pick spectral landmarks with e-means.

Signatures:

- `k_means` on `NearestNeighbourParams::new`, `NearestNeighbourParamsGpu::new`
  (after `n_probes`), `PhateDiffusionParams::new`, `DiffusionMapsParams::new`,
  `PhateLandmarks::build`, `build_with_backend` and
  `DiffusionMapsLandmarks::build`. `"lloyd"` brings the old behaviour back.
- `nnd_n_trees` on `NearestNeighbourParams::new` (after `delta`). Struct literals
  need the new fields, `external_knn` included, or `..Default::default()`.

**Features**

- `ncvis`: NCVis with the NCVis+ defaults. Reproducible only on a one-thread pool.
- `localmap`: LocalMAP.
- `"adam_v06"` and `"adam_v06_gpu"`: the umap-learn 0.6 Adam. Not with densMAP.
- `initialisation = "recursive"`: the umap-learn 0.6 recursive initialisation,
  for UMAP and densMAP.
- `ExternalKnn` on `NearestNeighbourParams`: plug in your own kNN backend.
- Faster parallel Adam and PaCMAP. Same coordinates at the same seed.

## 0.9.1

- Fix: the automatic `t` of PHATE and diffusion maps was far too large from 5000
  points up. Coordinates differ at the same seed unless `t` is pinned, as do
  `f32` runs below 5000 points.
- Faster `t` selection and spectral landmark selection for diffusion maps.

## 0.9.0

**Breaking changes**

Different coordinates than 0.8.0 at the same seed: PaCMAP, PHATE, parametric
UMAP, UMAP and densMAP with `"sgd"`, diffusion maps with spectral landmarks,
`f32` classic MDS, `f32` PCA initialisation and every `f64` run on an
approximate kNN backend.

- Linear algebra runs in `f64`: the Lanczos functions, `eigendecompose`,
  `randomised_svd` and `sparse_randomised_svd` return it, `randomised_svd` and
  `compute_landmark_embedding` take it.
- `run_ann_search` searches in `f32` on every CPU backend bar `"exhaustive"`.
- PaCMAP follows the reference.
  - `learning_rate` defaults to `1.0` (was `0.01`), `ann_type` to `"ivf"` (was
    `"nndescent"`).
  - Near, mid-near and further pairs are sampled as in the reference. A precomputed
    graph should be `n_near + 50` wide and needs at least `n_near`.
  - PCA initialisation is the PC scores times `range` (`None` means `0.01`).
  - `PacmapParams` drops `mn_candidate_start` and `mn_candidate_end`,
    `construct_pacmap_pairs` takes the data and a metric, and
    `NotEnoughNeighbours` carries `n_near`.
- PHATE follows the reference.
  - `n_landmarks` defaults to 2048 (was `None`), `ann_type` to `"ivf"` (was
    `"nndescent"`).
  - The kNN search is `6k + 5` wide (`phate_search_width`). Build a precomputed
    graph that wide.
  - Kernel diagonal, landmark operator, log potential of zero entries and the
    SGD-MDS iterations match the original.
- Renames: `ann_params` is `nn_params` (`PhateParams`, `DiffusionMapsParams`),
  `randomised_init` is `randomised` (t-SNE family, `Fa2Params`), `optimiser_type`
  is `optimiser` (`PacmapParams`), `umap_graph_params` is `graph_params` (UMAP
  family, `ParametricUmapParams`), `parse_initilisation` is
  `parse_initialisation`, `SpareMatrixMustBeSquare` is `SparseMatrixMustBeSquare`
  and `PHATE_DEFAULT_N_SVD` is `LANDMARK_DEFAULT_N_SVD`.
- Diffusion maps with spectral landmarks and `n_svd = None` take 100 singular
  vectors, was 10.
- Parametric UMAP defaults to `min_dist` 0.5, as UMAP.
- UMAP, densMAP, ForceAtlas2 and parametric UMAP cut a precomputed graph wider
  than `k` to `k`, with a warning. They used every neighbour given.
- Errors, not panics: Manhattan distance in PHATE and landmark diffusion maps,
  `"fft"` and `"fft_3k"` without `fft_tsne`.
- `train_parametric_umap` takes `Verbosity`, not `bool`. Unknown-parameter
  warnings go to stderr.
- `ManifoldsFloat` requires `AtomicFloat`. Only matters if you implement it
  yourself.

**Features**

- `phate_gpu`: PHATE with the kNN search and the spectral landmark selection on
  the device.
- `landmark_method = "spectral_mlx"` for `phate` and `phate_gpu`.
- `PhateLandmarks::build_with_backend` and `SpectralBackend`.
- `"sgd_parallel"`: lock-free `"sgd"`. Not reproducible run to run.
- Faster `"sgd"`, PHATE, and scattered reads in SGD, parallel Adam, FFT t-SNE and
  den-SNE.

**Fixes**

- `f32` PCA initialisation no longer collapses large layouts.
- PaCMAP no longer compresses the layout.
- Spectral landmark selection works at scale.
- PHATE honours `n_svd` and, with landmarks, `mds_iter`, and drops empty
  landmarks.

## 0.8.0

**Breaking changes**

- Spectral init, PHATE and diffusion maps have a new eigensolver. Different
  coordinates at the same seed.
- kNN defaults follow `k`: `"ivf"` for the t-SNE family (`"ivf_gpu"` on the GPU),
  `"nndescent"` for the rest. Different embeddings at the same seed.
- ann-search-rs 0.12.0. NN-Descent returns the graph it builds. Dropped from
  `NearestNeighbourParams`: `diversify_prob`, `ef_budget`, `extract_knn`. Dropped
  from `NearestNeighbourParamsGpu`: `k`, `beam_width`, `max_beam_iters`,
  `n_entry_points`, `extract_knn`.
- New `ManifoldsError::TooManyVertices` and `TooManyEdges`.
- `Verbosity` is now the `ann-search-rs` one, re-exported from the prelude.

**Features**

- `lanczos_thick_restart` and `LanczosParams` are public.
- Less memory for spectral init, UMAP and t-SNE. Same t-SNE embeddings per seed.

## 0.7.3

**Chore**

- `faer` without its `npy` feature and `ann-search-rs` 0.11.2. Fixes Windows
  ARM64 cross-builds. Dependants need to drop `npy` too.

## 0.7.2

**Performance**

- Less memory in kNN graph filtering and symmetrisation.

## 0.7.1

**Fixes**

- `parametric` builds burn without default features; `burn-train` and its
  dependencies are gone. Enable `train` on your own `burn` if you need it.

## 0.7.0

**Features**

- DREAMS (Kury, Kobak & Damrich, TMLR 2026) via `dreams()` and `dreams_gpu()`:
  t-SNE regularised towards a global reference layout.
- Experimental `mlx` feature for Apple Silicon: `"adam_mlx"`, `"fft_3k_mlx"`
  and MLX kNN indices. See [`docs/benchmarks_mlx.md`](docs/benchmarks_mlx.md).
- Faster wgpu three-kernel FFT t-SNE.
- `fft_tsne` runs on pure-Rust `rustfft` instead of FFTW.
- `cubecl` 0.11, `burn` 0.22, `faer` 0.24, `cubecl-utils-rs` 0.2.0,
  `ann-search-rs` 0.11.0.

**Fixes**

- `run_ann_search` no longer keeps a point as its own neighbour when the data
  has exact duplicates.

**Breaking changes**

- The `optimise_*_tsne` functions take an extra `dreams` argument; pass `None`.
- New `ManifoldsError` variants for DREAMS and MLX.
- GPU functions take a `cubecl::Device` instead of an `R: Runtime` parameter.
- Parametric UMAP takes a `&burn::tensor::Device` instead of a backend type.
- `FftwFloat` is now `FftFloat`; `FftLane3k` is gone.

## 0.6.2

**Features**

- `ann-search-rs` 0.10.1 with improved k-means.

## 0.6.1

**Features**

- `ann-search-rs` 0.10.0 with faster GPU indices.

## 0.6.0

**Features**

- Quick-and-dirty Barnes-Hut t-SNE (`"qd"`) after
  [qdtsne](https://github.com/libscran/qdtsne), with a capped tree depth.
- `ann-search-rs` 0.9.3.

**Breaking changes**

- `TsneOptimParams` has a new `max_depth` field.

## 0.5.x

- **0.5.4**: ann-search-rs 0.9.1, with improved k-means and Accelerate on macOS.
- **0.5.3**: three-kernel FFT t-SNE, on CPU and GPU.
- **0.5.2**: faster FFT t-SNE.
- **0.5.1**: ForceAtlas2. Breaking: `Node::count` is now `Node::mass`, and
  `BarnesHutTree::rebuild()` takes an extra `masses` argument.
- **0.5.0**: ann-search-rs major version bump.

## 0.4.x

- **0.4.1**: AVX2 and AVX-512 without compile flags, from ann-search-rs 0.8.3.
- **0.4.0**: ann-search-rs 0.8.0. NN-Descent can return its graph without a beam
  search. Breaking: Euclidean kNN distances are L2, not squared L2.

## 0.3.x

- **0.3.15**: faster UMAP, t-SNE and PHATE graph generation.
- **0.3.14**, **0.3.10**: faster GPU kNN searches from ann-search-rs.
- **0.3.13**: GPU code uses `cubecl-utils-rs`.
- **0.3.12**: better spectral initialisation, faster GPU Adam.
- **0.3.11**: densMAP and den-SNE, after
  [Narayan et al.](https://www.nature.com/articles/s41587-020-00801-7)
- **0.3.9**: fix, IVF returns the expected `k` neighbours.
- **0.3.8**: fix, parameters reach NN-Descent.
- **0.3.7**: faster Barnes-Hut and FFT t-SNE.
- **0.3.6**: fix, PaCMAP had wrong gradients and a wrongly passed parameter.
- **0.3.5**: GPU Adam for UMAP. GPU kNN searches run in `f32`.
- **0.3.4**: trained parametric UMAP models serialise.
- **0.3.3**: ann-search-rs 0.4.3, which fixes the CAGRA search on Metal.
- **0.3.2**: late exaggeration for t-SNE. Fix: `f32` t-SNE is stable on very large
  data.
- **0.3.1**: more errors over panics. Breaking: verbosity is a `usize` (`0`, `1`,
  `2`), not a `bool`.
- **0.3.0**: new default t-SNE learning rate, better spectral initialisation on
  disconnected graphs. Breaking: reworked parameter structs.

## 0.2.x

- **0.2.4**, **0.2.3**: `burn` and ann-search-rs bumps.
- **0.2.2**: fix, the `gpu` feature builds.
- **0.2.1** (yanked, broken `gpu` feature): diffusion maps.
- **0.2.0**: GPU kNN for UMAP and t-SNE. KmKNN added, as the default.

## 0.1.x

- **0.1.15**: fix, the IVF search is usable.
- **0.1.14**, **0.1.12**, **0.1.11**: ann-search-rs bumps.
- **0.1.13**: faster parametric UMAP.
- **0.1.10** (yanked, enforced MiMalloc): IVF index.
- **0.1.9**: PaCMAP.
- **0.1.8**: PHATE, faster UMAP and t-SNE optimisers.
- **0.1.7**: AVX-512 hotfix from ann-search-rs.
- **0.1.6**, **0.1.5**: precomputed kNN graphs.
- **0.1.4**: parametric UMAP.
- **0.1.3**: t-SNE, Barnes-Hut and FFT.
- **0.1.1**: first UMAP, with SGD.
- **0.1.2**, **0.1.0**: yanked.
