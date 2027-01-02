# News

Changes to the `manifolds-rs` Python package. The Rust crate it wraps,
`manifolds-rs`, has its own changelog at [`../CHANGELOG.md`](../CHANGELOG.md).

## 0.11.1

Requires `manifolds-rs` 0.14.1.

- Fixed the force balance of `optimiser="adam_parallel"` (the default),
  `"adam_gpu"` and, in an mlx build, `"adam_mlx"`: attraction was twice as strong
  as it should be for the negatives drawn. Affects UMAP and densMAP, and anchor
  UMAP with these optimisers. Results differ at the same seed.

## 0.11.0

Requires `manifolds-rs` 0.14.0.

- `approx="fft_spline"` for the t-SNE family: FFT repulsion on a cubic B-spline
  mesh, closer to the exact forces than `"fft"` and `"fft_3k"`.
  `"fft_spline_gpu"` for `TSNEGpu` and `DREAMSGpu` and, in an mlx build,
  `"fft_spline_mlx"` run it on the device.
- `AnchorTSNE` and `AnchorUMAP`: t-SNE and UMAP with an extra term that keeps
  the order of large distances, after [AnchorMap](https://github.com/jacobgil/anchormap).
  `weight` sets its strength, `LmcParams` holds the other knobs.
- `AnchorTSNEGpu` and `AnchorUMAPGpu` run them on the device. In an mlx build the
  anchor estimators take the `"_mlx"` optimisers as well.
- `TSNE`, `DensNE` and `DREAMS` give different results at the same seed with
  Barnes-Hut (the default), `"fft"` and `"fft_3k"`, as do `"fft_3k_gpu"` and
  `"fft_3k_mlx"`. With `approx="qd"` and for `ForceAtlas2` the difference is
  rounding.
- `PaCMAP` and `LocalMAP` are faster and need less memory. With
  `optimiser="adam_parallel"` (the default), results at the same seed differ by
  rounding.
- ann-search-rs 0.15.1, which fixes a slowdown after matrix products on x86-64.
  Results unchanged at the same seed.

## 0.10.0

Requires `manifolds-rs` 0.13.0.

- `n_epochs=None` now means 500 epochs up to 10,000 samples and 200 above for
  every UMAP and densMAP optimiser, not only the SGD ones. Results differ at the
  same seed above 10,000 samples.
- `optimiser="adam_parallel"` (the default), `"adam_gpu"` and, in an mlx build,
  `"adam_mlx"` give different results at the same seed: the core samples edges
  and negatives without per-edge or per-node state, and both endpoints of an
  edge draw negatives.
- The `"adam_v06"` optimisers use hard negatives from 2,000 samples up. Results
  differ at the same seed.
- `init="spectral"` gives different results at the same seed.
- The `"adam_v06"` optimisers start from the force-balance scale of the
  initialisation and order the hard negatives approximately above 262,144
  samples. Results differ at the same seed.
- The `"adam_v06"` optimisers and `"adam_parallel"` give each direction of an
  edge its own weight. Results differ at the same seed only with `mix_weight`
  below 1.
- PCA with more components than samples or features raises `ValueError`.
  `PaCMAP` and `LocalMAP` no longer crash on data with more than 100 features
  and fewer than 100 samples.
- The `"adam_v06"` optimisers no longer collapse the embedding at `gamma=0`.

## 0.9.0

Requires `manifolds-rs` 0.12.0.

- `optimiser="ibumap"`, `"ibumap_moments"` and, in an mlx build,
  `"ibumap_mlx"` for `UMAP` and `UMAPGpu`, and `"ibumap_gpu"` for `UMAPGpu`:
  ibUMAP's dense FFT repulsion in place of negative sampling. 2D only; the densMAP
  estimators refuse them.
- `optimiser="adam_gpu"` (`UMAPGpu`) and, in an mlx build, `"adam_mlx"` (`UMAP`
  and `UMAPGpu`) give different results at the same seed from 100k samples: the
  core relabels nodes along a Hilbert curve. The densMAP estimators are
  unchanged.
- `NeighbourParamsGpu(n_clusters=...)` and `NeighbourParams(nnd_n_clusters=...)`
  force the device NN-Descent (`"nndescent_gpu"`, `"nndescent_mlx"`) to build in
  k-means clusters, for less device memory. Data too large for the device is
  now split on MLX too. Without a split the build is the same as before.
- rinnd 0.5.2 for `ann="rinnd"`.
- ann-search-rs 0.15.0 via the core. `ann="ivf"`, `"kmknn"`, the spectral
  landmarks with up to 200 centroids and `"nndescent_gpu"` on large data can
  differ at the same seed.
- `init="spectral"` now converges on large data. Results differ at the same seed
  for every estimator that uses it: `UMAP`, `DensMAP` and `ForceAtlas2` by
  default.

## 0.8.0

Requires `manifolds-rs` 0.11.0.

- `ann="pipnn"`, `"pipnn_gpu"` and, in an mlx build, `"pipnn_mlx"`: PiPNN
  kNN graphs, a lower-memory alternative to NN-Descent. `pipnn_r` sets the
  graph degree, `NeighbourParams.pipnn_ef_search` (default 64) and
  `NeighbourParamsGpu.beam_width` the beam.
  Existing backends give the same results at the same seed.

## 0.7.3

Requires `manifolds-rs` 0.10.3.

- `optimiser="adam_v06_mlx"`: the umap-learn 0.6 Adam on MLX. Existing
  optimisers are unchanged.

## 0.7.2

Requires `manifolds-rs` 0.10.2.

- `NCVis(init="ncvis")`: the original NCVis start. PCA stays the default, so
  results at the same seed are unchanged.
- Linux aarch64 wheels.

## 0.7.1

Requires `manifolds-rs` 0.10.1.

- Fix: `UMAPGpu` and `DensMAPGpu` with `optimiser="adam_gpu"` printed every
  epoch at once at `verbose=1` and only then ran them. Prints now track the
  device. Same results at the same seed.
- `optimiser="adam_v06"` and `"adam_v06_gpu"` print their epochs at `verbose=1`
  and `2`.

## 0.7.0

Requires `manifolds-rs` 0.10.0.

**Breaking changes**

- The `min_dist` / `spread` curve fit converges fully. Slightly different
  coordinates at the same seed: `UMAP`, `DensMAP`, `UMAPGpu` and `DensMAPGpu`.
- The fuzzy graph's bandwidth search matches uwot and umap-learn. Different
  coordinates than 0.6.1 at the same seed: `UMAP`, `DensMAP`, `UMAPGpu`,
  `DensMAPGpu` and `ForceAtlas2`.
- Different kNN graphs at the same seed from the IVF and NN-Descent backends
  (`"ivf"`, `"ivf_gpu"`, `"nndescent"`, `"nndescent_gpu"`), and so from every
  estimator: ann-search-rs 0.13.1 trains IVF with e-means and builds NN-Descent
  differently. Recall is the same or better.
- `PHATE`, `PHATEGpu` and `DiffusionMaps` pick their spectral landmarks with
  e-means instead of Lloyd's. Different coordinates at the same seed.

**New**

- `NCVis` and `NcvisOptim`: NCVis with the NCVis+ defaults. Hogwild, so a
  fixed seed reproduces only with `set_num_threads(1)`.
- `ann="rinnd"`: rinnd's NN-Descent as a CPU kNN backend, built into the wheel
  by default. Check with `rinnd_available()`.
- `NeighbourParams(nnd_n_trees=...)`: trees seeding the `"nndescent"` and
  `"rinnd"` graphs. `None` keeps each backend's default, so same results at the
  same seed.
- `NeighbourParams(k_means=...)` and `NeighbourParamsGpu(k_means=...)`:
  `"emeans"` (default) or `"lloyd"` for the IVF and KmKNN centroids.
- `PhateDiffusion(landmark_k_means=...)` and `DiffusionMaps(landmark_k_means=...)`: the
  same switch for the spectral landmark selection.
- `optimiser="adam_v06"` for `UMAP` and `UMAPGpu`, and `"adam_v06_gpu"` for
  `UMAPGpu`: the umap-learn 0.6 Adam. `DensMAP` and `DensMAPGpu` reject both.
- `init="recursive"` for `UMAP`, `DensMAP`, `UMAPGpu` and `DensMAPGpu`: the
  umap-learn 0.6 recursive initialisation.
- `LocalMAP`.
- The t-SNE estimators take an `int` `perplexity`.
- Faster `UMAP`, `DensMAP` and `PaCMAP` with the default optimisers. Same
  coordinates as before at the same seed.
- Vignettes in the docs.

## 0.6.1

Requires `manifolds-rs` 0.9.1.

- Fix: the automatic `t` of `PHATE` and `DiffusionMaps` from 5000 points up
  was far too large. Coordinates differ from 0.6.0 at the same seed unless `t`
  is pinned, as do `float32` runs below 5000 points.
- Faster `t` selection below 5000 points and faster spectral landmark selection
  in `DiffusionMaps`.

## 0.6.0

Requires `manifolds-rs` 0.9.0.

**Breaking changes**

Different coordinates than 0.5.0 at the same seed: `PaCMAP`, `PHATE`,
`UMAP` and `DensMAP` with `optimiser="sgd"`, `DiffusionMaps` with spectral
landmarks, `float32` PCA initialisation and every `float64` run on an
approximate neighbour search.

- The neighbour search runs in `float32` on every backend bar `"exhaustive"`,
  which keeps your dtype. Same recall, faster. `knn_graph` values have `float32`
  precision.
- `PaCMAP` follows the reference.
  - `learning_rate` defaults to `1.0` (was `0.01`), `ann` to `"ivf"` (was
    `"nndescent"`). `mn_candidate_start` and `mn_candidate_end` are gone.
  - Near pairs are the best `n_near` of an `n_near + 50` wide search by locally
    scaled distance. A precomputed graph needs at least `n_near` neighbours and
    should be `n_near + 50` wide.
  - Further pairs exclude the near pairs.
  - PCA initialisation is the PC scores times `range_` (`None` means `0.01`), so
    the ratio between components survives.
- `PHATE` follows the reference.
  - 2048 landmarks by default (was none). `n_landmarks` and `landmark_method`
    moved from `PhateDiffusion` to the `PHATE` and `PHATEGpu` constructors, and
    `n_landmarks=None` selects the full operator.
  - `ann` defaults to `"ivf"` (was `"nndescent"`). `PHATEGpu` keeps
    `"nndescent_gpu"`.
  - The search is `6k + 5` wide, thresholded by `thresh`. A precomputed graph
    should be that wide.
  - The kernel has a unit diagonal, the landmark operator is built from it, and
    an unreached state has a large log potential rather than zero.
  - SGD-MDS runs 300 iterations below 1000 points, 500 below 5000, 800 otherwise.
  - `mds="classic"` runs its randomised SVDs in `float64`.
- `PHATE` and `PHATEGpu` raise `ValueError` on `metric="manhattan"`. They
  panicked.
- `UMAP`, `DensMAP`, `ForceAtlas2` and the GPU variants cut a precomputed graph
  wider than `n_neighbors` to `n_neighbors`, with a warning on stderr. They used
  every neighbour given.
- `DiffusionMaps` with spectral landmarks and `n_svd=None` takes 100 singular
  vectors, was 10.
- `verbose` takes 0 (quiet), 1 (timed stages, epochs every 50) or 2 (also
  parameters, landmark selection, index internals). Anything else raises
  `ValueError`.
- `n_epochs` defaults to `None`: 500, or 200 for the SGD optimisers above
  10,000 samples, as umap-learn does. `n_epochs=500` restores the old default.

**Features**

- `PHATEGpu`: PHATE with the neighbour search and, for spectral landmarks, the
  randomised SVD and k-means on the device, in `float32`.
- `PHATE(landmark_method="spectral_mlx")` in an `mlx` build: the landmark SVD
  and k-means on MLX, in `float32`. Works with `PHATEGpu` too.
- `optimiser="sgd_parallel"`: SGD run lock-free over all threads. Not
  reproducible run to run.

**Performance**

- `optimiser="sgd"` is about 2.4x faster; FFT t-SNE and parallel Adam UMAP are
  faster on large data on Apple Silicon.

**Bug fixes**

- PCA initialisation runs in `float64`. In `float32` it collapsed the layout
  from about 520k samples.
- `PaCMAP` no longer compresses the layout: mid-near pairs are the second
  closest of six random points, not neighbours.
- Spectral landmark selection works at scale and no longer fails on `float32`
  input from 500k samples. `DiffusionMaps` with spectral landmarks also projects
  with `P` now.
- `PHATE` honours `n_svd` and, with landmarks, `mds_iter`, and drops empty
  landmarks instead of keeping them as zero rows.

## 0.5.0

Requires `manifolds-rs` 0.8.0.

**Breaking changes**

- Spectral init (`UMAP`, `DensMAP`, their GPU variants, `ForceAtlas2`),
  `PHATE` and `DiffusionMaps` give different coordinates than 0.4.x at the
  same seed. Same structure, new eigensolver.
- Default `ann` follows `k`: `"nndescent"` for `UMAP`, `DensMAP`, `PHATE`,
  `PaCMAP`, `DiffusionMaps` and `ForceAtlas2`; `"ivf"` for `TSNE`, `DensNE`
  and `DREAMS`; `"ivf_gpu"` for `TSNEGpu` and `DREAMSGpu`. Different
  embeddings at the same seed.
- NN-Descent returns the graph it builds, no search. Dropped from
  `NeighbourParams`: `diversify_prob`, `ef_budget`, `extract_knn`. Dropped
  from `NeighbourParamsGpu`: `k`, `beam_width`, `max_beam_iters`,
  `n_entry_points`, `extract_knn`.
- `verbose=1` also reports the neighbour search, `verbose=2` its internals.

**Performance**

- Spectral init uses about half the memory on connected graphs and a quarter
  on disconnected ones.
- `UMAP`, `TSNE` and `PHATE` use less memory. Same embeddings per seed.

## 0.4.2

Requires `manifolds-rs` 0.7.3.

**Chore**

- Fixes Windows ARM64 cross-builds. No API change.

## 0.4.1

Requires `manifolds-rs` 0.7.2.

**Features**

- Less memory in kNN graph construction.

## 0.4.0

Requires `manifolds-rs` 0.7.0.

**Features**

- `DREAMS` and `DREAMSGpu` (Kury, Kobak & Damrich, TMLR 2026): t-SNE pulled
  towards a global reference layout.
- Opt-in MLX for Apple Silicon, source builds only (`--features mlx`).
- CPU FFT t-SNE (`approx="fft"` and `"fft_3k"`) is back in the wheel.

## 0.3.2

Requires `manifolds-rs` 0.6.2.

**Features**

- Improved k-means.

## 0.3.1

Requires `manifolds-rs` 0.6.1.

**Features**

- Faster GPU kNN searches.

## 0.3.0

Requires `manifolds-rs` 0.6.0.

**Features**

- Quick-and-dirty Barnes-Hut t-SNE: `approx="qd"` on `TSNE`, `DensNE` and
  `TSNEGpu`.
- Faster kNN searches.

## 0.2.1

Requires `manifolds-rs` 0.5.4.

**Features**

- Faster k-means and Accelerate GEMM on macOS.

## 0.2.0

Requires `manifolds-rs` 0.5.3.

**Features**

- Scanpy-style `mf.umap(adata)` and `mf.tsne(adata)`, with the `anndata`
  extra.
- `TSNEGpu(approx="fft_3k_gpu")`: t-SNE fully on the GPU.

**Breaking changes**

- `approx="fft"` is rejected by `TSNE` / `DensNE`.

**Docs**

- New AnnData / scanpy page.

## 0.1.4

Requires `manifolds-rs` 0.5.2

- Take advantage of faster FFT-accelerated tSNE.

## 0.1.3

Requires `manifolds-rs` 0.5.1

- Wired in ForceAtlas2.

## 0.1.2

Requires `manifolds-rs` 0.5.0.

- Take in latest change from `ann-search-rs` version 0.9.0.

## 0.1.1

Requires `manifolds-rs` 0.4.1.

- AVX2 and AVX-512 distance kernels come through from the parent crate, so the
  neighbour search on x86_64 wheels is faster with no build flags.
- Guide expanded: metrics, precision, thread control, reusing a neighbour graph
  and the sharp edges.

## 0.1.0

Requires `manifolds-rs` 0.4.0. First release on PyPI.

- Python bindings under `python/`, built with PyO3 and maturin. scikit-learn
  shaped estimators over every CPU and GPU embedding, the parameter groups, the
  neighbour wrapper and the synthetic generators.
