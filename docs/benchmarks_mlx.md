# wgpu vs MLX on Apple Silicon

Both backends drive the same Metal GPU. wgpu goes through CubeCL and WGSL, MLX
through mlx-c with MLX ops plus hand-written Metal kernels. The question here is
simple: on a Mac, which one should you pick for which stage?

Short answer: MLX for the kNN search, unless you run NN-Descent in few
dimensions, where the two are level. Either for the UMAP and t-SNE optimisers.

## Setup

- Apple M1 Max (8 performance + 2 efficiency cores, 32-core GPU), 64 GB,
  macOS 27.0.1, mlx-c 0.7.0 (MLX 0.32.3), 10 rayon threads for the CPU column.
- manifolds-rs 0.13.0 with ann-search-rs 0.15.0.
- Only the stage itself is timed: no graph construction, no host conversion.
  The first run of each backend pays shader compilation, hence best-of.
- Quiet machine for the reported runs.

The kNN search and the optimisers run on different data, because they ask
different questions:

- **kNN:** 25 blobs (`create_clustered_data_f32`), centres and noise both
  uniform per axis, so the clusters are equally well separated at 32,
  128 and 256 dimensions. n = 100k, 500k and 1m. k = 15, Euclidean, two runs per
  backend, best reported. Recall is against the MLX exhaustive result.
- **Optimisers:** five clusters in 32 dimensions (`create_diagnostic_data`),
  one shared kNN graph and one shared random initialisation per size. UMAP:
  Adam, 500 epochs. t-SNE: three-kernel FFT, 1000 epochs, perplexity 30, CPU
  column is `fft_tsne` plus rayon. Three runs per backend, best reported.

Separation (smallest centroid distance over mean within-cluster spread) is
printed for every optimiser run as a check that the backends converge to
comparable layouts. It was within noise across backends at every size, so it is
left out of the optimiser tables.

## kNN search

Times are wgpu / MLX, speed-up of MLX in brackets.

| n | d | exhaustive | IVF | NN-Descent |
|---|---|---|---|---|
| 100k | 32 | 0.74 / 0.45 s (1.7x) | 0.18 / 0.15 s (1.2x) | 0.21 / 0.19 s (1.1x) |
| 100k | 128 | 1.98 / 0.72 s (2.8x) | 0.38 / 0.28 s (1.4x) | 0.64 / 0.49 s (1.3x) |
| 100k | 256 | 3.62 / 1.07 s (3.4x) | 0.71 / 0.50 s (1.4x) | 1.13 / 0.76 s (1.5x) |
| 500k | 32 | 14.88 / 9.29 s (1.6x) | 1.95 / 1.14 s (1.7x) | 1.07 / 1.10 s (1.0x) |
| 500k | 128 | 45.09 / 16.79 s (2.7x) | 3.68 / 2.85 s (1.3x) | 4.03 / 2.93 s (1.4x) |
| 500k | 256 | 85.13 / 27.36 s (3.1x) | 6.33 / 5.45 s (1.2x) | 6.78 / 4.58 s (1.5x) |
| 1m | 32 | 56.97 / 49.37 s (1.2x) | 6.51 / 3.12 s (2.1x) | 2.28 / 2.42 s (0.9x) |
| 1m | 128 | 176.86 / 84.37 s (2.1x) | 11.71 / 8.43 s (1.4x) | 8.63 / 6.25 s (1.4x) |
| 1m | 256 | 336.57 / 135.48 s (2.5x) | 19.79 / 16.89 s (1.2x) | 13.93 / 9.53 s (1.5x) |

Recall against exact, MLX column; wgpu is within 0.015 of it everywhere:

| n | d | IVF | NN-Descent |
|---|---|---|---|
| 100k | 32 / 128 / 256 | 1.000 / 1.000 / 0.999 | 0.976 / 0.833 / 0.738 |
| 500k | 32 / 128 / 256 | 0.996 / 0.975 / 0.971 | 0.925 / 0.568 / 0.429 |
| 1m | 32 / 128 / 256 | 0.993 / 0.934 / 0.915 | 0.894 / 0.447 / 0.316 |

MLX wins exhaustive search and IVF in every cell. Exhaustive search is a GEMM,
MLX's GEMM is very good, and the lead grows with the dimension: 1.2x to 1.7x at
32 dimensions, 2.5x to 3.4x at 256. The wgpu exhaustive at 1m and 256 dimensions
takes well over five minutes per run, so don't. NN-Descent is level at 32
dimensions, and MLX pulls ahead by up to 1.5x from there.

**Look at `"ivf_mlx"`.** NN-Descent is the faster search on MLX at 1m, but IVF
keeps its recall: 0.99 at 1m and 32 dimensions, 0.92 at 256, where NN-Descent
drops to 0.32. On real data it is fast as well: on a 2.9m-cell single-cell
PCA (Tahoe-100M, 32 PCs) ann-search-rs reaches 0.95 recall with `ivf_mlx` in
4.7 s, against 9.3 to 9.5 s for NN-Descent on either GPU backend (see
`benchmarks_single_cell.md` in ann-search-rs). If you have the MLX build, pass
`"ivf_mlx"` as the ANN type and see. Raise `n_probes`, by default
`sqrt(n_list)`, to buy back recall.

NN-Descent stays the default on both GPU backends and IVF is the opt-in. The
blobs are close to a worst case for it: on 500k real cells (32 PCs), recall at
the same defaults is 0.989 for `"nndescent_mlx"`, 0.996 for the CPU
`"nndescent"` and 1.000 for `"ivf_mlx"`. The section below is why the low recall
on the 256-dimensional blobs is not a problem for the embedding.

### Low recall, close neighbours

NN-Descent, and graph-based searches in general (HNSW, Vamana and friends),
refine a graph by checking the neighbours of neighbours. In high-dimensional
blobs like these, distances within a cluster concentrate: a point's true 15
nearest neighbours are barely closer than many of its other cluster-mates.
The local joins converge on a set of neighbours that is almost as close as the
exact one, but not the exact one. Recall counts every swap as a miss, however
small the difference in distance. IVF compares exactly within the lists it
probes, so it only misses neighbours that fall into a list it did not probe.

So recall alone overstates the damage. The distance ratio (mean distance to the
neighbours found over mean distance to the exact neighbours, per point) and the
embedding tell the rest. UMAP Adam on MLX, 500 epochs, 256 dimensions, from
each MLX graph. Purity is the fraction of each point's 15 nearest neighbours in
2D that share its cluster; the second exhaustive run, with another
initialisation and seed, is the noise floor.

| n | graph | recall | distance ratio, mean / median | purity | separation |
|---|---|---|---|---|---|
| 100k | exhaustive | 1.0000 | 1.0000 / 1.0000 | 1.0000 | 62.22 |
| 100k | exhaustive, seed 2 | 1.0000 | 1.0000 / 1.0000 | 1.0000 | 65.28 |
| 100k | IVF | 1.0000 | 1.0000 / 1.0000 | 1.0000 | 62.50 |
| 100k | NN-Descent | 0.7379 | 1.0037 / 1.0030 | 1.0000 | 60.61 |
| 500k | exhaustive | 1.0000 | 1.0000 / 1.0000 | 1.0000 | 66.79 |
| 500k | exhaustive, seed 2 | 1.0000 | 1.0000 / 1.0000 | 1.0000 | 66.49 |
| 500k | IVF | 0.9694 | 1.0003 / 1.0000 | 1.0000 | 67.45 |
| 500k | NN-Descent | 0.4294 | 1.0105 / 1.0101 | 1.0000 | 66.25 |

At 0.43 recall NN-Descent's neighbours are on average 1% further away than
the exact ones, and the layout keeps every point with its cluster. Two caveats,
so nobody reads more into this than is there: the blobs are synthetic and well
separated, so purity sits at 1.0 for every graph and cannot tell them apart
beyond cluster membership. And a noise floor of two seeds is thin: NN-Descent's
separation sits just below the two exhaustive runs at both sizes, by less than
those two differ at 100k, which is too close to call.

## UMAP optimiser

| n | CPU | wgpu | MLX | MLX vs wgpu |
|---|---|---|---|---|
| 100k | 1.01 s | 0.21 s | 0.21 s | 1.0x |
| 500k | 4.59 s | 0.87 s | 0.88 s | 1.0x |
| 1m | 8.59 s | 1.83 s | 1.75 s | 1.0x |

A dead heat. Both GPU paths are about 5x faster than parallel Adam on the CPU,
and within 5% of each other.

## t-SNE optimiser

| n | CPU | wgpu | MLX | MLX vs wgpu |
|---|---|---|---|---|
| 100k | 6.86 s | 1.86 s | 1.82 s | 1.0x |
| 500k | 25.92 s | 6.68 s | 6.61 s | 1.0x |
| 1m | 48.19 s | 13.67 s | 13.56 s | 1.0x |

Level again, on best-of-three. At 1m single MLX runs sometimes took 20 to 25 s,
where wgpu never went above 15.5 s.

## Verdict

| Stage | Pick |
|---|---|
| kNN, exhaustive and IVF | MLX, 1.2x to 3.4x over wgpu; try `"ivf_mlx"` |
| kNN, NN-Descent | either at 32 dimensions, MLX above (up to 1.5x) |
| UMAP / densMAP optimiser | either |
| t-SNE / DREAMS optimiser | either |

The two mix freely: `tsne_gpu` and `dreams_gpu` take the MLX t-SNE names, and any
entry point takes a precomputed kNN graph, so an MLX search can feed the wgpu
optimiser. Skipping MLX costs nothing on the optimisers and up to 3.4x on the
search.

## Rerunning

```sh
# kNN sweep, embedding quality and the UMAP optimiser
cargo test --release --features gpu,fft_tsne,mlx,large_scale_diagnostics \
  --test umap_optimiser_compare_bench -- --nocapture --test-threads 1 --include-ignored
# t-SNE optimiser
cargo test --release --features gpu,fft_tsne,mlx,large_scale_diagnostics \
  --test tsne_optimiser_compare_bench -- --nocapture --test-threads 1 --include-ignored
```

The 500k and 1m cases are `#[ignore]`d; `--include-ignored` runs everything.
Budget about 45 minutes for the kNN sweep alone, 33 of them at 1m, nearly all
in exhaustive search. Run single tests by name (`knn_compare_100k`,
`knn_embedding_quality_500k`, `tsne_optimiser_compare_1m`, ...) to pick.
