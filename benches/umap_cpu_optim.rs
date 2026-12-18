//! Timing harness for the UMAP Adam optimisers on real data: `adam_v06` and
//! `adam_parallel` on CPU, plus their wgpu (feature `gpu`) and MLX
//! (`cfg(mlx_available)`) versions.
//!
//! Reads a raw row-major `f32` matrix, builds the UMAP graph and the
//! recursive initialisation once, then times each optimiser `BENCH_REPEATS`
//! times from the same start. Quality is the fraction of each sampled node's
//! input kNN that are also among its kNN in the embedding.
//!
//! ```sh
//! BENCH_DATA=/path/x.f32 BENCH_DIM=32 \
//!   cargo bench --features large_scale_diagnostics --bench umap_cpu_optim
//! ```
//!
//! Env vars: `BENCH_DATA` (required), `BENCH_DIM` (default 32),
//! `BENCH_EPOCHS` (default 200), `BENCH_REPEATS` (default 3), `BENCH_OPT`
//! (comma-separated from `v06`, `adam`, `v06_gpu`, `adam_gpu`, `v06_mlx`,
//! `adam_mlx`; default `v06,adam`).

use std::time::Instant;

use faer::Mat;
use manifolds_rs::construct_umap_graph;
use manifolds_rs::data::graph::coo_to_adjacency_list;
use manifolds_rs::data::recursive_init::recursive_layout;
use manifolds_rs::prelude::*;
use manifolds_rs::training::umap_optimiser_v06::optimise_embedding_adam_v06;
use manifolds_rs::training::umap_optimisers::{optimise_embedding_adam_parallel, UmapOptimParams};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;

/// Neighbours per node in the UMAP graph and in the quality score.
const K: usize = 15;

/// Nodes sampled for the kNN preservation score.
const N_QUALITY: usize = 5_000;

/// Seed for the graph, the initialisation and the optimisers.
const SEED: u64 = 42;

/// Read an environment variable, falling back to a default.
///
/// ### Params
///
/// * `key` - Variable name
/// * `default` - Value when unset or unparsable
///
/// ### Returns
///
/// The parsed value.
fn env_or<V: std::str::FromStr>(key: &str, default: V) -> V {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Fraction of the input kNN of `N_QUALITY` sampled nodes that are among
/// their `K` nearest neighbours in the embedding (exhaustive 2D search).
///
/// ### Params
///
/// * `embd` - Embedding `[n][2]`
/// * `knn` - Input kNN indices, self excluded
///
/// ### Returns
///
/// Preservation in `[0, 1]`.
fn knn_preservation(embd: &[Vec<f32>], knn: &[Vec<usize>]) -> f64 {
    let n = embd.len();
    let mut rng = StdRng::seed_from_u64(SEED);
    let sample: Vec<usize> = (0..N_QUALITY.min(n))
        .map(|_| rng.random_range(0..n))
        .collect();
    let hits: usize = sample
        .par_iter()
        .map(|&i| {
            let mut d: Vec<(f32, usize)> = embd
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(j, p)| {
                    let (a, b) = (p[0] - embd[i][0], p[1] - embd[i][1]);
                    (a * a + b * b, j)
                })
                .collect();
            d.select_nth_unstable_by(K, |x, y| x.0.total_cmp(&y.0));
            let near: Vec<usize> = d[..K].iter().map(|x| x.1).collect();
            knn[i].iter().take(K).filter(|j| near.contains(j)).count()
        })
        .sum();
    hits as f64 / (sample.len() * K) as f64
}

/// Time one optimiser `repeats` times from the same start.
///
/// ### Params
///
/// * `name` - Label
/// * `init` - Shared initial embedding
/// * `knn` - Input kNN for the quality score
/// * `n_epochs` - Epochs per run, for the per-epoch figure
/// * `repeats` - Timed runs
/// * `run` - Runs the optimiser in place
fn time_opt(
    name: &str,
    init: &[Vec<f32>],
    knn: &[Vec<usize>],
    n_epochs: usize,
    repeats: usize,
    run: impl Fn(&mut Vec<Vec<f32>>),
) {
    let mut times = Vec::with_capacity(repeats);
    let mut last = Vec::new();
    for _ in 0..repeats {
        let mut embd = init.to_vec();
        let start = Instant::now();
        run(&mut embd);
        times.push(start.elapsed().as_secs_f64());
        assert!(embd.iter().flatten().all(|x| x.is_finite()), "{name}: NaN");
        last = embd;
    }
    let best = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let worst = times.iter().cloned().fold(0.0, f64::max);
    println!(
        "  {name:<14} best {best:>7.3} s | worst {worst:>7.3} s | {:.2} ms/epoch | knn preservation {:.4}",
        best * 1e3 / n_epochs as f64,
        knn_preservation(&last, knn)
    );
}

fn main() {
    let path = std::env::var("BENCH_DATA").expect("set BENCH_DATA to a raw f32 file");
    let dim: usize = env_or("BENCH_DIM", 32);
    let n_epochs: usize = env_or("BENCH_EPOCHS", 200);
    let repeats: usize = env_or("BENCH_REPEATS", 3);
    let which: String = env_or("BENCH_OPT", "v06,adam".to_string());
    let want = |name: &str| which.split(',').any(|w| w == name);

    let bytes = std::fs::read(&path).expect("cannot read BENCH_DATA");
    let flat: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let n = flat.len() / dim;
    let data = Mat::from_fn(n, dim, |i, j| flat[i * dim + j]);

    let start = Instant::now();
    let (graph, knn, _) = construct_umap_graph::<f32>(
        data.as_ref(),
        None,
        K,
        "nndescent".to_string(),
        &UmapGraphParams::default(),
        &NearestNeighbourParams::default(),
        n_epochs,
        SEED as usize,
        0,
    )
    .expect("graph construction failed");
    let adj = coo_to_adjacency_list(&graph);
    let params = UmapOptimParams::<f32> {
        n_epochs: Some(n_epochs),
        ..Default::default()
    };
    println!(
        "n = {n}, d = {dim}, k = {K}, {n_epochs} epochs, {} threads (graph {:.2?}, not timed)",
        rayon::current_num_threads(),
        start.elapsed()
    );

    let start = Instant::now();
    let init = recursive_layout(&graph, data.as_ref(), 2, params.a, params.b, None, SEED)
        .expect("recursive init failed");
    println!("  recursive init {:.3} s", start.elapsed().as_secs_f64());

    if want("v06") {
        time_opt("adam_v06", &init, &knn, n_epochs, repeats, |e| {
            optimise_embedding_adam_v06(e, &adj, &params, true, SEED, 0).unwrap()
        });
    }
    if want("adam") {
        time_opt("adam_parallel", &init, &knn, n_epochs, repeats, |e| {
            optimise_embedding_adam_parallel(e, &adj, &params, None, SEED, 0).unwrap()
        });
    }
    #[cfg(feature = "gpu")]
    {
        use manifolds_rs::training::umap_optimiser_gpu::optimise_embedding_adam_gpu;
        use manifolds_rs::training::umap_optimiser_v06_gpu::optimise_embedding_adam_v06_gpu;
        let device = cubecl::wgpu::WgpuDevice::default();
        if want("v06_gpu") {
            time_opt("adam_v06_gpu", &init, &knn, n_epochs, repeats, |e| {
                optimise_embedding_adam_v06_gpu(
                    e,
                    &adj,
                    &params,
                    true,
                    device.clone().into(),
                    SEED,
                    0,
                )
                .unwrap()
            });
        }
        if want("adam_gpu") {
            time_opt("adam_gpu", &init, &knn, n_epochs, repeats, |e| {
                optimise_embedding_adam_gpu(e, &adj, &params, None, device.clone().into(), SEED, 0)
                    .unwrap()
            });
        }
    }
    #[cfg(mlx_available)]
    {
        use manifolds_rs::mlx::umap_optimiser_mlx::optimise_embedding_adam_mlx;
        use manifolds_rs::mlx::umap_optimiser_v06_mlx::optimise_embedding_adam_v06_mlx;
        if want("v06_mlx") {
            time_opt("adam_v06_mlx", &init, &knn, n_epochs, repeats, |e| {
                optimise_embedding_adam_v06_mlx(e, &adj, &params, true, SEED, 0).unwrap()
            });
        }
        if want("adam_mlx") {
            time_opt("adam_mlx", &init, &knn, n_epochs, repeats, |e| {
                optimise_embedding_adam_mlx(e, &adj, &params, None, SEED, 0).unwrap()
            });
        }
    }
}
