#![cfg(all(
    feature = "gpu",
    feature = "fft_tsne",
    feature = "large_scale_diagnostics"
))]

//! Timing and quality harness for the ibUMAP optimisers against `adam_gpu`,
//! driven by environment variables so one binary covers every run.
//!
//! ```sh
//! # full pipeline on a row sample of an (n x d) f32 .npy
//! IB_DATA=~/Desktop/test_data/pca_wgpu_fix.npy IB_N=1000000 IB_OPT=ibumap_gpu \
//!   IB_SEED=42 IB_OUT=/tmp/embd.npy IB_KNN_CACHE=/tmp/knn \
//!   cargo test --release --features gpu,fft_tsne,mlx,large_scale_diagnostics \
//!   --test ibumap_bench ibumap_pipeline -- --nocapture --ignored
//!
//! # repulsive field of a fixed (n x 2) embedding, both forms
//! IB_FIELD_IN=y.npy IB_FIELD_OUT=f IB_A=.. IB_B=.. cargo test ... ibumap_field_dump
//! ```
//!
//! The kNN graph is computed once per `(n, k)` with `IB_ANN` (default
//! `ivf_mlx`) and cached under `IB_KNN_CACHE`, so its time is reported once and
//! every optimiser run starts from the same graph.

use std::fs;
use std::io::{Read, Write};
use std::time::Instant;

use cubecl::wgpu::WgpuDevice;
use faer::Mat;
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;

use manifolds_rs::prelude::*;
use manifolds_rs::training::ibumap_optimiser::{ibfft_field, IbumapField, IBFFT_MAX_BOXES_CPU};
use manifolds_rs::*;

/// Neighbours per point, the UMAP default.
const K: usize = 15;

/////////
// npy //
/////////

/// Read a C-order little-endian f32 `.npy` with two dimensions.
fn read_npy_f32(path: &str) -> (Vec<f32>, usize, usize) {
    let mut buf = Vec::new();
    fs::File::open(path)
        .unwrap_or_else(|e| panic!("open {path}: {e}"))
        .read_to_end(&mut buf)
        .unwrap();
    assert_eq!(&buf[..6], b"\x93NUMPY", "not an npy file");
    let (hlen, hstart) = if buf[6] == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&buf[hstart..hstart + hlen]).unwrap();
    assert!(header.contains("'<f4'"), "need float32: {header}");
    assert!(header.contains("'fortran_order': False"), "need C order");
    let shape = header.split("'shape': (").nth(1).unwrap();
    let shape = &shape[..shape.find(')').unwrap()];
    let dims: Vec<usize> = shape
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().unwrap())
        .collect();
    assert_eq!(dims.len(), 2);
    let data: Vec<f32> = buf[hstart + hlen..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(data.len(), dims[0] * dims[1]);
    (data, dims[0], dims[1])
}

/// Write a C-order f32 `.npy` of shape `(rows, cols)`.
fn write_npy_f32(path: &str, data: &[f32], rows: usize, cols: usize) {
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = fs::File::create(path).unwrap();
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
}

/// Environment variable or a default.
fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/////////
// kNN //
/////////

/// kNN of `data`, from the cache or computed and cached.
fn knn_cached(data: &Mat<f32>, tag: &str) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) {
    let n = data.nrows();
    let dir = env_or("IB_KNN_CACHE", "/tmp/ibumap_knn");
    fs::create_dir_all(&dir).unwrap();
    let path = format!("{dir}/{tag}_{n}_{K}.bin");
    if let Ok(bytes) = fs::read(&path) {
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let (idx, dst) = words.split_at(n * K);
        println!("kNN: cached ({path})");
        return (
            idx.chunks(K)
                .map(|r| r.iter().map(|&v| v as usize).collect())
                .collect(),
            dst.chunks(K)
                .map(|r| r.iter().map(|&v| f32::from_bits(v)).collect())
                .collect(),
        );
    }
    let ann = env_or("IB_ANN", "ivf_mlx");
    let start = Instant::now();
    let (idx, dst) = run_ann_search::<f32>(
        data.as_ref(),
        K,
        ann.clone(),
        &NearestNeighbourParams::default(),
        42,
        1,
    )
    .unwrap();
    println!("kNN: {ann} in {:.2?}", start.elapsed());
    let mut words: Vec<u32> = Vec::with_capacity(2 * n * K);
    words.extend(idx.iter().flatten().map(|&v| v as u32));
    words.extend(dst.iter().flatten().map(|v| v.to_bits()));
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&path, bytes).unwrap();
    (idx, dst)
}

///////////
// Tests //
///////////

/// Nodes sampled for the kNN preservation score.
const N_QUALITY: usize = 5_000;

/// Fraction of the input kNN of `N_QUALITY` sampled nodes that are among
/// their `K` nearest neighbours in the embedding (exhaustive 2D search).
///
/// ### Params
///
/// * `embd` - Embedding `[n][2]`
/// * `knn` - Input kNN indices
///
/// ### Returns
///
/// Preservation in `[0, 1]`.
fn knn_preservation(embd: &[Vec<f32>], knn: &[Vec<usize>]) -> f64 {
    let n = embd.len();
    let mut rng = StdRng::seed_from_u64(0);
    let sample: Vec<usize> = (0..N_QUALITY.min(n))
        .map(|_| rng.random_range(0..n))
        .collect();
    let (hits, total) = sample
        .par_iter()
        .map(|&i| {
            // running top K, sorted ascending by distance
            let mut top: Vec<(f32, usize)> = Vec::with_capacity(K + 1);
            for (j, p) in embd.iter().enumerate() {
                if j == i {
                    continue;
                }
                let (a, b) = (p[0] - embd[i][0], p[1] - embd[i][1]);
                let d = a * a + b * b;
                if top.len() == K && d >= top[K - 1].0 {
                    continue;
                }
                let at = top.partition_point(|x| x.0 <= d);
                top.insert(at, (d, j));
                top.truncate(K);
            }
            let truth: Vec<usize> = knn[i].iter().copied().filter(|&j| j != i).collect();
            let hits = truth
                .iter()
                .filter(|j| top.iter().any(|x| x.1 == **j))
                .count();
            (hits, truth.len())
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    hits as f64 / total as f64
}

/// End-to-end UMAP on a row sample with one optimiser; prints the stage
/// times and writes the embedding.
#[test]
#[ignore]
fn ibumap_pipeline() {
    let path = env_or("IB_DATA", "");
    let (raw, rows, cols) = read_npy_f32(&shellexpand(&path));
    let n: usize = env_or("IB_N", &rows.to_string()).parse().unwrap();
    let seed: usize = env_or("IB_SEED", "42").parse().unwrap();
    let opt = env_or("IB_OPT", "adam_gpu");
    let epochs: usize = env_or("IB_EPOCHS", "500").parse().unwrap();

    // fixed row sample, independent of the optimiser seed
    let mut rows_idx: Vec<usize> = (0..rows).collect();
    if n < rows {
        rows_idx.shuffle(&mut StdRng::seed_from_u64(0));
        rows_idx.truncate(n);
        rows_idx.sort_unstable();
    }
    let data = Mat::<f32>::from_fn(n, cols, |i, j| raw[rows_idx[i] * cols + j]);
    drop(raw);

    let knn = knn_cached(&data, &env_or("IB_ANN", "ivf_mlx"));
    let knn_idx = knn.0.clone();
    let optim = UmapOptimParams::<f32> {
        n_epochs: Some(epochs),
        ..UmapOptimParams::default_2d()
    };
    let defaults = UmapParamsGpu::<f32>::default();
    let device = WgpuDevice::default();
    let start = Instant::now();

    let t = Instant::now();
    let (graph, _, _) = construct_umap_graph_gpu(
        data.as_ref(),
        Some(knn),
        K,
        defaults.ann_type.clone(),
        &defaults.graph_params,
        &defaults.nn_params,
        epochs,
        device.clone().into(),
        seed,
        0,
    )
    .unwrap();
    println!("graph: {:.2?}", t.elapsed());

    // the same start for every optimiser: a saved init if given, else spectral
    let t = Instant::now();
    let mut embd: Vec<Vec<f32>> = match std::env::var("IB_INIT") {
        Ok(p) => {
            let (v, rows, _) = read_npy_f32(&p);
            assert_eq!(rows, n);
            v.chunks(2).map(|c| c.to_vec()).collect()
        }
        Err(_) => {
            let init = parse_initialisation::<f32>("spectral", false, None).unwrap();
            initialise_embedding(&init, 2, seed as u64, &graph, data.as_ref()).unwrap()
        }
    };
    println!("init: {:.2?}", t.elapsed());
    if let Ok(p) = std::env::var("IB_INIT_OUT") {
        let flat: Vec<f32> = embd.iter().flatten().copied().collect();
        write_npy_f32(&p, &flat, n, 2);
    }

    let graph_adj = manifolds_rs::data::graph::coo_to_adjacency_list(&graph);
    drop(graph);
    let t = Instant::now();
    match opt.as_str() {
        "adam_gpu" => manifolds_rs::training::umap_optimiser_gpu::optimise_embedding_adam_gpu(
            &mut embd,
            &graph_adj,
            &optim,
            None,
            device.clone().into(),
            seed as u64,
            0,
        )
        .unwrap(),
        "adam_v06_gpu" => {
            manifolds_rs::training::umap_optimiser_v06_gpu::optimise_embedding_adam_v06_gpu(
                &mut embd,
                &graph_adj,
                &optim,
                false,
                device.clone().into(),
                seed as u64,
                0,
            )
            .unwrap()
        }
        #[cfg(mlx_available)]
        "adam_mlx" => manifolds_rs::mlx::umap_optimiser_mlx::optimise_embedding_adam_mlx(
            &mut embd,
            &graph_adj,
            &optim,
            None,
            seed as u64,
            0,
        )
        .unwrap(),
        #[cfg(mlx_available)]
        "adam_v06_mlx" => {
            manifolds_rs::mlx::umap_optimiser_v06_mlx::optimise_embedding_adam_v06_mlx(
                &mut embd,
                &graph_adj,
                &optim,
                false,
                seed as u64,
                0,
            )
            .unwrap()
        }
        "ibumap" | "ibumap_moments" => {
            let field = if opt == "ibumap" {
                IbumapField::Displacement
            } else {
                IbumapField::Moments
            };
            manifolds_rs::training::ibumap_optimiser::optimise_embedding_ibumap(
                &mut embd, &graph_adj, &optim, field, 0,
            )
            .unwrap()
        }
        "ibumap_gpu" => {
            manifolds_rs::training::ibumap_optimiser_gpu::optimise_embedding_ibumap_gpu(
                &mut embd,
                &graph_adj,
                &optim,
                device.clone().into(),
                0,
            )
            .unwrap()
        }
        #[cfg(mlx_available)]
        "ibumap_mlx" => manifolds_rs::mlx::ibumap_optimiser_mlx::optimise_embedding_ibumap_mlx(
            &mut embd, &graph_adj, &optim, 0,
        )
        .unwrap(),
        other => panic!("unknown IB_OPT {other}"),
    }
    println!("optimiser {opt}: {:.2?}", t.elapsed());
    println!("kNN preservation: {:.4}", knn_preservation(&embd, &knn_idx));
    println!(
        "{opt}: graph+init+optimiser {:.2?} (n = {n}, seed {seed})",
        start.elapsed()
    );

    let out = env_or("IB_OUT", "/tmp/ibumap_embd.npy");
    let flat: Vec<f32> = embd.iter().flatten().copied().collect();
    write_npy_f32(&out, &flat, n, 2);
    // row sample, so the caller can line the embedding up with the data
    let idx: Vec<f32> = rows_idx.iter().map(|&i| i as f32).collect();
    write_npy_f32(&format!("{out}.rows.npy"), &idx, n, 1);
}

/// Full UMAP through the public entry points, one optimiser per run, from a
/// cached kNN graph: `umap_gpu` for the wgpu optimisers, `umap` for the rest.
/// Defaults throughout, bar `IB_INIT_METHOD` (default `spectral`). Prints the
/// time from graph to embedding and writes the embedding.
#[test]
#[ignore]
fn umap_end_to_end() {
    let path = env_or("IB_DATA", "");
    let (raw, rows, cols) = read_npy_f32(&shellexpand(&path));
    let seed: usize = env_or("IB_SEED", "42").parse().unwrap();
    let opt = env_or("IB_OPT", "adam_parallel");
    let init = env_or("IB_INIT_METHOD", "spectral");
    let data = Mat::<f32>::from_fn(rows, cols, |i, j| raw[i * cols + j]);
    drop(raw);

    let knn = knn_cached(&data, &env_or("IB_ANN", "ivf_mlx"));
    let knn_idx = knn.0.clone();
    let knn = (env_or("IB_PRECOMP", "1") == "1").then_some(knn);
    let t = Instant::now();
    let embd = if opt.ends_with("_gpu") {
        let params = UmapParamsGpu::<f32> {
            optimiser: opt.clone(),
            initialisation: init.clone(),
            ..UmapParamsGpu::default()
        };
        umap_gpu(
            data.as_ref(),
            knn,
            &params,
            WgpuDevice::default().into(),
            seed,
            1,
        )
        .unwrap()
    } else {
        let params = UmapParams::<f32> {
            optimiser: opt.clone(),
            initialisation: init.clone(),
            ..UmapParams::default()
        };
        umap(data.as_ref(), knn, &params, seed, 1).unwrap()
    };
    let secs = t.elapsed().as_secs_f64();
    // the entry points return [n_dim][n]
    let embd: Vec<Vec<f32>> = (0..rows).map(|i| vec![embd[0][i], embd[1][i]]).collect();
    let pres = knn_preservation(&embd, &knn_idx);
    println!("RESULT opt={opt} init={init} n={rows} secs={secs:.2} knn_pres={pres:.4}");

    let out = env_or("IB_OUT", "/tmp/umap_embd.npy");
    let flat: Vec<f32> = embd.iter().flatten().copied().collect();
    write_npy_f32(&out, &flat, rows, 2);
}

/// Repulsive field of a fixed embedding, both forms, for the check against
/// the ibUMAP Python code.
#[test]
#[ignore]
fn ibumap_field_dump() {
    let (y, n, d) = read_npy_f32(&env_or("IB_FIELD_IN", ""));
    assert_eq!(d, 2);
    let a: f32 = env_or("IB_A", "1.0").parse().unwrap();
    let b: f32 = env_or("IB_B", "1.0").parse().unwrap();
    let xs: Vec<f32> = y.chunks(2).map(|p| p[0]).collect();
    let ys: Vec<f32> = y.chunks(2).map(|p| p[1]).collect();
    let out = env_or("IB_FIELD_OUT", "/tmp/ibumap_field");
    for (field, tag) in [
        (IbumapField::Moments, "moments"),
        (IbumapField::Displacement, "displacement"),
    ] {
        let f = ibfft_field(&xs, &ys, field, a, b, 1.0, IBFFT_MAX_BOXES_CPU);
        write_npy_f32(&format!("{out}_{tag}.npy"), &f, n, 2);
    }
}

/// Expand a leading `~` to the home directory.
fn shellexpand(p: &str) -> String {
    match p.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", std::env::var("HOME").unwrap()),
        None => p.to_string(),
    }
}
