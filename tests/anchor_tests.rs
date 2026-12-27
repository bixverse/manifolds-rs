#![cfg(feature = "fft_tsne")]

//! Integration tests for anchor t-SNE and anchor UMAP.

mod commons;

use commons::{create_diagnostic_data, pearson};
use faer::Mat;
use manifolds_rs::data::graph::coo_to_adjacency_list;
use manifolds_rs::prelude::*;
use manifolds_rs::training::ibumap_optimiser::*;
use manifolds_rs::training::tsne_optimiser::*;
use manifolds_rs::training::umap_optimisers::*;
use manifolds_rs::*;

/// Correlation of pairwise distances between data and embedding.
fn distance_correlation(data: &Mat<f64>, embd: &[Vec<f64>]) -> f64 {
    let n = data.nrows();
    let (mut high, mut low) = (Vec::new(), Vec::new());
    for i in (0..n).step_by(3) {
        for j in (i + 1..n).step_by(7) {
            let sq: f64 = (0..data.ncols())
                .map(|k| (data[(i, k)] - data[(j, k)]).powi(2))
                .sum();
            high.push(sq.sqrt());
            low.push((embd[0][i] - embd[0][j]).hypot(embd[1][i] - embd[1][j]));
        }
    }
    pearson(&high, &low)
}

#[test]
fn anchor_tsne_integration_01_improves_distance_correlation() {
    let (data, _) = create_diagnostic_data(100, 20, 42);
    let mut params = AnchorTsneParams::<f64>::default();
    params.tsne_params.optim_params.n_epochs = 500;
    let mut approxes = vec!["fft", "fft_3k", "fft_spline"];
    if cfg!(mlx_available) {
        approxes.extend(["fft_3k_mlx", "fft_spline_mlx"]);
    }
    for approx in approxes {
        let plain = tsne(data.as_ref(), None, &params.tsne_params, approx, 42, 0).unwrap();
        let anchor = anchor_tsne(data.as_ref(), None, &params, approx, 42, 0).unwrap();
        assert!(anchor.iter().flatten().all(|v| v.is_finite()));
        let (p, a) = (
            distance_correlation(&data, &plain),
            distance_correlation(&data, &anchor),
        );
        assert!(a > p, "{approx}: anchor {a:.3} vs plain {p:.3}");
    }
}

#[test]
fn anchor_tsne_integration_02_rejects_other_optimisers() {
    let (data, _) = create_diagnostic_data(50, 10, 42);
    let params = AnchorTsneParams::<f64>::default();
    let res = anchor_tsne(data.as_ref(), None, &params, "bh", 42, 0);
    assert!(matches!(
        res,
        Err(ManifoldsError::UnsupportedCombination { .. })
    ));
}

#[test]
fn anchor_umap_integration_03_weight_zero_is_plain_and_threads_agree() {
    let (data, _) = create_diagnostic_data(100, 10, 42);
    let params = UmapParams::<f64>::default();
    let optim = &params.optim_params;
    let (graph, _, _) = construct_umap_graph(
        data.as_ref(),
        None,
        params.k,
        "exhaustive".to_string(),
        &params.graph_params,
        &params.nn_params,
        500,
        42,
        0,
    )
    .unwrap();
    let adj = coo_to_adjacency_list(&graph);
    let start: Vec<Vec<f64>> = (0..data.nrows())
        .map(|i| vec![data[(i, 0)], data[(i, 1)]])
        .collect();
    let field = IbumapField::Displacement;

    for ibumap in [true, false] {
        let run = |weight: f64, threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let p = LmcParams::new(weight, 1.0, 0.2, None, None);
                let mut lmc = LmcState::new(p, data.as_ref(), "euclidean", 1).unwrap();
                let mut e = start.clone();
                if ibumap {
                    optimise_anchor_ibumap(&mut e, &adj, optim, field, &mut lmc, 0).unwrap();
                } else {
                    optimise_anchor_adam_parallel(&mut e, &adj, optim, &mut lmc, 1, 0).unwrap();
                }
                e
            })
        };
        let mut plain = start.clone();
        if ibumap {
            optimise_embedding_ibumap(&mut plain, &adj, optim, field, 0).unwrap();
        } else {
            optimise_embedding_adam_parallel(&mut plain, &adj, optim, None, 1, 0).unwrap();
        }
        assert_eq!(run(0.0, 4), plain);
        let on = run(0.1, 4);
        assert_ne!(on, plain);
        assert_eq!(on, run(0.1, 1));
    }
}

#[test]
fn anchor_umap_integration_04_improves_distance_correlation() {
    let (data, _) = create_diagnostic_data(100, 20, 42);
    let mut params = AnchorUmapParams::<f64>::default();
    let mut optimisers = vec!["ibumap", "adam_parallel"];
    if cfg!(mlx_available) {
        optimisers.push("ibumap_mlx");
    }
    for optimiser in optimisers {
        params.umap_params.optimiser = optimiser.to_string();
        params.umap_params.initialisation = "random".to_string();
        let plain = umap(data.as_ref(), None, &params.umap_params, 42, 0).unwrap();
        let anchor = anchor_umap(data.as_ref(), None, &params, 42, 0).unwrap();
        assert!(anchor.iter().flatten().all(|v| v.is_finite()));
        let (p, a) = (
            distance_correlation(&data, &plain),
            distance_correlation(&data, &anchor),
        );
        assert!(a > p, "{optimiser}: anchor {a:.3} vs plain {p:.3}");
    }
}

#[test]
fn anchor_umap_integration_05_rejects_what_it_cannot_run() {
    let (data, _) = create_diagnostic_data(50, 10, 42);
    let mut params = AnchorUmapParams::<f64>::default();
    params.umap_params.n_dim = 3;
    assert!(matches!(
        anchor_umap(data.as_ref(), None, &params, 42, 0),
        Err(ManifoldsError::IncorrectDim { n_dim: 3 })
    ));
    params.umap_params.n_dim = 2;
    params.umap_params.optimiser = "sgd".to_string();
    assert!(matches!(
        anchor_umap(data.as_ref(), None, &params, 42, 0),
        Err(ManifoldsError::UnsupportedCombination { .. })
    ));
}

#[test]
fn anchor_optimisers_reject_a_state_of_another_size() {
    let (data, _) = create_diagnostic_data(50, 10, 42);
    let n = data.nrows() - 1;
    let mut embd = vec![vec![0.0f64; 2]; n];
    let mut lmc = LmcState::new(
        LmcParams::anchor_tsne_default(),
        data.as_ref(),
        "euclidean",
        42,
    )
    .unwrap();
    let mismatch = |res| matches!(res, Err(ManifoldsError::GraphSizeMismatch { .. }));

    let coo = CoordinateList {
        row_indices: vec![],
        col_indices: vec![],
        values: vec![],
        n_samples: n,
    };
    let params = TsneOptimParams::default();
    let opt = TsneOpt::FftSpline;
    assert!(mismatch(optimise_anchor_tsne(
        &mut embd, &params, &coo, &mut lmc, &opt, 0
    )));

    let graph = vec![vec![]; n];
    let params = UmapOptimParams::default_2d();
    let field = IbumapField::Displacement;
    assert!(mismatch(optimise_anchor_ibumap(
        &mut embd, &graph, &params, field, &mut lmc, 0
    )));
    assert!(mismatch(optimise_anchor_adam_parallel(
        &mut embd, &graph, &params, &mut lmc, 42, 0
    )));
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use commons::mat_to_f32;
    use cubecl::wgpu::WgpuDevice;

    /// Widen an embedding for [`distance_correlation`].
    fn widen(embd: &[Vec<f32>]) -> Vec<Vec<f64>> {
        embd.iter()
            .map(|axis| axis.iter().map(|&v| v as f64).collect())
            .collect()
    }

    #[test]
    fn anchor_tsne_gpu_integration_06_improves_distance_correlation() {
        let (data, _) = create_diagnostic_data(100, 20, 42);
        let data32 = mat_to_f32(data.clone());
        let mut params = AnchorTsneParamsGpu::<f32>::default();
        params.tsne_params.optim_params.n_epochs = 500;
        let mut approxes = vec!["fft_3k_gpu", "fft_spline_gpu", "fft_spline"];
        if cfg!(mlx_available) {
            approxes.push("fft_spline_mlx");
        }
        for approx in approxes {
            let device = || WgpuDevice::default().into();
            let x = data32.as_ref();
            let plain = tsne_gpu(x, None, &params.tsne_params, approx, device(), 42, 0).unwrap();
            let anchor = anchor_tsne_gpu(x, None, &params, approx, device(), 42, 0).unwrap();
            assert!(anchor.iter().flatten().all(|v| v.is_finite()));
            let (p, a) = (
                distance_correlation(&data, &widen(&plain)),
                distance_correlation(&data, &widen(&anchor)),
            );
            assert!(a > p, "{approx}: anchor {a:.3} vs plain {p:.3}");
        }
    }

    #[test]
    fn anchor_umap_gpu_integration_07_improves_distance_correlation() {
        let (data, _) = create_diagnostic_data(100, 20, 42);
        let data32 = mat_to_f32(data.clone());
        let mut params = AnchorUmapParamsGpu::<f32>::default();
        params.umap_params.initialisation = "random".to_string();
        let mut optimisers = vec!["ibumap_gpu", "ibumap", "adam_parallel"];
        if cfg!(mlx_available) {
            optimisers.push("ibumap_mlx");
        }
        for optimiser in optimisers {
            params.umap_params.optimiser = optimiser.to_string();
            let device = || WgpuDevice::default().into();
            let x = data32.as_ref();
            let plain = umap_gpu(x, None, &params.umap_params, device(), 42, 0).unwrap();
            let anchor = anchor_umap_gpu(x, None, &params, device(), 42, 0).unwrap();
            assert!(anchor.iter().flatten().all(|v| v.is_finite()));
            let (p, a) = (
                distance_correlation(&data, &widen(&plain)),
                distance_correlation(&data, &widen(&anchor)),
            );
            assert!(a > p, "{optimiser}: anchor {a:.3} vs plain {p:.3}");
        }
    }

    #[test]
    fn anchor_gpu_integration_08_rejects_what_it_cannot_run() {
        let (data, _) = create_diagnostic_data(50, 10, 42);
        let data = mat_to_f32(data);
        let device = || WgpuDevice::default().into();

        let tsne_params = AnchorTsneParamsGpu::<f32>::default();
        assert!(matches!(
            anchor_tsne_gpu(data.as_ref(), None, &tsne_params, "bh", device(), 42, 0),
            Err(ManifoldsError::UnsupportedCombination { .. })
        ));

        let mut params = AnchorUmapParamsGpu::<f32>::default();
        params.umap_params.optimiser = "adam_gpu".to_string();
        assert!(matches!(
            anchor_umap_gpu(data.as_ref(), None, &params, device(), 42, 0),
            Err(ManifoldsError::UnsupportedCombination { .. })
        ));
        params.umap_params.optimiser = "ibumap_gpu".to_string();
        params.umap_params.n_dim = 3;
        assert!(matches!(
            anchor_umap_gpu(data.as_ref(), None, &params, device(), 42, 0),
            Err(ManifoldsError::IncorrectDim { n_dim: 3 })
        ));
    }
}
