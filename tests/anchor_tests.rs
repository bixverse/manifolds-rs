#![cfg(feature = "fft_tsne")]

//! Integration tests for anchor t-SNE.

mod commons;

use commons::{create_diagnostic_data, pearson};
use faer::Mat;
use manifolds_rs::prelude::*;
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
    for approx in ["fft", "fft_3k", "fft_spline"] {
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
