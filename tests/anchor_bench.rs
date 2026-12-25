#![cfg(all(feature = "fft_tsne", feature = "large_scale_diagnostics"))]

//! Embedding dumps for the anchor term, scored outside the crate. Driven by
//! environment variables, one process per sweep:
//!
//! ```sh
//! # AN_DATA is row-major little-endian f32, samples x AN_D
//! AN_DATA=mnist.f32 AN_D=50 AN_OUT=/tmp/out AN_SEEDS=1,2,3 \
//!   AN_RUNS=plain,dreams:0.15,anchor:0.03 \
//!   cargo test --release --features fft_tsne,large_scale_diagnostics \
//!   --test anchor_bench anchor_tsne_sweep -- --nocapture --ignored
//! ```

use std::fs;
use std::time::Instant;

use faer::Mat;

use manifolds_rs::data::init::{initialise_embedding, parse_initialisation};
use manifolds_rs::training::tsne_optimiser::*;
use manifolds_rs::utils::dreams::dreams_setup;
use manifolds_rs::utils::lmc::*;
use manifolds_rs::*;

/// Environment variable, or a default.
fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/// Row-major f32 file as a matrix with `d` columns.
fn read_f32(path: &str, d: usize) -> Mat<f32> {
    let raw: Vec<f32> = fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Mat::from_fn(raw.len() / d, d, |i, j| raw[i * d + j])
}

/// Write an embedding as row-major f32.
fn write_f32(path: &str, embd: &[Vec<f32>]) {
    let bytes: Vec<u8> = embd
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(path, bytes).unwrap();
}

/// t-SNE with and without the term, from one affinity graph.
#[test]
#[ignore]
fn anchor_tsne_sweep() {
    let data = read_f32(
        &env_or("AN_DATA", ""),
        env_or("AN_D", "50").parse().unwrap(),
    );
    let out = env_or("AN_OUT", "/tmp");
    let verbose: usize = env_or("AN_VERBOSE", "0").parse().unwrap();
    let mut params = TsneParams::<f32>::default();
    // learning rate as n / AN_LR_DIV
    if let Ok(div) = std::env::var("AN_LR_DIV") {
        params.optim_params.lr = Some(data.nrows() as f32 / div.parse::<f32>().unwrap());
    }
    let tag = env_or("AN_TAG", "");

    let t = Instant::now();
    let (graph, _, _) = construct_tsne_graph(
        data.as_ref(),
        None,
        params.perplexity,
        "kmknn".to_string(),
        &params.nn_params,
        42,
        0,
    )
    .unwrap();
    println!("graph {:.2?}", t.elapsed());
    let init = parse_initialisation::<f32>("pca", true, None).unwrap();

    for seed in env_or("AN_SEEDS", "1").split(',') {
        let seed: u64 = seed.parse().unwrap();
        for run in env_or("AN_RUNS", "plain").split(',') {
            let (kind, value) = run.split_once(':').unwrap_or((run, "0"));
            let value: f32 = value.parse().unwrap();
            let mut embd = initialise_embedding(&init, 2, seed, &graph, data.as_ref()).unwrap();
            let optim = &params.optim_params;
            let t = Instant::now();
            match kind {
                "plain" => {
                    optimise_fft_spline_tsne(&mut embd, optim, &graph, None, None, verbose).unwrap()
                }
                "dreams" => {
                    let (start, state) =
                        dreams_setup(data.as_ref(), None, value, true, seed).unwrap();
                    embd = start;
                    optimise_fft_spline_tsne(&mut embd, optim, &graph, None, Some(&state), verbose)
                        .unwrap()
                }
                "anchor" => {
                    let p = LmcParams {
                        weight: value,
                        fade: env_or("AN_FADE", "0.2").parse().unwrap(),
                        n_landmarks: env_or("AN_L", "64").parse().unwrap(),
                        refresh: env_or("AN_REFRESH", "4").parse().unwrap(),
                    };
                    let mut lmc = LmcState::new(p, data.as_ref(), "euclidean", seed).unwrap();
                    let opt = TsneOpt::FftSpline;
                    optimise_anchor_tsne(&mut embd, optim, &graph, &mut lmc, &opt, verbose).unwrap()
                }
                other => panic!("unknown run {other}"),
            }
            println!("{run} seed {seed}: {:.2?}", t.elapsed());
            write_f32(
                &format!("{out}/{}{tag}_{seed}.f32", run.replace(':', "-")),
                &embd,
            );
        }
    }
}
