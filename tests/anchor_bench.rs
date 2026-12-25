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

use manifolds_rs::data::graph::coo_to_adjacency_list;
use manifolds_rs::data::init::{initialise_embedding, parse_initialisation};
use manifolds_rs::training::ibumap_optimiser::*;
use manifolds_rs::training::tsne_optimiser::*;
use manifolds_rs::training::umap_optimisers::*;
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
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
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

/// Schedule and landmarks from `AN_END`, `AN_FADE`, `AN_L` and `AN_REFRESH`.
fn override_schedule(p: &mut LmcParams<f32>) {
    p.end = env_or("AN_END", &p.end.to_string()).parse().unwrap();
    p.fade = env_or("AN_FADE", &p.fade.to_string()).parse().unwrap();
    p.n_landmarks = env_or("AN_L", &p.n_landmarks.to_string()).parse().unwrap();
    p.refresh = env_or("AN_REFRESH", &p.refresh.to_string())
        .parse()
        .unwrap();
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
                    let mut p = LmcParams::anchor_tsne_default();
                    p.weight = value;
                    override_schedule(&mut p);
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

/// UMAP with and without the term, from one graph. `AN_RUNS` entries are
/// `<ibumap|adam>:<weight>`, where weight 0 is the plain optimiser, or
/// `pacmap`.
#[test]
#[ignore]
fn anchor_umap_sweep() {
    let data = read_f32(
        &env_or("AN_DATA", ""),
        env_or("AN_D", "50").parse().unwrap(),
    );
    let out = env_or("AN_OUT", "/tmp");
    let tag = env_or("AN_TAG", "");
    let verbose: usize = env_or("AN_VERBOSE", "0").parse().unwrap();
    let params = UmapParams::<f32>::default();
    let optim = &params.optim_params;
    let (graph, _, _) = construct_umap_graph(
        data.as_ref(),
        None,
        params.k,
        "kmknn".to_string(),
        &params.graph_params,
        &params.nn_params,
        optim.epochs(data.nrows()),
        42,
        0,
    )
    .unwrap();
    let adj = coo_to_adjacency_list(&graph);
    let init = parse_initialisation::<f32>(&env_or("AN_INIT", "spectral"), true, None).unwrap();

    for seed in env_or("AN_SEEDS", "1").split(',') {
        let seed: u64 = seed.parse().unwrap();
        let start = initialise_embedding(&init, 2, seed, &graph, data.as_ref()).unwrap();
        for run in env_or("AN_RUNS", "ibumap:0").split(',') {
            let (kind, weight) = run.split_once(':').unwrap_or((run, "0"));
            let weight: f32 = weight.parse().unwrap();
            let mut p = LmcParams::anchor_umap_default();
            p.weight = weight;
            override_schedule(&mut p);
            let mut lmc = LmcState::new(p, data.as_ref(), "euclidean", seed).unwrap();
            let mut embd = start.clone();
            let field = IbumapField::Displacement;
            let t = Instant::now();
            match kind {
                "ibumap" => {
                    optimise_anchor_ibumap(&mut embd, &adj, optim, field, &mut lmc, verbose)
                        .unwrap()
                }
                "adam" => {
                    optimise_anchor_adam_parallel(&mut embd, &adj, optim, &mut lmc, seed, verbose)
                        .unwrap()
                }
                "pacmap" => {
                    let y = pacmap(
                        data.as_ref(),
                        None,
                        &PacmapParams::default(),
                        seed as usize,
                        0,
                    )
                    .unwrap();
                    embd = (0..data.nrows()).map(|i| vec![y[0][i], y[1][i]]).collect();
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
