"""Benchmark manifolds-rs against the Python reference implementations.

`run` times every (dataset, size, method, seed) in its own process, one at a
time, and adds a row to `runs.csv`. `score` rates the stored embeddings and adds
rows to `scores.csv`. Both skip what is already there, so an interrupted run
resumes. `run --cold` times a fresh session, import and compilation included,
into `cold.csv`. Run from `python/`:

    uv run --no-sync python benchmarks/run.py run --size 10000 --seed 0
    uv run --no-sync python benchmarks/run.py score
"""

import gzip
import json
import os
import pickle
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlretrieve

import click
import numpy as np
import polars as pl
from beartype import beartype
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

###########
# Globals #
###########

HERE: Path = Path(__file__).resolve().parent
CACHE: Path = HERE / ".cache"
RUNS: Path = HERE / "runs.csv"
SCORES: Path = HERE / "scores.csv"
COLD: Path = HERE / "cold.csv"

MAMMOTH_URL: str = (
    "https://raw.githubusercontent.com/PAIR-code/understanding-umap/"
    "master/raw_data/mammoth_umap.json"
)
MOUSE_URL: str = "https://file.biolab.si/opentsne/benchmark/10x_mouse_zheng.pkl.gz"
DBPEDIA_URL: str = (
    "https://huggingface.co/datasets/Qdrant/"
    "dbpedia-entities-openai3-text-embedding-3-small-512-100K/"
    "resolve/main/data/train-00000-of-00001.parquet"
)

DATASETS: tuple[str, ...] = ("mammoth", "mnist", "fashion_mnist", "mouse", "dbpedia")

N_NEIGHBORS: int = 15
MIN_DIST: float = 0.1
PERPLEXITY: float = 30.0
TSNE_EARLY: int = 250
TSNE_TOTAL: int = 750

# Above 4096 rows, or umap-learn skips the numba kNN path it uses at scale and
# the timed run pays for compiling it.
WARMUP_ROWS: int = 5000

K_LOCAL: int = 15
N_ANCHORS: int = 10_000
N_PAIRS: int = 1_000_000
CHUNK: int = 100

THREAD_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "RAYON_NUM_THREADS",
)

############
# Datasets #
############


@beartype
def fetch(url: str) -> Path:
    """Download `url` into the cache once."""
    path = CACHE / "raw" / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        urlretrieve(url, partial)
        partial.rename(path)
    return path


@beartype
def load_raw(name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """The full dataset and its labels, `None` where it has none."""
    match name:
        case "mammoth":
            raw = json.loads(fetch(MAMMOTH_URL).read_text())
            return np.asarray(raw["3d"]), None
        case "mnist" | "fashion_mnist":
            from sklearn.datasets import fetch_openml

            openml = {"mnist": "mnist_784", "fashion_mnist": "Fashion-MNIST"}[name]
            x, y = fetch_openml(
                openml, version=1, as_frame=False, parser="liac-arff", return_X_y=True
            )
            return x / 255, y
        case "mouse":
            with gzip.open(fetch(MOUSE_URL)) as f:
                raw = pickle.load(f)
            return raw["pca_50"], raw["CellType1"]
        case "dbpedia":
            df = pl.read_parquet(fetch(DBPEDIA_URL))
            column = next(c for c in df.columns if "embedding" in c)
            return np.stack(df[column].to_list()), None
        case _:
            raise click.BadParameter(f"Unknown dataset '{name}'")


@beartype
def prepare(name: str, size: int) -> Path | None:
    """Write a fixed random subsample as `.npz`, `None` if the data is smaller."""
    path = CACHE / "data" / f"{name}_{size}.npz"
    if path.exists():
        return path
    x, y = load_raw(name)
    if len(x) < size:
        return None
    rows = np.random.default_rng(0).permutation(len(x))[:size]
    labels = np.zeros(0, dtype=np.int64)
    if y is not None:
        labels = np.unique(np.asarray(y)[rows].astype(str), return_inverse=True)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=np.ascontiguousarray(x[rows], dtype=np.float32), labels=labels)
    return path


###########
# Methods #
###########


# The reference packages are imported inside the builders, so a worker only
# loads, and only pays memory for, the library it measures.


@beartype
def ours(cls: str, **params: object) -> Callable[[np.ndarray, int], np.ndarray]:
    """A manifolds-rs estimator as a `(x, seed) -> embedding` function."""

    def fit(x: np.ndarray, seed: int) -> np.ndarray:
        import manifolds_rs as mf

        return getattr(mf, cls)(seed=seed, **params).fit_transform(x)

    return fit


@beartype
def ours_tsne(cls: str, approx: str) -> Callable[[np.ndarray, int], np.ndarray]:
    """A manifolds-rs t-SNE variant on the shared schedule."""

    def fit(x: np.ndarray, seed: int) -> np.ndarray:
        import manifolds_rs as mf

        return getattr(mf, cls)(
            perplexity=PERPLEXITY,
            n_epochs=TSNE_TOTAL,
            approx=approx,
            optim_params=mf.TsneOptim(early_exag_iter=TSNE_EARLY),
            seed=seed,
        ).fit_transform(x)

    return fit


@beartype
def pca(x: np.ndarray, seed: int) -> np.ndarray:
    """The linear baseline."""
    from sklearn.decomposition import PCA

    return PCA(2, random_state=seed).fit_transform(x)


@beartype
def umap_learn(*, legacy: bool) -> Callable[[np.ndarray, int], np.ndarray]:
    """umap-learn, multi-threaded, on its 0.5 or its 0.6 pipeline.

    Version 0.6 still defaults to the legacy pipeline (spectral start, SGD); the
    new one has the recursive start and Adam. A `random_state` would force it
    onto one thread, so the seed goes unused and repeats differ by its own
    randomness.
    """

    def fit(x: np.ndarray, seed: int) -> np.ndarray:
        import umap

        return np.asarray(
            umap.UMAP(
                n_neighbors=N_NEIGHBORS,
                min_dist=MIN_DIST,
                compatibility_layout=legacy,
            ).fit_transform(x)
        )

    return fit


@beartype
def opentsne(gradient: str) -> Callable[[np.ndarray, int], np.ndarray]:
    """openTSNE on the shared schedule.

    The macOS wheel on PyPI is built without OpenMP and ignores `n_jobs`. Build
    it from source against libomp and FFTW, or it runs on one thread.
    """

    def fit(x: np.ndarray, seed: int) -> np.ndarray:
        from openTSNE import TSNE

        return np.asarray(
            TSNE(
                perplexity=PERPLEXITY,
                early_exaggeration_iter=TSNE_EARLY,
                n_iter=TSNE_TOTAL - TSNE_EARLY,
                negative_gradient_method=gradient,
                n_jobs=-1,
                random_state=seed,
            ).fit(x)
        )

    return fit


@beartype
def reference_pacmap(cls: str) -> Callable[[np.ndarray, int], np.ndarray]:
    """PaCMAP or LocalMAP from the reference package.

    Unseeded for the same reason as umap-learn: a seed costs it its threads.
    """

    def fit(x: np.ndarray, seed: int) -> np.ndarray:
        import pacmap

        return np.asarray(getattr(pacmap, cls)().fit_transform(x))

    return fit


UMAP_PARAMS: dict[str, int | float] = {
    "n_neighbors": N_NEIGHBORS,
    "min_dist": MIN_DIST,
}

METHODS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "PCA": pca,
    "umap-learn": umap_learn(legacy=True),
    "umap-learn v06": umap_learn(legacy=False),
    "openTSNE FFT": opentsne("fft"),
    "openTSNE BH": opentsne("bh"),
    "pacmap PaCMAP": reference_pacmap("PaCMAP"),
    "pacmap LocalMAP": reference_pacmap("LocalMAP"),
    "UMAP": ours("UMAP", **UMAP_PARAMS),
    "UMAP v06": ours("UMAP", optimiser="adam_v06", init="recursive", **UMAP_PARAMS),
    "anchor UMAP": ours("AnchorUMAP", **UMAP_PARAMS),
    "t-SNE": ours_tsne("TSNE", "fft_spline"),
    "t-SNE BH": ours_tsne("TSNE", "barnes_hut"),
    "DREAMS": ours_tsne("DREAMS", "fft_spline"),
    "anchor t-SNE": ours_tsne("AnchorTSNE", "fft_spline"),
    "PaCMAP": ours("PaCMAP"),
    "LocalMAP": ours("LocalMAP"),
    "NCVis": ours("NCVis"),
    "UMAP GPU": ours("UMAPGpu", **UMAP_PARAMS),
    "UMAP v06 GPU": ours(
        "UMAPGpu", optimiser="adam_v06_gpu", init="recursive", **UMAP_PARAMS
    ),
    "anchor UMAP GPU": ours("AnchorUMAPGpu", **UMAP_PARAMS),
    "t-SNE GPU": ours_tsne("TSNEGpu", "fft_spline_gpu"),
    "t-SNE GPU 3k": ours_tsne("TSNEGpu", "fft_3k_gpu"),
    "DREAMS GPU": ours_tsne("DREAMSGpu", "fft_spline_gpu"),
    "DREAMS GPU 3k": ours_tsne("DREAMSGpu", "fft_3k_gpu"),
    "anchor t-SNE GPU": ours_tsne("AnchorTSNEGpu", "fft_spline_gpu"),
}

###########
# Metrics #
###########


@beartype
def local_scores(
    x: np.ndarray, embeddings: list[np.ndarray], k: int
) -> list[dict[str, float]]:
    """Local scores per embedding, over fixed anchors.

    - `knn_preservation`: share of the `k` true neighbours kept.
    - `trustworthiness`: penalises map neighbours by their true rank beyond `k`.
    - `distance_ratio`: mean input distance to the `k` map neighbours over that
      to the `k` true ones, so 1 is perfect. `distance_ratio_random` is the same
      for random neighbours, which in high dimensions is not far above 1.

    Neighbours and ranks are exact over all points, only the average is taken
    over the anchors. One pass over the input distances serves all embeddings.
    """
    n = len(x)
    anchors = np.random.default_rng(0).permutation(n)[:N_ANCHORS]
    # The anchor itself comes back too, not always first: ties and duplicates.
    near = []
    for emb in embeddings:
        found = KDTree(emb).query(emb[anchors], k=k + 1, workers=-1)[1]
        is_self = found == anchors[:, None]
        is_self[~is_self.any(axis=1), -1] = True
        near.append(found[~is_self].reshape(-1, k))
    # Scored like one more embedding. The offset keeps the anchor itself out.
    offsets = np.random.default_rng(1).integers(1, n, size=(len(anchors), k))
    near.append((anchors[:, None] + offsets) % n)

    def score_chunk(start: int) -> np.ndarray:
        """Per embedding: kept neighbours, rank excess, summed distance ratios."""
        stop = min(start + CHUNK, len(anchors))
        d = cdist(x[anchors[start:stop]], x, "sqeuclidean")
        d[np.arange(stop - start), anchors[start:stop]] = np.inf
        near_x = np.argpartition(d, k, axis=1)[:, :k]
        d_near = [np.take_along_axis(d, e[start:stop], axis=1) for e in near]
        d.sort(axis=1)
        true_mean = np.sqrt(d[:, :k]).mean(axis=1)
        out = np.zeros((len(near), 3))
        for i, e in enumerate(near):
            out[i, 0] = (e[start:stop, :, None] == near_x[:, None, :]).sum()
            for row, values in zip(d, d_near[i], strict=True):
                out[i, 1] += np.maximum(np.searchsorted(row, values) + 1 - k, 0).sum()
            out[i, 2] = (np.sqrt(d_near[i]).mean(axis=1) / true_mean).sum()
        return out

    with ThreadPoolExecutor() as pool:
        total = sum(pool.map(score_chunk, range(0, len(anchors), CHUNK)))
    m = len(anchors)
    total = np.asarray(total)
    return [
        {
            "knn_preservation": float(kept / (m * k)),
            "trustworthiness": float(1 - 2 * excess / (m * k * (2 * n - 3 * k - 1))),
            "distance_ratio": float(ratio / m),
            "distance_ratio_random": float(total[-1, 2] / m),
        }
        for kept, excess, ratio in total[:-1]
    ]


@beartype
def pair_distances(x: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean distances between `x[i]` and `x[j]`, in chunks."""
    step = 50_000
    return np.concatenate(
        [
            np.linalg.norm(x[i[s : s + step]] - x[j[s : s + step]], axis=1)
            for s in range(0, len(i), step)
        ]
    )


@beartype
def distance_spearman(x: np.ndarray, emb: np.ndarray) -> float:
    """Spearman correlation of random pair distances, input against embedding."""
    rng = np.random.default_rng(0)
    i = rng.integers(len(x), size=N_PAIRS)
    j = (i + rng.integers(1, len(x), size=N_PAIRS)) % len(x)
    return float(
        spearmanr(pair_distances(x, i, j), pair_distances(emb, i, j)).statistic
    )


@beartype
def centroid_triplets(
    x: np.ndarray, emb: np.ndarray, labels: np.ndarray
) -> float | None:
    """Share of class centroid triplets whose distance order survives."""
    if len(labels) == 0:
        return None
    ids = np.unique(labels)
    d_x, d_e = (
        cdist(c, c)
        for c in (
            np.stack([a[labels == g].mean(axis=0) for g in ids]) for a in (x, emb)
        )
    )
    a, b, c = np.meshgrid(ids, ids, ids, indexing="ij")
    keep = (b < c) & (a != b) & (a != c)
    a, b, c = a[keep], b[keep], c[keep]
    return float(((d_x[a, b] < d_x[a, c]) == (d_e[a, b] < d_e[a, c])).mean())


##########
# Worker #
##########


@beartype
def peak_memory_mb() -> float:
    """Peak resident set of this process in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, KB on Linux.
    return peak / (1e6 if platform.system() == "Darwin" else 1e3)


@click.command()
@click.argument("data", type=click.Path(path_type=Path))
@click.argument("method")
@click.argument("seed", type=int)
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--cold", is_flag=True)
@beartype
def worker(data: Path, method: str, seed: int, out: Path, *, cold: bool) -> None:
    """Time one method on one dataset. Called by `run`, not by hand.

    `cold` skips the warm-up, so the time covers importing the library and
    whatever it compiles on first use. The embedding is not stored.
    """
    with np.load(data) as f:
        x = f["x"]
    fit = METHODS[method]
    if not cold:
        fit(x[:WARMUP_ROWS].copy(), seed)
    baseline = peak_memory_mb()
    start, cpu = time.perf_counter(), time.process_time()
    emb = fit(x, seed)
    seconds = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu
    if not cold:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, np.asarray(emb, dtype=np.float32))
    click.echo(
        json.dumps(
            {
                "seconds": seconds,
                "cpu_seconds": cpu_seconds,
                "peak_rss_mb": peak_memory_mb(),
                "warmup_rss_mb": baseline,
            }
        )
    )


@beartype
def peak_footprint_mb(stderr: str) -> float | None:
    """Peak memory footprint from macOS `time -l`, `None` elsewhere."""
    for line in stderr.splitlines():
        if "peak memory footprint" in line:
            return int(line.split()[0]) / 1e6
    return None


@beartype
def run_one(
    data: Path,
    method: str,
    seed: int,
    out: Path,
    threads: int,
    timeout: int,
    *,
    cold: bool,
) -> dict[str, float | str | None]:
    """Run one worker process and collect its cost, or its error."""
    command = [sys.executable, __file__, "worker", str(data), method, str(seed)]
    if platform.system() == "Darwin":
        command = ["/usr/bin/time", "-l", *command]
    env = os.environ | dict.fromkeys(THREAD_VARS, str(threads))
    try:
        done = subprocess.run(
            [*command, str(out), *(["--cold"] if cold else [])],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout} s"}
    if done.returncode != 0:
        lines = [s for s in done.stderr.splitlines() if "Error" in s or "panick" in s]
        return {"error": (lines or ["worker failed"])[-1].strip()[:300]}
    cost = json.loads(done.stdout.strip().splitlines()[-1])
    return cost | {"peak_footprint_mb": peak_footprint_mb(done.stderr), "error": None}


###########
# Results #
###########

KEY: pl.Schema = pl.Schema(
    {
        "dataset": pl.String,
        "size": pl.Int64,
        "method": pl.String,
        "seed": pl.Int64,
    }
)
RUN_SCHEMA: pl.Schema = pl.Schema(
    {
        **KEY,
        "dim": pl.Int64,
        "seconds": pl.Float64,
        "cpu_seconds": pl.Float64,
        "peak_rss_mb": pl.Float64,
        "warmup_rss_mb": pl.Float64,
        "peak_footprint_mb": pl.Float64,
        "threads": pl.Int64,
        "versions": pl.String,
        "error": pl.String,
    }
)
SCORE_SCHEMA: pl.Schema = pl.Schema(
    {
        **KEY,
        "knn_preservation": pl.Float64,
        "trustworthiness": pl.Float64,
        "distance_ratio": pl.Float64,
        "distance_ratio_random": pl.Float64,
        "distance_spearman": pl.Float64,
        "centroid_triplets": pl.Float64,
    }
)


# `dict`, not `pl.Schema`: beartype cannot resolve the latter's item types.
@beartype
def read(path: Path, schema: dict) -> pl.DataFrame:
    """All rows of a results file so far."""
    if not path.exists():
        return pl.DataFrame(schema=schema)
    return pl.read_csv(path, schema=schema)


@beartype
def embedding_path(name: str, size: int, method: str, seed: int) -> Path:
    """Where the embedding of one run is stored."""
    stem = f"{name}_{size}_{method}_{seed}".replace(" ", "-")
    return CACHE / "embeddings" / f"{stem}.npy"


@beartype
def versions() -> str:
    """Versions of every package measured."""
    packages = ("manifolds-rs", "umap-learn", "openTSNE", "pacmap", "scikit-learn")
    return " ".join(f"{p}={version(p)}" for p in packages)


@click.group()
def cli() -> None:
    """Benchmark manifolds-rs against the Python reference implementations."""


@cli.command()
@click.option("--dataset", "datasets", multiple=True, default=DATASETS)
@click.option("--method", "methods", multiple=True, default=tuple(METHODS))
@click.option("--size", "sizes", multiple=True, type=int, default=(10_000,))
@click.option("--seed", "seeds", multiple=True, type=int, default=(0,))
@click.option("--threads", type=int, default=os.cpu_count())
@click.option("--timeout", type=int, default=3600, help="Seconds per run.")
@click.option("--cold", is_flag=True, help="Time a fresh session, without warm-up.")
@beartype
def run(
    datasets: tuple[str, ...],
    methods: tuple[str, ...],
    sizes: tuple[int, ...],
    seeds: tuple[int, ...],
    threads: int,
    timeout: int,
    cold: bool,
) -> None:
    """Run every combination that has no successful row yet."""
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise click.BadParameter(f"Unknown methods: {', '.join(sorted(unknown))}")
    path = COLD if cold else RUNS
    results = read(path, RUN_SCHEMA)
    done = set(results.filter(pl.col("error").is_null()).select(list(KEY)).iter_rows())
    for name in datasets:
        for size in sizes:
            data = prepare(name, size)
            if data is None:
                click.echo(f"{name}: fewer than {size} points, skipped")
                continue
            with np.load(data) as f:
                dim = f["x"].shape[1]
            for seed in seeds:
                for method in methods:
                    if (name, size, method, seed) in done:
                        continue
                    out = embedding_path(name, size, method, seed)
                    row = {
                        "dataset": name,
                        "size": size,
                        "method": method,
                        "seed": seed,
                        "dim": dim,
                        "threads": threads,
                        "versions": versions(),
                    } | run_one(data, method, seed, out, threads, timeout, cold=cold)
                    new = pl.DataFrame([row], schema=RUN_SCHEMA)
                    results = pl.concat([results, new])
                    results.write_csv(path)
                    click.echo(
                        f"{name} {size} {method} seed {seed}: "
                        f"{row['error'] or format(row['seconds'], '.2f') + ' s'}"
                    )


@cli.command()
@beartype
def score() -> None:
    """Score every stored embedding that has no scores yet."""
    results = read(SCORES, SCORE_SCHEMA)
    todo = (
        read(RUNS, RUN_SCHEMA)
        .filter(pl.col("error").is_null())
        .select(list(KEY))
        .join(results, on=list(KEY), how="anti")
    )
    for (name, size), rows in todo.group_by("dataset", "size", maintain_order=True):
        with np.load(CACHE / "data" / f"{name}_{size}.npz") as f:
            x, labels = f["x"], f["labels"]
        keys = rows.to_dicts()
        embeddings = [
            np.load(embedding_path(q["dataset"], q["size"], q["method"], q["seed"]))
            for q in keys
        ]
        new = [
            key
            | local
            | {
                "distance_spearman": distance_spearman(x, emb),
                "centroid_triplets": centroid_triplets(x, emb, labels),
            }
            for key, local, emb in zip(
                keys, local_scores(x, embeddings, K_LOCAL), embeddings, strict=True
            )
        ]
        results = pl.concat([results, pl.DataFrame(new, schema=SCORE_SCHEMA)])
        results.write_csv(SCORES)
        click.echo(f"{name} {size}: scored {len(new)}")


cli.add_command(worker)

if __name__ == "__main__":
    cli()
