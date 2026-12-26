# %% [markdown]
# # Speed and memory against the Python references
#
# How long does it take, and how much memory does it need? We ran manifolds-rs
# against [umap-learn](https://github.com/lmcinnes/umap),
# [openTSNE](https://github.com/pavlin-policar/openTSNE) and
# [pacmap](https://github.com/YingfanWang/PaCMAP), the packages you'd
# otherwise reach for, from 10k to 500k points. At the end we check that the
# speed isn't paid for with worse embeddings.
#
# The numbers below come from a stored run on one machine: an M1 Max with 10
# cores and 64 GB. Expect different ratios on yours.

# %%
import matplotlib.pyplot as plt
import polars as pl

pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_hide_column_data_types(True)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_fmt_str_lengths(60)

KEYS = ["dataset", "size", "method", "seed"]

# Median of three seeds.
results = (
    pl.read_csv("../../benchmarks/runs.csv")
    .join(pl.read_csv("../../benchmarks/scores.csv"), on=KEYS)
    .with_columns(
        memory_gb=pl.col("peak_footprint_mb") / 1000,
        distance_score=(pl.col("distance_ratio_random") - pl.col("distance_ratio"))
        / (pl.col("distance_ratio_random") - 1),
    )
    .group_by("dataset", "size", "method", maintain_order=True)
    .agg(pl.exclude("seed", "versions", "error").median())
)

# Our method, the reference it is compared with, and the GPU version.
FAMILIES = {
    "UMAP": ("umap-learn", "UMAP", "UMAP GPU"),
    "UMAP, 0.6 Adam": ("umap-learn v06", "UMAP v06", "UMAP v06 GPU"),
    "t-SNE, FFT": ("openTSNE FFT", "t-SNE", "t-SNE GPU"),
    "t-SNE, Barnes-Hut": ("openTSNE BH", "t-SNE BH", None),
    "PaCMAP": ("pacmap PaCMAP", "PaCMAP", None),
    "LocalMAP": ("pacmap LocalMAP", "LocalMAP", None),
}

STYLES = {
    "reference": ("#f47230", "s"),
    "manifolds-rs, CPU": ("#257de0", "o"),
    "manifolds-rs, GPU": ("#00b894", "D"),
}


def value(dataset: str, size: int, method: str, column: str) -> float | None:
    """One median out of `results`, `None` where the method did not run."""
    hit = results.filter(
        pl.col("dataset") == dataset,
        pl.col("size") == size,
        pl.col("method") == method,
    )
    return hit[column].item() if hit.height else None


# %% [markdown]
# ## Run time
#
# The mouse brain cells of the 10x 1.3M data set, 50 principal components,
# subsampled to four sizes. Every time is the full `fit_transform`, neighbour
# search included. Both axes are logarithmic.
#
# We show the GPU at 500k only, which is the kind of size it's for. Below that
# the CPU is quick enough that you won't care, and on the wide data sets further
# down (70k to 100k points) `UMAPGpu` was slower than `UMAP`.

# %%
SIZES = [10_000, 50_000, 100_000, 500_000]

fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
for ax, (family, methods) in zip(axes.flat, FAMILIES.items(), strict=True):
    for method, (label, (colour, marker)) in zip(methods, STYLES.items(), strict=True):
        if method is None:
            continue
        sizes = SIZES[-1:] if label.endswith("GPU") else SIZES
        points = [(n, value("mouse", n, method, "seconds")) for n in sizes]
        points = [(n, s) for n, s in points if s is not None]
        if not points:
            continue
        ax.plot(*zip(*points, strict=True), color=colour, marker=marker, lw=2, ms=7)
        n, s = points[-1]
        below = label.endswith("GPU")
        ax.annotate(
            f"{s:.0f} s" if s >= 10 else f"{s:.1f} s",
            (n, s),
            xytext=(0, -9 if below else 8),
            textcoords="offset points",
            ha="center",
            va="top" if below else "bottom",
            color="#444444",
            fontsize=9,
        )
    ax.set(xscale="log", yscale="log", ylim=(0.1, 500), xlim=(7_000, 900_000))
    ax.set_title(family, loc="left", fontsize=11)
    ax.set_xticks(SIZES, ["10k", "50k", "100k", "500k"])
    ax.minorticks_off()
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[:, 0]:
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_ylabel("Seconds")
for ax in axes[1]:
    ax.set_xlabel("Cells")
handles = [
    plt.Line2D([], [], color=c, marker=m, lw=2, ms=7, label=label)
    for label, (c, m) in STYLES.items()
]
fig.legend(handles=handles, loc="upper center", ncols=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))

# %% [markdown]
# umap-learn 0.6 ships two pipelines. A plain `umap.UMAP()` still runs the old
# one, spectral start plus SGD. The new one, recursive start plus Adam, is far
# quicker and the harder one to beat, so it gets its own panel against our
# `optimiser="adam_v06"`. Barnes-Hut t-SNE stops at 100k, FFT is what you want
# above that.
#
# ## In a fresh session
#
# The times above are for a second call. Everything had a warm-up on 5,000 cells
# first, which flatters whatever compiles on first use. umap-learn and pacmap do,
# through numba, and you pay for it in every new Python process. So here is the
# other number: import plus the first `fit_transform` in a new process, in seconds.

# %%
cold = (
    pl.read_csv("../../benchmarks/cold.csv")
    .group_by("size", "method")
    .agg(pl.col("seconds").median())
)


def fresh(size: int, method: str) -> float | None:
    """Median seconds of a fresh session, `None` where it did not run."""
    hit = cold.filter(pl.col("size") == size, pl.col("method") == method)
    return round(hit["seconds"].item(), 1) if hit.height else None


pl.DataFrame(
    [
        {"Method": family, "Version": label}
        | {f"{n // 1000}k": fresh(n, method) for n in SIZES}
        for family, methods in FAMILIES.items()
        for method, label in zip(methods, STYLES, strict=True)
        if method is not None and not label.endswith("GPU")
    ]
)

# %% [markdown]
# umap-learn loses about 15 seconds before it gets going, whatever the size. At
# 10k cells that's most of the wait. pacmap barely notices, and there is nothing
# to compile on our side. For repeated calls in one session, look at the
# chart. For a script you run once, look at this table.
#
# numba keeps part of what it compiles on disk, and that cache was already filled.
# With an empty one, as after an install, umap-learn took 36 seconds for the 10k
# cells.
#
# ## Resources at 500k cells
#
# Seconds alone don't tell you whether a method does less work or keeps more
# cores busy. CPU seconds do: they add up the time over all cores. Work done on
# the GPU isn't in there. Memory is the peak footprint of the whole process,
# Python and the data included, and it does count the GPU buffers.

# %%
rows = []
for family, methods in FAMILIES.items():
    base = value("mouse", 500_000, methods[0], "seconds")
    for method, label in zip(methods, STYLES, strict=True):
        if method is None:
            continue
        seconds = value("mouse", 500_000, method, "seconds")
        if base is None or seconds is None:
            continue
        rows.append(
            {
                "Method": family,
                "Version": label,
                "Seconds": round(seconds, 1),
                "Speed-up": f"{base / seconds:.1f}x",
                "CPU seconds": round(value("mouse", 500_000, method, "cpu_seconds")),
                "Memory (GB)": round(value("mouse", 500_000, method, "memory_gb"), 1),
            }
        )
pl.DataFrame(rows)

# %% [markdown]
# The speed isn't only threading. We burn fewer CPU seconds than the reference in
# every pair.
#
# Memory is a mixed bag. `UMAP` needs a good deal less than umap-learn. `PaCMAP`
# and `LocalMAP` need about a quarter more than pacmap, and the GPU versions need more than the
# CPU ones, `TSNEGpu` most of all. Short on memory? Stay on the CPU.
#
# ## Other data sets
#
# The speed-up over the reference on the CPU, then our peak memory as a fraction
# of the reference's. Mammoth is a 3-D point cloud, the two MNISTs have 784
# pixels and DBpedia is 512-dimensional text embeddings.

# %%
OTHERS = {
    "Mammoth 10k": ("mammoth", 10_000),
    "MNIST 70k": ("mnist", 70_000),
    "Fashion-MNIST 70k": ("fashion_mnist", 70_000),
    "Mouse brain 100k": ("mouse", 100_000),
    "DBpedia 100k": ("dbpedia", 100_000),
}


def against_reference(column: str, *, speed_up: bool) -> pl.DataFrame:
    """Ratio of our CPU version to the reference, per method and data set."""
    rows = []
    for family, (reference, own, _) in FAMILIES.items():
        row = {"Method": family}
        for title, (dataset, size) in OTHERS.items():
            theirs = value(dataset, size, reference, column)
            mine = value(dataset, size, own, column)
            ratio = theirs / mine if speed_up else mine / theirs
            row[title] = f"{ratio:.1f}x" if speed_up else f"{ratio:.2f}x"
        rows.append(row)
    return pl.DataFrame(rows)


against_reference("seconds", speed_up=True)

# %%
against_reference("memory_gb", speed_up=False)

# %% [markdown]
# ## Are the embeddings any good?
#
# Fast and wrong is easy. So here are three scores on the 500k cells, higher is
# better for all of them:
#
# - **Neighbours kept**: the share of the 15 true nearest neighbours that are
#   still among the 15 nearest on the map. Strict, and it drops with the number
#   of points for every method.
# - **Distance score**: how close the 15 map neighbours are in the original data,
#   `1` being as close as the true ones and `0` no closer than random cells. This
#   one forgives picking the 20th neighbour over the 15th.
# - **Global**: the Spearman correlation of a million pairwise distances before
#   and after.

# %%
QUALITY = {
    "umap-learn": "umap-learn",
    "UMAP": "UMAP",
    "UMAP GPU": "UMAPGpu",
    "umap-learn v06": "umap-learn, 0.6 Adam",
    "UMAP v06": "UMAP, 0.6 Adam",
    "UMAP v06 GPU": "UMAPGpu, 0.6 Adam",
    "anchor UMAP": "AnchorUMAP",
    "anchor UMAP GPU": "AnchorUMAPGpu",
    "openTSNE FFT": "openTSNE, FFT",
    "t-SNE": "TSNE, FFT",
    "t-SNE GPU": "TSNEGpu",
    "DREAMS": "DREAMS",
    "DREAMS GPU": "DREAMSGpu",
    "anchor t-SNE": "AnchorTSNE",
    "anchor t-SNE GPU": "AnchorTSNEGpu",
    "pacmap PaCMAP": "pacmap, PaCMAP",
    "PaCMAP": "PaCMAP",
    "pacmap LocalMAP": "pacmap, LocalMAP",
    "LocalMAP": "LocalMAP",
    "NCVis": "NCVis",
}

pl.DataFrame(
    [
        {
            "Method": title,
            "Seconds": round(value("mouse", 500_000, m, "seconds"), 1),
            "Neighbours kept": round(value("mouse", 500_000, m, "knn_preservation"), 3),
            "Distance score": round(value("mouse", 500_000, m, "distance_score"), 3),
            "Global": round(value("mouse", 500_000, m, "distance_spearman"), 3),
        }
        for m, title in QUALITY.items()
    ]
)

# %% [markdown]
# Each method lands close to its reference. The default `UMAP` and `TSNE` give up
# a little local structure. With the 0.6 Adam, `UMAP` is level
# with umap-learn here.
#
# The differences between methods are much bigger than those between
# implementations. t-SNE wins on local structure and is the worst on global. The
# anchor versions repair most of that: `AnchorUMAP` has the best global score of
# the lot and adds a few seconds. `AnchorTSNEGpu` moves around more between seeds
# than the CPU version at this size, so check a second seed.
#
# ## How it was run
#
# - Every run gets its own process, one at a time on an idle machine. An untimed
#   run on 5,000 rows goes first, except for the fresh sessions.
# - Three seeds, we report the median. The fresh sessions at 500k are one run. umap-learn and pacmap ran unseeded, a seed
#   would force them onto one thread.
# - 15 neighbours and `min_dist=0.1` for the UMAPs; perplexity 30 and 750
#   iterations for the t-SNEs, 250 of them early exaggeration. Everything else is
#   each library's default, the neighbour search included.
# - manifolds-rs 0.11.0 shortly before its release, umap-learn 0.6.0, openTSNE 1.0.4 and pacmap 0.9.1. The openTSNE wheel for
#   macOS comes without OpenMP and runs on one thread, so we built it from source
#   with OpenMP and FFTW. With the plain `pip install` on a Mac it's slower.
# - The scores are averages over 10,000 cells, compared with all 500,000.
#
# The code and the raw numbers, trustworthiness and centroid triplets included,
# are in [`python/benchmarks`](https://github.com/bixverse/manifolds-rs/tree/main/python/benchmarks).
