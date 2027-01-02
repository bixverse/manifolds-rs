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
import math

import matplotlib.pyplot as plt
import polars as pl
from great_tables import GT, loc, style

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


def table(df: pl.DataFrame, name: str, *, grouped: bool = True) -> GT:
    """A table that takes its colours from the page, ours in bold if grouped."""
    gt = GT(
        df,
        id=name,
        rowname_col="Version" if grouped else "Method",
        groupname_col="Method" if grouped else None,
    )
    if grouped:
        ours = pl.col("Version").str.starts_with("manifolds-rs")
        gt = gt.tab_style(
            style.text(weight="bold"), [loc.stub(ours), loc.body(rows=ours)]
        )
    return (
        gt.sub_missing(missing_text="")
        .tab_options(
            row_group_as_column=grouped,
            table_background_color="transparent",
            table_font_names="inherit",
            table_font_size="13px",
            data_row_padding="4px",
        )
        .opt_css(
            f"#{name} table, #{name} table * {{ color: inherit !important; "
            "border-color: rgba(128, 128, 128, 0.35) !important; "
            "white-space: nowrap; } "
            f"#{name} .gt_col_heading {{ white-space: normal !important; }}"
        )
    )


def shade(gt: GT, df: pl.DataFrame, columns: list[str]) -> GT:
    """Shade speed-ups in blue, on a log scale that is full at 40x."""
    for column in columns:
        for row, ratio in enumerate(df[column]):
            if ratio is not None and ratio > 1:
                alpha = 0.45 * min(math.log(ratio) / math.log(40), 1)
                fill = style.fill(f"rgba(37, 125, 224, {alpha:.2f})")
                gt = gt.tab_style(fill, loc.body(column, [row]))
    return gt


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
    return hit["seconds"].item() if hit.height else None


fresh_sessions = pl.DataFrame(
    [
        {"Method": family, "Version": label}
        | {f"{n // 1000}k": fresh(n, method) for n in SIZES}
        for family, methods in FAMILIES.items()
        for method, label in zip(methods, STYLES, strict=True)
        if method is not None and not label.endswith("GPU")
    ]
)
(
    table(fresh_sessions, "fresh-sessions")
    .tab_spanner("Seconds, by number of cells", ["10k", "50k", "100k", "500k"])
    .fmt_number(["10k", "50k", "100k", "500k"], decimals=1)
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
                "Seconds": seconds,
                "Speed-up": None if method == methods[0] else base / seconds,
                "CPU seconds": value("mouse", 500_000, method, "cpu_seconds"),
                "Memory (GB)": value("mouse", 500_000, method, "memory_gb"),
            }
        )
resources = pl.DataFrame(rows)
(
    shade(table(resources, "resources"), resources, ["Speed-up"])
    .fmt_number(["Seconds", "Memory (GB)"], decimals=1)
    .fmt_number("Speed-up", decimals=1, pattern="{x}x")
    .fmt_number("CPU seconds", decimals=0)
)

# %% [markdown]
# The speed isn't only threading. We burn fewer CPU seconds than the reference in
# every pair.
#
# Memory is a mixed bag. `UMAP` needs a good deal less than umap-learn. `PaCMAP`
# and `LocalMAP` need about a quarter more than pacmap, and the GPU versions need
# more than the CPU ones, `TSNEGpu` most of all. Short on memory? Stay on the CPU.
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
            assert theirs is not None and mine is not None
            row[title] = theirs / mine if speed_up else mine / theirs
        rows.append(row)
    return pl.DataFrame(rows)


speed_ups = against_reference("seconds", speed_up=True)
shade(table(speed_ups, "speed-ups", grouped=False), speed_ups, list(OTHERS)).fmt_number(
    list(OTHERS), decimals=1, pattern="{x}x"
)

# %%
table(
    against_reference("memory_gb", speed_up=False), "memory", grouped=False
).fmt_number(list(OTHERS), decimals=2, pattern="{x}x")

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
#
# Up is better in both panels. On the left so is right, on the right so is left.
# A line joins the versions of one method. Neighbours kept and seconds are on log
# axes.

# %%
# Reference, ours on the CPU, ours on the GPU, then the label offsets in points: on
# the left from our CPU version, on the right from the fastest version.
QUALITY = {
    "UMAP": ("umap-learn", "UMAP", "UMAP GPU", (0, -17), (-8, -9)),
    "UMAP, 0.6 Adam": ("umap-learn v06", "UMAP v06", "UMAP v06 GPU", (0, -25), (-8, 0)),
    "Anchor UMAP": (None, "anchor UMAP", "anchor UMAP GPU", (0, 10), (-8, -4)),
    "t-SNE, FFT": ("openTSNE FFT", "t-SNE", "t-SNE GPU", (0, -17), (-8, 0)),
    "Anchor t-SNE": (None, "anchor t-SNE", "anchor t-SNE GPU", (0, 10), (-8, -6)),
    "DREAMS": (None, "DREAMS", "DREAMS GPU", (0, 10), (-8, -3)),
    "PaCMAP": ("pacmap PaCMAP", "PaCMAP", None, (0, -17), (-8, -3)),
    "LocalMAP": ("pacmap LocalMAP", "LocalMAP", None, (0, 10), (-8, 3)),
    "NCVis": (None, "NCVis", None, (0, 10), (-8, -3)),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
for ax, column, panel in zip(
    axes, ("distance_spearman", "seconds"), (3, 4), strict=True
):
    for family, spec in QUALITY.items():
        points = [
            (
                value("mouse", 500_000, method, column),
                value("mouse", 500_000, method, "knn_preservation"),
                look,
            )
            for method, look in zip(spec[:3], STYLES.values(), strict=True)
            if method is not None
        ]
        ax.plot([x for x, _, _ in points], [y for _, y, _ in points], color="#b8b8b8")
        for x, y, (colour, marker) in points:
            ax.scatter(x, y, s=62, color=colour, marker=marker, ec="white", zorder=3)
        on_left = column == "distance_spearman"
        own = value("mouse", 500_000, spec[1], column)
        ax.annotate(
            family,
            next(p[:2] for p in points if p[0] == own) if on_left else min(points)[:2],
            xytext=spec[panel],
            textcoords="offset points",
            ha="center" if on_left else "right",
            color="#444444",
            fontsize=9,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.026, 0.19)
    ax.set_yticks([0.03, 0.05, 0.1, 0.15], ["0.03", "0.05", "0.10", "0.15"])
    ax.minorticks_off()
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set(xlabel="Global", ylabel="Neighbours kept", xlim=(0.48, 0.9))
axes[0].set_title("Local against global structure", loc="left", fontsize=11)
axes[1].set(xlabel="Seconds", xscale="log", xlim=(1, 300))
axes[1].set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
axes[1].set_title("Local structure against run time", loc="left", fontsize=11)
axes[1].minorticks_off()
handles = [
    plt.Line2D([], [], color=c, marker=m, lw=0, ms=7, label=label)
    for label, (c, m) in STYLES.items()
]
fig.legend(handles=handles, loc="upper center", ncols=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.94))

# %% [markdown]
# The same numbers, with the distance score:

# %%
quality = pl.DataFrame(
    [
        {
            "Method": family,
            "Version": label,
            "Seconds": value("mouse", 500_000, method, "seconds"),
            "Neighbours kept": value("mouse", 500_000, method, "knn_preservation"),
            "Distance score": value("mouse", 500_000, method, "distance_score"),
            "Global": value("mouse", 500_000, method, "distance_spearman"),
        }
        for family, spec in QUALITY.items()
        for method, label in zip(spec[:3], STYLES, strict=True)
        if method is not None
    ]
)
(
    table(quality, "quality")
    .fmt_number("Seconds", decimals=1)
    .fmt_number(["Neighbours kept", "Distance score", "Global"], decimals=3)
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
# - Three seeds, we report the median. The fresh sessions at 500k are one run.
#   umap-learn and pacmap ran unseeded, a seed would force them onto one thread.
# - 15 neighbours and `min_dist=0.1` for the UMAPs; perplexity 30 and 750
#   iterations for the t-SNEs, 250 of them early exaggeration. Everything else is
#   each library's default, the neighbour search included.
# - manifolds-rs 0.11.0 shortly before its release, umap-learn 0.6.0, openTSNE
#   1.0.4 and pacmap 0.9.1. `UMAP` and `UMAPGpu` with the default optimisers were
#   rerun with 0.11.1, which changes their results. The openTSNE wheel for macOS
#   comes without OpenMP and runs on one thread, so we built it from source with
#   OpenMP and FFTW. With the plain `pip install` on a Mac it's slower.
# - The scores are averages over 10,000 points, compared with the whole data set.
#
# The code and the raw numbers, trustworthiness and centroid triplets included,
# are in [`python/benchmarks`](https://github.com/bixverse/manifolds-rs/tree/main/python/benchmarks).
#
# ## Quality on the other data sets
#
# For reference, the same three scores on the other data sets. CPU versions only,
# the GPU ones score about the same. Higher is better, but don't compare across
# columns: the scores depend on the data and the number of points.
#
# **Neighbours kept**


# %%
def quality_elsewhere(column: str, name: str) -> GT:
    """One score on the other data sets, per method, for the CPU versions."""
    df = pl.DataFrame(
        [
            {"Method": family, "Version": label}
            | {title: value(*data, method, column) for title, data in OTHERS.items()}
            for family, spec in QUALITY.items()
            for method, label in zip(spec[:2], list(STYLES)[:2], strict=True)
            if method is not None
        ]
    )
    return table(df, name).fmt_number(list(OTHERS), decimals=3)


quality_elsewhere("knn_preservation", "others-neighbours")

# %% [markdown]
# **Distance score**

# %%
quality_elsewhere("distance_score", "others-distance")

# %% [markdown]
# **Global**

# %%
quality_elsewhere("distance_spearman", "others-global")

# %% [markdown]
# Much the same picture. The default `UMAP` keeps slightly fewer neighbours than
# umap-learn on every set, with the 0.6 Adam it keeps more on all but DBpedia. The anchor
# versions beat the plain ones on global everywhere. What doesn't carry over is
# t-SNE coming last on global: on the MNISTs and DBpedia it's ahead of UMAP.
