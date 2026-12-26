"""The escape-hatch parameter groups, and the allowlists for every string knob.

Each estimator takes the dozen or so parameters people actually turn as ordinary
constructor arguments. The rest, and there are a lot of them, live in the frozen
dataclasses here: pass one to the matching ``*_params`` argument and it overrides
the crate's defaults field by field.

**Every parameter has exactly one home.** A field that is a constructor argument
on the estimator is deliberately absent from the group, so there is never a
question of which of the two wins. That is why `NeighbourParams` has no
``dist_metric`` (it is `metric` on the estimator) and `UmapOptim` has no
``n_epochs``, ``lr`` or ``min_dist``.

A field left at ``None`` is not sent at all, and the Rust default applies. This
is the only reason ``None`` appears as a default here: it means "the crate
decides", not "off".
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from beartype import beartype

from . import _manifolds
from ._validate import check_choice

###########
# Globals #
###########

#: Whether the MLX names below are accepted: the extension was built with the
#: `mlx` feature and the core found mlx-c. Fixed at build time.
_MLX = _manifolds.mlx_available()

#: Whether ``"rinnd"`` is accepted: the extension was built with the `rinnd`
#: feature (on by default). Fixed at build time.
_RINND = _manifolds.rinnd_available()

#: The MLX neighbour backends, accepted by both the CPU and GPU estimators.
_MLX_ANN: frozenset[str] = frozenset(
    {"exhaustive_mlx", "ivf_mlx", "nndescent_mlx", "pipnn_mlx"}
)

#: CPU neighbour backends, from `parse_ann_search`. The `*_mlx` ones run on the
#: Apple GPU through MLX and only exist in an `mlx` build. ``"rinnd"`` is added
#: by the bindings, not the core, and only exists in a `rinnd` build.
ANN_CPU: frozenset[str] = (
    frozenset(
        {
            "exhaustive",
            "kmknn",
            "balltree",
            "annoy",
            "hnsw",
            "ivf",
            "nndescent",
            "pipnn",
        }
    )
    | (_MLX_ANN if _MLX else frozenset())
    | (frozenset({"rinnd"}) if _RINND else frozenset())
)

#: GPU neighbour backends, from `parse_ann_search_gpu`. The unsuffixed aliases
#: are accepted by the core, so they are accepted here.
ANN_GPU: frozenset[str] = frozenset(
    {
        "exhaustive_gpu",
        "ivf_gpu",
        "nndescent_gpu",
        "pipnn_gpu",
        "exhaustive",
        "ivf",
        "nndescent",
        "pipnn",
    }
) | (_MLX_ANN if _MLX else frozenset())

#: Distance metrics, from `ann_search_rs::utils::dist::parse_ann_dist`. Note
#: ``"euclidean"`` and ``"l2"`` are the same metric, as are ``"manhattan"`` and
#: ``"l1"``. Distances reaching a caller are true distances in every case.
METRICS: frozenset[str] = frozenset({"euclidean", "l2", "cosine", "manhattan", "l1"})

#: As `METRICS`, for PHATE: the potential distances have no Manhattan path.
PHATE_METRICS: frozenset[str] = METRICS - {"manhattan", "l1"}

#: As `METRICS`, for the GPU estimators: the device kNN builders reject
#: Manhattan.
GPU_METRICS: frozenset[str] = METRICS - {"manhattan", "l1"}

#: k-means algorithms, from `parse_k_means`: the IVF and KmKNN centroids and the
#: spectral landmark selection of PHATE and diffusion maps.
K_MEANS: frozenset[str] = frozenset({"emeans", "e-means", "lloyd"})

#: Embedding initialisations, from `parse_initialisation`.
INITS: frozenset[str] = frozenset({"spectral", "pca", "random"})

#: As `INITS`, for UMAP and densMAP: ``"recursive"`` is the umap-learn 0.6
#: label propagation initialisation and needs the UMAP graph.
UMAP_INITS: frozenset[str] = INITS | {"recursive"}

#: NCVis initialisations: PCA, a standard normal draw or the original NCVis
#: start (uniform noise smoothed over the kNN graph), all scaled so the first
#: axis has the requested standard deviation.
NCVIS_INITS: frozenset[str] = frozenset({"pca", "random", "ncvis"})

#: GPU UMAP optimisers, from `parse_umap_optimiser_gpu`. `"adam_gpu"`,
#: `"adam_v06_gpu"` and `"ibumap_gpu"` keep the update on the device; the CPU
#: names still work and run the optimisation on the CPU.
UMAP_OPTIMISERS_GPU: frozenset[str] = frozenset(
    {
        "adam",
        "sgd",
        "sgd_parallel",
        "adam_parallel",
        "adam_gpu",
        "adam_v06",
        "adam_v06_gpu",
        "ibumap",
        "ibumap_moments",
        "ibumap_gpu",
    }
) | (frozenset({"adam_mlx", "adam_v06_mlx", "ibumap_mlx"}) if _MLX else frozenset())

#: UMAP optimisers, from `parse_umap_optimiser`. The ibUMAP names are always
#: there: the wheel builds the core with `fft_tsne`.
UMAP_OPTIMISERS: frozenset[str] = frozenset(
    {
        "adam",
        "sgd",
        "sgd_parallel",
        "adam_parallel",
        "adam_v06",
        "ibumap",
        "ibumap_moments",
    }
) | (frozenset({"adam_mlx", "adam_v06_mlx", "ibumap_mlx"}) if _MLX else frozenset())

#: Optimisers without a density term: the umap-learn 0.6 Adam and ibUMAP's FFT
#: field. densMAP rejects them in the core.
NO_DENSITY_OPTIMISERS: frozenset[str] = frozenset(
    {
        "adam_v06",
        "adam_v06_gpu",
        "adam_v06_mlx",
        "ibumap",
        "ibumap_moments",
        "ibumap_gpu",
        "ibumap_mlx",
    }
)

#: Optimisers with a distance-correlation term, for anchor UMAP. The core
#: rejects the others.
ANCHOR_UMAP_OPTIMISERS: frozenset[str] = frozenset(
    {"adam_parallel", "ibumap", "ibumap_moments"}
) | (frozenset({"ibumap_mlx"}) if _MLX else frozenset())

#: As `ANCHOR_UMAP_OPTIMISERS`, plus the device-resident one. Only
#: `anchor_umap_gpu` accepts it.
ANCHOR_UMAP_OPTIMISERS_GPU: frozenset[str] = ANCHOR_UMAP_OPTIMISERS | {"ibumap_gpu"}

#: PaCMAP and LocalMAP optimisers, from `parse_pacmap_optimiser`.
PACMAP_OPTIMISERS: frozenset[str] = frozenset({"adam", "adam_parallel"})

#: MDS backends for PHATE, from `parse_mds_method`.
MDS_METHODS: frozenset[str] = frozenset({"sgd_dense", "dense", "classic"})

#: Landmark selection, from `parse_landmark_method`.
LANDMARK_METHODS: frozenset[str] = frozenset({"random", "spectral", "density"})

#: As `LANDMARK_METHODS`, for PHATE: ``"spectral_mlx"`` runs the SVD and the
#: k-means of the spectral selection on MLX. Diffusion maps have no such path.
PHATE_LANDMARK_METHODS: frozenset[str] = LANDMARK_METHODS | (
    frozenset({"spectral_mlx"}) if _MLX else frozenset()
)

#: Graph symmetrisation, from `parse_phate_symmetrisation`.
SYMMETRIES: frozenset[str] = frozenset(
    {"additive", "add", "multiplicative", "mult", "multiply", "mnn", "none"}
)

#: t-SNE repulsion approximations, from `parse_tsne_optimiser`. The MLX
#: FFT optimisers are accepted by both entry points.
TSNE_APPROX: frozenset[str] = frozenset(
    {
        "barnes_hut",
        "barnes-hut",
        "barnes hut",
        "bh",
        "bh_qd",
        "qd",
        "fft",
        "fft_3k",
        "fft_spline",
        "3-kernel",
    }
) | (frozenset({"fft_3k_mlx", "fft_spline_mlx"}) if _MLX else frozenset())

#: As `TSNE_APPROX`, for anchor t-SNE: only the FFT optimisers have the
#: distance-correlation term.
ANCHOR_TSNE_APPROX: frozenset[str] = frozenset(
    {"fft", "fft_3k", "fft_spline", "3-kernel"}
) | (frozenset({"fft_3k_mlx", "fft_spline_mlx"}) if _MLX else frozenset())

#: As `ANCHOR_TSNE_APPROX`, plus the device-resident FFT optimisers. Only
#: `anchor_tsne_gpu` accepts them.
ANCHOR_TSNE_APPROX_GPU: frozenset[str] = ANCHOR_TSNE_APPROX | {
    "fft_3k_gpu",
    "fft_spline_gpu",
}

#: As `TSNE_APPROX`, plus the device-resident FFT optimisers. Only
#: `tsne_gpu` accepts them.
TSNE_APPROX_GPU: frozenset[str] = TSNE_APPROX | {
    "fft_3k_gpu",
    "fft_spline_gpu",
}

#: ForceAtlas2 repulsion approximations, from `parse_fa2_optimiser`.
FA2_APPROX: frozenset[str] = frozenset({"barnes_hut", "barnes-hut", "barnes hut", "bh"})

#: Trajectory topologies, from `parse_topology`.
TOPOLOGIES: frozenset[str] = frozenset({"bifurcation", "linear", "combination"})


####################
# Parameter groups #
####################


@dataclass(frozen=True)
class NeighbourParams:
    """Backend-specific knobs for the CPU neighbour search.

    Only the fields belonging to the backend you chose have any effect; the rest
    are ignored by the core. `metric` is not here because it is a constructor
    argument on every estimator.

    Attributes:
        n_tree: Annoy. Trees in the forest. More means better recall and a
            slower build.
        search_budget: Annoy. Candidates inspected per query. ``None`` gives
            ``k * n_tree * 20``.
        m: HNSW. Edges per node on the upper layers, ``2 * m`` on layer 0.
        ef_construction: HNSW. Candidate list width during the build.
        ef_search: HNSW. Beam width at query time, the recall knob.
        delta: NN-Descent and rinnd. Convergence threshold, as a fraction of
            neighbours updated in an iteration.
        nnd_n_trees: NN-Descent and rinnd. Random projection trees seeding the
            graph. ``None`` gives ``5 + sqrt(n) / 20``, capped at 64, for
            ``"nndescent"`` (the umap-learn / scanpy rule) and
            ``clamp(round(2 * log10(n)), 3, 12)`` for ``"rinnd"``.
        nnd_n_clusters: NN-Descent on MLX (``"nndescent_mlx"``). Clusters the
            build is split into: a k-means partition, built one cluster at a
            time and merged. Trades speed for memory. ``None`` splits only when
            the data outgrows the device's largest buffer; ``1`` never splits.
        bt_budget: Ball tree. Fraction of the dataset to visit per query.
        n_list: IVF. Voronoi cells. ``None`` gives ``sqrt(n)``.
        n_probes: IVF. Cells visited per query. ``None`` gives ``sqrt(n_list)``.
        k_means: IVF and KmKNN, and the ``"nndescent_mlx"`` partition. k-means
            training the centroids, ``"emeans"`` or ``"lloyd"``. ``None`` gives
            e-means.
        pipnn_r: PiPNN. Maximum out-degree of the graph. ``None`` gives 32.
        pipnn_ef_search: PiPNN. Beam width of the self-query, the recall knob.
            ``None`` gives 64.
    """

    n_tree: int | None = None
    search_budget: int | None = None
    m: int | None = None
    ef_construction: int | None = None
    ef_search: int | None = None
    delta: int | float | None = None
    nnd_n_trees: int | None = None
    nnd_n_clusters: int | None = None
    bt_budget: int | float | None = None
    n_list: int | None = None
    n_probes: int | None = None
    k_means: str | None = None
    pipnn_r: int | None = None
    pipnn_ef_search: int | None = None

    @beartype
    def __post_init__(self) -> None:
        """Reject an unknown `k_means` at construction, see `check_choice`."""
        if self.k_means is not None:
            check_choice(self.k_means, K_MEANS, name="k_means")


@dataclass(frozen=True)
class NeighbourParamsGpu:
    """Backend-specific knobs for the GPU neighbour search.

    A different set from `NeighbourParams`, not a subset: the device NN-Descent
    has its own working degree and sampling knobs.

    Attributes:
        n_list: IVF-GPU. Voronoi cells. ``None`` gives ``sqrt(n)``.
        n_probes: IVF-GPU. Cells visited per query.
        k_means: IVF-GPU and the NN-Descent partition. k-means training the
            centroids, ``"emeans"`` or ``"lloyd"``. ``None`` gives e-means.
        k_build: NN-Descent-GPU. Working degree of the descent. ``None`` gives
            ``1.5 * k``.
        n_tree: NN-Descent-GPU. Trees used to seed the graph.
        delta: NN-Descent-GPU. Convergence threshold.
        rho: NN-Descent-GPU. Sampling rate per iteration.
        n_clusters: NN-Descent-GPU and MLX. Clusters the build is split into:
            a k-means partition, built one cluster at a time and merged. Trades
            speed for device memory. ``None`` splits only when the data
            outgrows the device's buffer limits; ``1`` never splits.
        pipnn_r: PiPNN. Maximum out-degree of the graph, built on the CPU.
            ``None`` gives 32.
        beam_width: PiPNN. Beam width of the device search, the recall knob.
            ``None`` picks it from ``k``.
    """

    n_list: int | None = None
    n_probes: int | None = None
    k_means: str | None = None
    k_build: int | None = None
    n_tree: int | None = None
    delta: int | float | None = None
    rho: int | float | None = None
    n_clusters: int | None = None
    pipnn_r: int | None = None
    beam_width: int | None = None

    @beartype
    def __post_init__(self) -> None:
        """Reject an unknown `k_means` at construction, see `check_choice`."""
        if self.k_means is not None:
            check_choice(self.k_means, K_MEANS, name="k_means")


@dataclass(frozen=True)
class UmapGraph:
    """Fuzzy simplicial set construction.

    Attributes:
        bandwidth: Convergence tolerance for the smooth-kNN binary search that
            finds each point's sigma.
        local_connectivity: Neighbours assumed to sit at distance zero. Raising
            it makes the local neighbourhood denser and the embedding tighter.
        mix_weight: Balance between the fuzzy union and the directed graph
            during symmetrisation. ``1.0`` is the plain union.
    """

    bandwidth: int | float | None = None
    local_connectivity: int | float | None = None
    mix_weight: int | float | None = None


@dataclass(frozen=True)
class UmapOptim:
    """UMAP optimiser knobs beyond the epochs and learning rate.

    Attributes:
        a: Repulsion curve numerator. Fitted from ``min_dist`` and ``spread``
            unless you set it, and setting one of `a` / `b` without the other
            is rarely what you want.
        b: Repulsion curve exponent. See `a`.
        gamma: Weight on the repulsive term.
        neg_sample_rate: Negative samples drawn per positive edge. The ibUMAP
            optimisers sample none and scale their dense repulsion by it.
        beta1: Adam first-moment decay. The crate uses 0.5 for UMAP rather than
            the usual 0.9. Ignored by the ``"adam_v06"`` optimisers, which keep
            umap-learn's constants, and by the ibUMAP optimisers, which
            take plain gradient steps.
        beta2: Adam second-moment decay. Ignored as `beta1`.
        eps: Adam denominator epsilon. Ignored as `beta1`.
    """

    a: int | float | None = None
    b: int | float | None = None
    gamma: int | float | None = None
    neg_sample_rate: int | None = None
    beta1: int | float | None = None
    beta2: int | float | None = None
    eps: int | float | None = None


@dataclass(frozen=True)
class TsneOptim:
    """t-SNE optimiser knobs beyond the epochs and learning rate.

    Attributes:
        early_exag_iter: Iterations of early exaggeration.
        early_exag_factor: Multiplier on the affinities during those iterations.
        late_exag_factor: Multiplier for the remaining iterations. ``None``
            disables it. Above roughly 100k points a value near 4 keeps cluster
            structure from dispersing once early exaggeration ends.
        theta: Barnes-Hut opening angle. Larger is faster and coarser; ``0``
            makes it exact and very slow.
        n_interp_points: Interpolation points per box on the FFT path. No effect
            under Barnes-Hut.
        max_depth: Tree depth cap for ``approx="qd"``. Smaller is faster and
            coarser; qdtsne recommends 7 to 10. No effect on the other
            optimisers.
    """

    early_exag_iter: int | None = None
    early_exag_factor: int | float | None = None
    late_exag_factor: int | float | None = None
    theta: int | float | None = None
    n_interp_points: int | None = None
    max_depth: int | None = None


@dataclass(frozen=True)
class PacmapOptim:
    """PaCMAP and LocalMAP optimiser knobs beyond the epochs and learning rate.

    The three phases are what PaCMAP does instead of early exaggeration: the
    mid-near weight starts high, decays across phase 1, holds low through phase 2,
    and phase 3 is near pairs and repulsion alone.

    Attributes:
        beta1: Adam first-moment decay.
        beta2: Adam second-moment decay.
        eps: Adam denominator epsilon.
        phase1_end: Last epoch of the mid-near dominant phase.
        phase2_end: Last epoch of the decay phase.
    """

    beta1: int | float | None = None
    beta2: int | float | None = None
    eps: int | float | None = None
    phase1_end: int | None = None
    phase2_end: int | None = None


@dataclass(frozen=True)
class Fa2Optim:
    """ForceAtlas2 knobs beyond the epochs, scaling ratio, gravity and LinLog.

    Defaults follow Gephi.

    Attributes:
        strong_gravity: Distance-independent gravity, scaled by the scaling
            ratio. Pulls the periphery in much harder than the linear default.
        dissuade_hubs: Divide attraction by node mass, pushing hubs to the
            periphery.
        edge_weight_influence: Exponent applied to the edge weights. ``0``
            ignores the weights.
        jitter_tolerance: Tolerated swinging. Larger is faster and less
            precise.
        theta: Barnes-Hut opening parameter on Gephi's scale. Larger is faster
            and coarser; ``0`` makes the repulsion exact and very slow.
    """

    strong_gravity: bool | None = None
    dissuade_hubs: bool | None = None
    edge_weight_influence: int | float | None = None
    jitter_tolerance: int | float | None = None
    theta: int | float | None = None


@dataclass(frozen=True)
class NcvisOptim:
    """NCVis optimiser knobs beyond the epochs, negatives and learning rate.

    Attributes:
        a: Kernel numerator of ``q(d) = 1 / (1 + a d^(2b))``. Fitted from
            ``min_dist`` and ``spread`` unless you set it. ``a = b = 1`` is the
            Cauchy kernel, which skips a ``powf`` per sample.
        b: Kernel exponent. See `a`.
        lr_q: Step size of the learned log normalisation constant.
    """

    a: int | float | None = None
    b: int | float | None = None
    lr_q: int | float | None = None


@dataclass(frozen=True)
class DensParams:
    """Density-preservation knobs beyond the weight.

    Attributes:
        frac: Fraction of the run, at the end, over which the density term is
            active. It is switched on late so the embedding has settled first.
        var_shift: Additive shift on the variance of the embedding log-radii,
            which keeps the correlation defined when the spread is tiny.
    """

    frac: int | float | None = None
    var_shift: int | float | None = None


@dataclass(frozen=True)
class LmcParams:
    """Landmark distance-correlation knobs beyond the weight.

    Attributes:
        end: Fraction of the run after which the term is off. ``None`` gives
            ``1.0`` for `AnchorTSNE` and ``0.3`` for `AnchorUMAP`, whose
            clusters only separate again if the term stops early.
        fade: Fraction of the run, up to `end`, over which the weight falls to
            zero. ``None`` gives ``0.2`` for `AnchorTSNE` and ``0.1`` for
            `AnchorUMAP`.
        n_landmarks: Points every other point is compared with. Fewer are
            cheaper, but the noise of the draw costs local structure.
        refresh: Epochs a set of landmarks is kept.
    """

    end: int | float | None = None
    fade: int | float | None = None
    n_landmarks: int | None = None
    refresh: int | None = None


@dataclass(frozen=True)
class PhateDiffusion:
    """PHATE diffusion operator knobs beyond decay, gamma, t and the landmarks.

    Attributes:
        bandwidth_scale: Multiplier on the adaptive kernel bandwidth.
        thresh: Affinities below this are zeroed, which is what keeps the
            operator sparse.
        graph_symmetry: ``"add"``, ``"multiply"``, ``"mnn"`` or ``"none"``.
        n_svd: Singular vectors for spectral landmark selection.
        landmark_k_means: k-means of the spectral landmark selection (not the
            IVF one in `NeighbourParams`), ``"emeans"`` or ``"lloyd"``.
            ``None`` gives e-means.
        t_max: Largest diffusion time the VNE knee search will consider. Ignored
            when `t` is pinned.
    """

    bandwidth_scale: int | float | None = None
    thresh: int | float | None = None
    graph_symmetry: str | None = None
    n_svd: int | None = None
    landmark_k_means: str | None = None
    t_max: int | None = None

    @beartype
    def __post_init__(self) -> None:
        """Reject an unknown `landmark_k_means` at construction, see `check_choice`."""
        if self.landmark_k_means is not None:
            check_choice(self.landmark_k_means, K_MEANS, name="landmark_k_means")


#############
# Assembly  #
#############


@beartype
def group_to_dict(group: Any | None) -> dict[str, Any]:
    """Flatten a parameter group into the keys the core reads.

    Args:
        group: One of the dataclasses above, or ``None``.

    Returns:
        The fields that were set, keyed by name. Fields left at ``None`` are
        dropped rather than sent, so the crate's default applies to each of them
        independently.
    """
    if group is None:
        return {}
    return {
        f.name: value
        for f in fields(group)
        if (value := getattr(group, f.name)) is not None
    }


@beartype
def merge(group: Any | None, **overrides: Any) -> dict[str, Any] | None:
    """Flatten a group and fold in the estimator's own arguments.

    Args:
        group: The parameter group, or ``None``.
        **overrides: Constructor arguments that belong in this group, for
            example ``n_epochs`` for `UmapOptim`. A ``None`` is dropped, since
            it means the caller asked for the crate default.

    Returns:
        The merged dictionary, or ``None`` when nothing was set at all, which
        keeps the key out of the payload entirely.
    """
    merged = group_to_dict(group)
    merged.update({k: v for k, v in overrides.items() if v is not None})
    return merged or None
