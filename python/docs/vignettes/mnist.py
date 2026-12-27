# %% [markdown]
# # Every method on MNIST
#
# The other vignettes run on synthetic data, because there you know what the
# right answer looks like. This one is the opposite: all thirteen methods on the
# 70,000 handwritten digits everyone has seen a hundred times, defaults
# throughout, one picture each.
#
# Mind what this data is. Ten classes, each a fairly clean cluster in pixel
# space, with no trajectory anywhere. So it flatters the methods that like
# clusters. PHATE and diffusion maps are made for continua, and this is not
# their home turf.

# %%
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA

import manifolds_rs as mf

# %% [markdown]
# ## Data
#
# Pixels scaled to `[0, 1]`, then 50 principal components. The first run
# downloads MNIST from OpenML.

# %%
pixels, digit = fetch_openml(
    "mnist_784", as_frame=False, parser="liac-arff", return_X_y=True
)
digit = digit.astype(int)
X = PCA(50, svd_solver="full").fit_transform(pixels / 255).astype(np.float32)
X.shape

# %% [markdown]
# ## One neighbour graph for all of them
#
# Every method starts from a kNN graph, so build it once. t-SNE is the greedy
# one with three times the perplexity, 90 neighbours at the default. Everybody
# else gets the leading columns, as many as they would have searched for
# themselves.

# %%
ind, dist = mf.knn_graph(X, k=90, ann="kmknn")

methods = {
    "UMAP": (mf.UMAP(), 15),
    "anchor UMAP": (mf.AnchorUMAP(), 15),
    "densMAP": (mf.DensMAP(), 15),
    "t-SNE": (mf.TSNE(), 90),
    "den-SNE": (mf.DensNE(), 90),
    "DREAMS": (mf.DREAMS(), 90),
    "anchor t-SNE": (mf.AnchorTSNE(), 90),
    "PaCMAP": (mf.PaCMAP(), 60),
    "LocalMAP": (mf.LocalMAP(), 60),
    "NCVis": (mf.NCVis(), 15),
    "ForceAtlas2": (mf.ForceAtlas2(), 15),
    "PHATE": (mf.PHATE(), 5),
    "Diffusion maps": (mf.DiffusionMaps(), 5),
}
embeddings = {"PCA": X[:, :2]} | {
    name: est.fit_transform(X, knn_indices=ind[:, :k], knn_distances=dist[:, :k])
    for name, (est, k) in methods.items()
}

# %% [markdown]
# ## The gallery

# %%
# shuffled, so no digit is always drawn on top
order = np.random.default_rng(42).permutation(len(digit))

fig, axes = plt.subplots(5, 3, figsize=(12, 20))
axes.flat[-1].axis("off")
for ax, (name, emb) in zip(axes.flat, embeddings.items(), strict=False):
    points = ax.scatter(
        emb[order, 0], emb[order, 1], c=digit[order], s=0.5, cmap="tab10", alpha=0.5
    )
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
legend = fig.legend(
    *points.legend_elements(alpha=1), ncols=10, loc="lower center", frameon=False
)
fig.tight_layout(rect=(0, 0.02, 1, 1))

# %% [markdown]
# ## What to look at
#
# - **4, 7 and 9 sit together, and so do 3, 5 and 8.** Nearly every panel
#   agrees on that, and it's the part I'd trust: those digits do look alike.
# - **UMAP and t-SNE** both give you the ten digits. UMAP runs at our default
#   `min_dist = 0.5` here, so the clusters are fat and touch. Set it to `0.1`
#   for the tight islands you know from umap-learn.
# - **densMAP** squeezes the 1s into a thin arc. They are the tightest class by
#   a mile, everybody writes a 1 the same way, and plain UMAP hides that. den-SNE
#   moves in the same direction, but at its default `lambda_` you have to squint.
# - **DREAMS** pulls t-SNE towards the PCA panel, and pays for it here: several
#   digits end up in pieces.
# - **anchor UMAP** keeps the ten digits whole and moves them around a bit.
#   **anchor t-SNE** holds together better than DREAMS, but not for free: the 0s
#   come apart. `weight=0.003` keeps them in one piece on this data.
# - **PaCMAP, LocalMAP and NCVis** leave the most white space. LocalMAP separates
#   the groups PaCMAP leaves touching, which is what it was built for. NCVis
#   cuts the 2s in two. It is also lock-free, so your panel will differ from
#   this one.
# - **ForceAtlas2, PHATE and diffusion maps** show you gradients between digits.
#   There aren't any worth showing. Two diffusion components find the 0s and the
#   1s and stack most of the rest. For trajectories, see the
#   [PHATE vignette](../phate_diffusion/).
#
# And the usual warning: gaps and distances between islands are not
# measurements, however tidy they look.
