"""Compare the baseline UMAP with Harmony settings closer to the paper's dimensions."""

from pathlib import Path

import anndata as ad
import harmonypy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/wu2021_umap.h5ad"
TABLE_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
SEED = 0
NEIGHBORS = 30

TYPE_COLORS = {
    "T cells": "#56B4E9",
    "B cells": "#F0E442",
    "Plasmablasts": "#999999",
    "Myeloid cells": "#009E73",
    "Epithelial cells": "#E69F00",
    "Cycling cells": "#0072B2",
    "Mesenchymal cells": "#D55E00",
    "Endothelial cells": "#CC79A7",
}


def build_graph(embedding: np.ndarray, obs: pd.DataFrame) -> ad.AnnData:
    graph = ad.AnnData(obs=obs[["orig.ident", "fig1_type"]].copy())
    graph.obsm["X_integrated"] = embedding
    sc.pp.neighbors(
        graph,
        use_rep="X_integrated",
        n_neighbors=NEIGHBORS,
        metric="cosine",
        random_state=SEED,
    )
    sc.tl.umap(graph, min_dist=0.3, random_state=42)
    return graph


def graph_metrics(
    distances: sparse.csr_matrix,
    labels: np.ndarray,
    tumors: np.ndarray,
) -> dict[str, float]:
    categories = {
        "epithelial": labels == "Epithelial cells",
        "mesenchymal": labels == "Mesenchymal cells",
        "endothelial": labels == "Endothelial cells",
    }
    results = {}
    for first, second in (
        ("epithelial", "mesenchymal"),
        ("endothelial", "mesenchymal"),
    ):
        first_mask = categories[first]
        second_mask = categories[second]
        edges = total = 0
        for cell in np.flatnonzero(first_mask | second_mask):
            start, end = distances.indptr[cell : cell + 2]
            neighbors = distances.indices[start:end]
            edges += int(np.count_nonzero(second_mask[neighbors]) if first_mask[cell]
                         else np.count_nonzero(first_mask[neighbors]))
            total += len(neighbors)
        results[f"{first}_{second}_directed_edge_fraction"] = edges / max(total, 1)

    mixing = []
    for cell in range(distances.shape[0]):
        start, end = distances.indptr[cell : cell + 2]
        neighbors = distances.indices[start:end]
        if neighbors.size:
            mixing.append(np.mean(tumors[neighbors] != tumors[cell]))
    results["mean_neighbor_tumor_mix_fraction"] = float(np.mean(mixing))
    return results


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    source = sc.read_h5ad(INPUT, backed="r")
    obs = source.obs.copy()
    labels = obs["fig1_type"].astype(str).to_numpy()
    tumors = obs["orig.ident"].astype(str).to_numpy()
    pca = np.asarray(source.obsm["X_pca"])

    settings = {
        "Baseline: Harmony 20 / graph 20": (
            source.obsp["distances"].tocsr().copy(),
            np.asarray(source.obsm["X_umap"]),
        )
    }
    rows = [
        {
            "setting": "Baseline: Harmony 20 / graph 20",
            "harmony_dimensions": 20,
            "graph_dimensions": 20,
            **graph_metrics(settings["Baseline: Harmony 20 / graph 20"][0], labels, tumors),
        }
    ]

    harmony = harmonypy.run_harmony(
        pca[:, :30].astype(np.float64, copy=False),
        obs,
        "orig.ident",
        theta=2.0,
        sigma=0.1,
        max_iter_harmony=20,
        random_state=SEED,
        verbose=False,
    )
    corrected = np.asarray(harmony.Z_corr)
    if corrected.shape[0] != len(obs):
        corrected = corrected.T

    for graph_dimensions, name in (
        (20, "Harmony 30 / graph 20 (paper-like dimensions)"),
        (30, "Harmony 30 / graph 30"),
    ):
        graph = build_graph(corrected[:, :graph_dimensions], obs)
        distances = graph.obsp["distances"].tocsr()
        coordinates = np.asarray(graph.obsm["X_umap"])
        settings[name] = (distances, coordinates)
        rows.append(
            {
                "setting": name,
                "harmony_dimensions": 30,
                "graph_dimensions": graph_dimensions,
                **graph_metrics(distances, labels, tumors),
            }
        )
        del graph

    order = np.random.default_rng(SEED).permutation(len(obs))
    fig, axes = plt.subplots(1, len(settings), figsize=(18, 5.5))
    colors = (
        pd.Series(labels[order])
        .map(TYPE_COLORS)
        .fillna("#dddddd")
        .to_numpy()
    )
    for ax, (name, (_, coordinates)) in zip(axes, settings.items()):
        ax.scatter(
            coordinates[order, 0],
            coordinates[order, 1],
            c=colors,
            s=0.15,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color)
        for color in TYPE_COLORS.values()
    ]
    fig.legend(
        handles,
        TYPE_COLORS.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=False,
    )
    fig.suptitle("Python/Harmony approximation of the paper's dimension settings")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.16, top=0.88, wspace=0.04)
    fig.savefig(
        FIG_DIR / "paper_like_harmony_umap_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / "paper_like_harmony_umap_comparison.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    pd.DataFrame(rows).to_csv(
        TABLE_DIR / "paper_like_harmony_umap_metrics.csv", index=False
    )
    source.file.close()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
