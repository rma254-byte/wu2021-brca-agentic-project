"""Sweep Harmony, graph, and UMAP settings without changing the baseline object."""

import argparse
from pathlib import Path

import anndata as ad
import harmonypy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/wu2021_umap.h5ad"
TABLE_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
SEED = 0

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


def graph_metrics(
    embedding: np.ndarray,
    obs: pd.DataFrame,
    labels: np.ndarray,
    tumors: np.ndarray,
    n_neighbors: int,
) -> dict[str, float]:
    graph = ad.AnnData(obs=obs[["orig.ident", "fig1_type"]].copy())
    graph.obsm["X_integrated"] = embedding
    sc.pp.neighbors(
        graph,
        use_rep="X_integrated",
        n_neighbors=n_neighbors,
        metric="cosine",
        random_state=SEED,
    )
    distances = graph.obsp["distances"].tocsr()
    categories = {
        "epithelial": labels == "Epithelial cells",
        "mesenchymal": labels == "Mesenchymal cells",
        "endothelial": labels == "Endothelial cells",
    }
    results: dict[str, float] = {}

    for first, second in (
        ("epithelial", "mesenchymal"),
        ("endothelial", "mesenchymal"),
        ("epithelial", "endothelial"),
    ):
        first_mask = categories[first]
        second_mask = categories[second]
        first_fractions = []
        second_fractions = []
        first_edges = second_edges = first_total = second_total = 0

        for cell in np.flatnonzero(first_mask):
            neighbors = distances.indices[
                distances.indptr[cell] : distances.indptr[cell + 1]
            ]
            if neighbors.size:
                count = np.count_nonzero(second_mask[neighbors])
                first_fractions.append(count / neighbors.size)
                first_edges += count
                first_total += neighbors.size

        for cell in np.flatnonzero(second_mask):
            neighbors = distances.indices[
                distances.indptr[cell] : distances.indptr[cell + 1]
            ]
            if neighbors.size:
                count = np.count_nonzero(first_mask[neighbors])
                second_fractions.append(count / neighbors.size)
                second_edges += count
                second_total += neighbors.size

        results[f"{first}_to_{second}_mean_neighbor_fraction"] = float(
            np.mean(first_fractions)
        )
        results[f"{second}_to_{first}_mean_neighbor_fraction"] = float(
            np.mean(second_fractions)
        )
        results[f"{first}_{second}_directed_edge_fraction"] = float(
            (first_edges + second_edges) / max(first_total + second_total, 1)
        )

    tumor_mix = []
    for cell in range(distances.shape[0]):
        neighbors = distances.indices[
            distances.indptr[cell] : distances.indptr[cell + 1]
        ]
        if neighbors.size:
            tumor_mix.append(np.mean(tumors[neighbors] != tumors[cell]))
    results["mean_neighbor_tumor_mix_fraction"] = float(np.mean(tumor_mix))
    return results


def run_harmony(
    pca: np.ndarray,
    obs: pd.DataFrame,
    *,
    theta: float,
    sigma: float,
    lamb: float | None,
) -> np.ndarray:
    kwargs = {
        "theta": theta,
        "sigma": sigma,
        "max_iter_harmony": 20,
        "random_state": SEED,
        "verbose": False,
    }
    if lamb is not None:
        kwargs["lamb"] = lamb
    result = harmonypy.run_harmony(pca, obs, "orig.ident", **kwargs)
    embedding = np.asarray(result.Z_corr)
    return embedding if embedding.shape[0] == len(obs) else embedding.T


def main(n_pcs: int) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    source = sc.read_h5ad(INPUT, backed="r")
    obs = source.obs.copy()
    pca = np.asarray(source.obsm["X_pca"])
    del source
    labels = obs["fig1_type"].astype(str).to_numpy()
    tumors = obs["orig.ident"].astype(str).to_numpy()

    settings = [
        (f"baseline_pc{n_pcs}_theta2_sigma0.1_lambda_auto", 2.0, 0.1, None),
        ("theta0.5", 0.5, 0.1, None),
        ("theta1", 1.0, 0.1, None),
        ("theta4", 4.0, 0.1, None),
        ("sigma0.2", 2.0, 0.2, None),
        ("lambda0.5", 2.0, 0.1, 0.5),
        ("lambda1", 2.0, 0.1, 1.0),
        ("lambda2", 2.0, 0.1, 2.0),
    ]
    integration_rows = []
    embeddings = {}

    for name, theta, sigma, lamb in settings:
        print(f"Integration sweep: {name}", flush=True)
        embedding = run_harmony(
            pca[:, :n_pcs].astype(np.float64, copy=False),
            obs,
            theta=theta,
            sigma=sigma,
            lamb=lamb,
        )
        metrics = graph_metrics(embedding, obs, labels, tumors, 30)
        integration_rows.append(
            {
                "setting": name,
                "n_pcs": n_pcs,
                "theta": theta,
                "sigma": sigma,
                "lamb": "auto" if lamb is None else lamb,
                "n_neighbors": 30,
                **metrics,
            }
        )
        if name == f"baseline_pc{n_pcs}_theta2_sigma0.1_lambda_auto":
            embeddings[f"baseline_theta2_lambda_auto_pc{n_pcs}"] = embedding
        elif name == "lambda0.5":
            embeddings[f"theta2_lambda0.5_pc{n_pcs}"] = embedding

    suffix = "_pc30" if n_pcs == 30 else ""
    pd.DataFrame(integration_rows).to_csv(
        TABLE_DIR / f"harmony_parameter_sweep{suffix}.csv", index=False
    )

    neighbor_rows = []
    for name, embedding in embeddings.items():
        for n_neighbors in (15, 30, 50, 100):
            metrics = graph_metrics(
                embedding, obs, labels, tumors, n_neighbors
            )
            neighbor_rows.append(
                {
                    "setting": name,
                    "n_neighbors": n_neighbors,
                    **metrics,
                }
            )
    pd.DataFrame(neighbor_rows).to_csv(
        TABLE_DIR / f"harmony_neighbors_sweep{suffix}.csv", index=False
    )

    layout_settings = [
        (0.1, 1.0),
        (0.3, 1.0),
        (0.5, 1.0),
        (0.1, 1.5),
        (0.3, 1.5),
        (0.5, 1.5),
    ]
    layout_rows = []
    fig, axes = plt.subplots(6, 2, figsize=(12, 28))
    for column, (name, embedding) in enumerate(embeddings.items()):
        graph = ad.AnnData(obs=obs[["orig.ident", "fig1_type"]].copy())
        graph.obsm["X_integrated"] = embedding
        sc.pp.neighbors(
            graph,
            use_rep="X_integrated",
            n_neighbors=30,
            metric="cosine",
            random_state=SEED,
        )

        for row, (min_dist, spread) in enumerate(layout_settings):
            sc.tl.umap(
                graph,
                min_dist=min_dist,
                spread=spread,
                random_state=42,
            )
            xy = graph.obsm["X_umap"]
            order = np.random.default_rng(SEED).permutation(len(obs))
            axes[row, column].scatter(
                xy[order, 0],
                xy[order, 1],
                c=pd.Series(labels[order]).map(TYPE_COLORS).values,
                s=0.08,
                linewidths=0,
                rasterized=True,
            )
            axes[row, column].set_title(
                f"{name}\nmin_dist={min_dist}, spread={spread}",
                fontsize=9,
            )
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            layout_rows.append(
                {
                    "setting": name,
                    "n_neighbors": 30,
                    "min_dist": min_dist,
                    "spread": spread,
                    "random_state": 42,
                }
            )
        del graph

    fig.tight_layout()
    fig.savefig(
        FIG_DIR / f"harmony_umap_layout_sweep{suffix}.png",
        dpi=180,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / f"harmony_umap_layout_sweep{suffix}.pdf",
        bbox_inches="tight",
    )
    pd.DataFrame(layout_rows).to_csv(
        TABLE_DIR / f"harmony_umap_layout_sweep{suffix}.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pc-count",
        type=int,
        choices=(20, 30),
        default=20,
        help="Number of PCA dimensions used for Harmony (default: 20).",
    )
    main(parser.parse_args().pc_count)
