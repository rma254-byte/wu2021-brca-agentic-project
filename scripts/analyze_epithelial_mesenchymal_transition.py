"""Compare epithelial/mesenchymal marker programs at graph interfaces."""

from pathlib import Path

import anndata as ad
import harmonypy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import spearmanr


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

MARKERS = {
    "epithelial_identity_score": [
        "EPCAM",
        "KRT7",
        "KRT8",
        "KRT18",
        "KRT19",
        "CDH1",
    ],
    "mesenchymal_ecm_score": [
        "COL1A1",
        "COL1A2",
        "DCN",
        "LUM",
        "PDGFRA",
        "FAP",
    ],
    "mesenchymal_contractile_score": ["ACTA2", "TAGLN", "PDGFRB"],
    "emt_associated_marker_score": ["VIM", "FN1"],
    "emt_regulator_score": ["SNAI1", "ZEB1", "TWIST1"],
}


def score_markers(source: ad.AnnData) -> pd.DataFrame:
    genes = list(dict.fromkeys(gene for panel in MARKERS.values() for gene in panel))
    missing = sorted(set(genes) - set(source.var_names))
    if missing:
        raise ValueError(f"Marker genes missing from the processed object: {missing}")

    indices = source.var_names.get_indexer(genes)
    expression = source.layers["log"][:, indices]
    if hasattr(expression, "to_memory"):
        expression = expression.to_memory()
    values = expression.toarray() if sparse.issparse(expression) else np.asarray(expression)
    values = values.astype(np.float32, copy=False)
    standard_deviation = values.std(axis=0)
    standard_deviation[standard_deviation == 0] = 1
    z_values = (values - values.mean(axis=0)) / standard_deviation
    z_scores = pd.DataFrame(z_values, columns=genes, index=source.obs_names)
    return pd.DataFrame(
        {
            score_name: z_scores[panel].mean(axis=1)
            for score_name, panel in MARKERS.items()
        },
        index=source.obs_names,
    )


def make_graph(
    embedding: np.ndarray, obs: pd.DataFrame
) -> tuple[sparse.csr_matrix, np.ndarray]:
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
    return graph.obsp["distances"].tocsr(), np.asarray(graph.obsm["X_umap"])


def interface_data(
    distances: sparse.csr_matrix,
    epithelial: np.ndarray,
    mesenchymal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mesenchymal_neighbors = np.zeros(len(epithelial), dtype=np.int16)
    for cell in np.flatnonzero(epithelial):
        start, end = distances.indptr[cell : cell + 2]
        neighbors = distances.indices[start:end]
        mesenchymal_neighbors[cell] = np.count_nonzero(mesenchymal[neighbors])
    return mesenchymal_neighbors, np.diff(distances.indptr)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    source = sc.read_h5ad(INPUT, backed="r")
    obs = source.obs.copy()
    labels = obs["fig1_type"].astype(str).to_numpy()
    epithelial = labels == "Epithelial cells"
    mesenchymal = labels == "Mesenchymal cells"
    scores = score_markers(source)

    baseline_distances = source.obsp["distances"].tocsr().copy()
    pca = np.asarray(source.obsm["X_pca"])[:, :20].astype(np.float64, copy=False)
    settings = {
        "Default lambda": (
            baseline_distances,
            np.asarray(source.obsm["X_umap"]),
        )
    }
    for lamb in (0.5, 0.25):
        harmony = harmonypy.run_harmony(
            pca,
            obs,
            "orig.ident",
            theta=2.0,
            sigma=0.1,
            lamb=lamb,
            max_iter_harmony=20,
            random_state=SEED,
            verbose=False,
        )
        embedding = np.asarray(harmony.Z_corr)
        if embedding.shape[0] != len(obs):
            embedding = embedding.T
        distances, coordinates = make_graph(embedding, obs)
        settings[f"lambda={lamb}"] = (distances, coordinates)

    order = np.random.default_rng(SEED).permutation(len(obs))
    fig, axes = plt.subplots(1, len(settings), figsize=(18, 5.5))
    for ax, (setting, (_, coordinates)) in zip(axes, settings.items()):
        colors = (
            pd.Series(labels[order])
            .map(TYPE_COLORS)
            .fillna("#dddddd")
            .to_numpy()
        )
        ax.scatter(
            coordinates[order, 0],
            coordinates[order, 1],
            c=colors,
            s=0.15,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(setting)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("UMAP comparison: default, lambda=0.5, and lambda=0.25")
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
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.16, top=0.90, wspace=0.04)
    fig.savefig(
        FIG_DIR / "epithelial_mesenchymal_umap_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / "epithelial_mesenchymal_umap_comparison.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    summary_rows = []
    tumor_rows = []
    interface_rows = []
    for setting, (distances, _) in settings.items():
        mes_neighbors, neighbor_counts = interface_data(
            distances, epithelial, mesenchymal
        )
        interface = epithelial & (mes_neighbors > 0)
        edge_fraction = (
            mes_neighbors.sum() / neighbor_counts[epithelial].sum()
            if neighbor_counts[epithelial].sum()
            else 0
        )
        epithelial_indices = np.flatnonzero(epithelial)

        for score_name in MARKERS:
            values = scores[score_name].to_numpy()
            interface_values = values[interface]
            other_values = values[epithelial & ~interface]
            rho, _ = spearmanr(
                mes_neighbors[epithelial],
                values[epithelial],
            )
            summary_rows.append(
                {
                    "setting": setting,
                    "marker_score": score_name,
                    "n_epithelial": int(epithelial.sum()),
                    "n_epithelial_with_mesenchymal_neighbors": int(interface.sum()),
                    "epithelial_interface_fraction": float(
                        interface.sum() / epithelial.sum()
                    ),
                    "directed_epithelial_to_mesenchymal_edge_fraction": float(
                        edge_fraction
                    ),
                    "interface_mean_score": float(np.mean(interface_values)) if len(interface_values) else np.nan,
                    "other_epithelial_mean_score": float(np.mean(other_values)),
                    "mean_score_difference": (
                        float(np.mean(interface_values) - np.mean(other_values))
                        if len(interface_values)
                        else np.nan
                    ),
                    "spearman_neighbor_fraction_vs_score": float(rho),
                }
            )

        for tumor in obs["orig.ident"].astype(str).unique():
            tumor_mask = obs["orig.ident"].astype(str).to_numpy() == tumor
            tumor_epithelial = epithelial & tumor_mask
            tumor_interface = tumor_epithelial & interface
            row = {
                "setting": setting,
                "tumor": tumor,
                "n_epithelial": int(tumor_epithelial.sum()),
                "n_interface_epithelial": int(tumor_interface.sum()),
                "interface_fraction": (
                    float(tumor_interface.sum() / tumor_epithelial.sum())
                    if tumor_epithelial.sum()
                    else np.nan
                ),
            }
            for score_name in MARKERS:
                values = scores[score_name].to_numpy()
                non_interface = tumor_epithelial & ~interface
                row[f"{score_name}_interface_minus_other"] = (
                    float(np.median(values[tumor_interface]) - np.median(values[non_interface]))
                    if tumor_interface.any() and non_interface.any()
                    else np.nan
                )
            tumor_rows.append(row)

        for cell in epithelial_indices:
            interface_rows.append(
                {
                    "setting": setting,
                    "cell": obs.index[cell],
                    "tumor": str(obs["orig.ident"].iat[cell]),
                    "mesenchymal_neighbors": int(mes_neighbors[cell]),
                    "neighbor_count": int(neighbor_counts[cell]),
                    **scores.iloc[cell].to_dict(),
                }
            )

    tumor_summary = pd.DataFrame(tumor_rows)
    for row in summary_rows:
        deltas = tumor_summary.loc[
            tumor_summary["setting"] == row["setting"],
            f'{row["marker_score"]}_interface_minus_other',
        ].dropna()
        expected_positive = row["marker_score"] != "epithelial_identity_score"
        row["n_tumors_with_interface"] = int(
            (tumor_summary.loc[tumor_summary["setting"] == row["setting"],
                               "n_interface_epithelial"] > 0).sum()
        )
        row["median_within_tumor_score_difference"] = (
            float(deltas.median()) if len(deltas) else np.nan
        )
        row["tumors_with_expected_direction"] = int(
            ((deltas < 0).sum() if not expected_positive else (deltas > 0).sum())
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLE_DIR / "epithelial_mesenchymal_marker_summary.csv", index=False)
    tumor_summary.to_csv(TABLE_DIR / "epithelial_mesenchymal_by_tumor.csv", index=False)
    pd.DataFrame(interface_rows).to_csv(
        TABLE_DIR / "epithelial_interface_cells.csv", index=False
    )

    row_names = list(MARKERS)
    fig, axes = plt.subplots(
        len(row_names),
        len(settings),
        figsize=(6 * len(settings), 3.2 * len(row_names)),
        squeeze=False,
    )
    for column, (setting, (distances, _)) in enumerate(settings.items()):
        mes_neighbors, _ = interface_data(distances, epithelial, mesenchymal)
        interface = epithelial & (mes_neighbors > 0)
        other = epithelial & ~interface
        for row, score_name in enumerate(row_names):
            ax = axes[row, column]
            values = scores[score_name].to_numpy()
            boxes = ax.boxplot(
                [values[other], values[interface]],
                tick_labels=[
                    f"Other epithelial\nn={other.sum()}",
                    f"Interface epithelial\nn={interface.sum()}",
                ],
                patch_artist=True,
                showfliers=False,
                whis=(10, 90),
                widths=0.55,
            )
            for patch, color in zip(boxes["boxes"], ("#bdbdbd", "#CC79A7")):
                patch.set_facecolor(color)
                patch.set_alpha(0.75)
            for median in boxes["medians"]:
                median.set_color("#222222")
            ax.axhline(0, color="#777777", linewidth=0.7, linestyle="--")
            ax.set_title(setting if row == 0 else "")
            ax.set_ylabel(score_name.replace("_", " "))
            ax.tick_params(axis="x", labelsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Marker programs in epithelial cells by mesenchymal-neighbor status",
        y=0.995,
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.04, top=0.96, hspace=0.35, wspace=0.25)
    fig.savefig(
        FIG_DIR / "epithelial_mesenchymal_marker_scores.png",
        dpi=200,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / "epithelial_mesenchymal_marker_scores.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)
    source.file.close()

    print(summary.to_string(index=False))
    print("\nInterface epithelial counts by setting:")
    print(
        tumor_summary.groupby("setting")["n_interface_epithelial"]
        .agg(["sum", "count"])
        .to_string()
    )


if __name__ == "__main__":
    main()
