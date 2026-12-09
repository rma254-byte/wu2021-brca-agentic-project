"""Inspect epithelial-mesenchymal neighbor edges and marker patterns."""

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

MODULES = {
    "epithelial_score": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1"],
    "emt_score": ["VIM", "FN1", "ZEB1", "SNAI1"],
    "stromal_score": [
        "COL1A1",
        "COL1A2",
        "DCN",
        "LUM",
        "FAP",
        "ACTA2",
        "TAGLN",
    ],
}
COLORS = {
    ("Baseline", "Epithelial cells"): "#E69F00",
    ("Baseline", "Mesenchymal cells"): "#D55E00",
    ("lambda=0.5", "Epithelial cells"): "#0072B2",
    ("lambda=0.5", "Mesenchymal cells"): "#CC79A7",
}


def cross_lineage_edges(
    distances: sparse.csr_matrix,
    labels: np.ndarray,
    obs: pd.DataFrame,
    setting: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    epithelial = labels == "Epithelial cells"
    mesenchymal = labels == "Mesenchymal cells"
    n_cells = len(labels)
    outgoing = np.zeros(n_cells, dtype=np.int32)
    incoming = np.zeros(n_cells, dtype=np.int32)
    neighbor_counts = np.diff(distances.indptr)
    edges = []

    for source in np.flatnonzero(epithelial | mesenchymal):
        start, end = distances.indptr[source : source + 2]
        targets = distances.indices[start:end]
        values = distances.data[start:end]
        cross = (epithelial[source] & mesenchymal[targets]) | (
            mesenchymal[source] & epithelial[targets]
        )
        cross_targets = targets[cross]
        outgoing[source] = len(cross_targets)
        if len(cross_targets):
            np.add.at(incoming, cross_targets, 1)
            for target, distance in zip(cross_targets, values[cross]):
                edges.append(
                    {
                        "setting": setting,
                        "source_cell": obs.index[source],
                        "target_cell": obs.index[target],
                        "source_tumor": obs["orig.ident"].iat[source],
                        "target_tumor": obs["orig.ident"].iat[target],
                        "source_label": labels[source],
                        "target_label": labels[target],
                        "distance": float(distance),
                    }
                )

    cell_table = obs[
        ["orig.ident", "celltype_major", "celltype_minor", "celltype_subset"]
    ].copy()
    cell_table["celltype"] = labels
    cell_table["setting"] = setting
    cell_table["outgoing_cross_edges"] = outgoing
    cell_table["incoming_cross_edges"] = incoming
    cell_table["neighbor_count"] = neighbor_counts
    cell_table["outgoing_cross_fraction"] = np.divide(
        outgoing,
        neighbor_counts,
        out=np.zeros(n_cells, dtype=float),
        where=neighbor_counts > 0,
    )
    cell_table["interface_endpoint"] = (outgoing + incoming) > 0
    interface_cells = cell_table.loc[cell_table["interface_endpoint"]].copy()
    edge_table = pd.DataFrame(edges)
    return interface_cells, edge_table


def module_scores(source: ad.AnnData) -> pd.DataFrame:
    genes = list(dict.fromkeys(gene for panel in MODULES.values() for gene in panel))
    available = [gene for gene in genes if gene in source.var_names]
    missing = sorted(set(genes) - set(available))
    if missing:
        raise ValueError(f"Marker genes missing from the processed object: {missing}")

    indices = source.var_names.get_indexer(available)
    expression = source.layers["log"][:, indices]
    if hasattr(expression, "to_memory"):
        expression = expression.to_memory()
    values = expression.toarray() if sparse.issparse(expression) else np.asarray(expression)
    values = values.astype(np.float32, copy=False)
    standard_deviation = values.std(axis=0)
    standard_deviation[standard_deviation == 0] = 1
    z_values = (values - values.mean(axis=0)) / standard_deviation
    z_scores = pd.DataFrame(z_values, columns=available, index=source.obs_names)
    return pd.DataFrame(
        {
            score_name: z_scores[panel].mean(axis=1)
            for score_name, panel in MODULES.items()
        },
        index=source.obs_names,
    )


def summarize_by_tumor(
    endpoints: pd.DataFrame,
    obs: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    endpoint_counts = endpoints.groupby(
        ["setting", "orig.ident", "celltype"], observed=True
    ).size().rename("n_interface_endpoints").reset_index().rename(
        columns={"orig.ident": "tumor"}
    )
    complete = pd.MultiIndex.from_product(
        [
            ["Baseline", "lambda=0.5"],
            obs["orig.ident"].unique(),
            ["Epithelial cells", "Mesenchymal cells"],
        ],
        names=["setting", "tumor", "celltype"],
    ).to_frame(index=False)
    counts = (
        pd.DataFrame({"tumor": obs["orig.ident"].to_numpy(), "celltype": labels})
        .groupby(["tumor", "celltype"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    result = (
        complete.merge(counts, on=["tumor", "celltype"], how="left")
        .merge(
            endpoint_counts,
            on=["setting", "tumor", "celltype"],
            how="left",
        )
    )
    result["n_interface_endpoints"] = result["n_interface_endpoints"].fillna(0)
    result["interface_fraction"] = result["n_interface_endpoints"] / result[
        "n_cells"
    ].replace(0, np.nan)
    return result


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    source = sc.read_h5ad(INPUT, backed="r")
    obs = source.obs.copy()
    labels = obs["fig1_type"].astype(str).to_numpy()
    pca = np.asarray(source.obsm["X_pca"])[:, :20].astype(np.float64)
    scores = module_scores(source)

    baseline = source.obsp["distances"].tocsr().copy()
    harmony = harmonypy.run_harmony(
        pca,
        obs,
        "orig.ident",
        theta=2.0,
        sigma=0.1,
        lamb=0.5,
        max_iter_harmony=20,
        random_state=SEED,
        verbose=False,
    )
    embedding = np.asarray(harmony.Z_corr)
    if embedding.shape[0] != len(obs):
        embedding = embedding.T

    graph = ad.AnnData(obs=obs[["orig.ident", "fig1_type"]].copy())
    graph.obsm["X_integrated"] = embedding
    sc.pp.neighbors(
        graph,
        use_rep="X_integrated",
        n_neighbors=NEIGHBORS,
        metric="cosine",
        random_state=SEED,
    )
    candidate = graph.obsp["distances"].tocsr()

    all_endpoints = []
    all_edges = []
    for setting, distances in (("Baseline", baseline), ("lambda=0.5", candidate)):
        endpoints, edges = cross_lineage_edges(distances, labels, obs, setting)
        all_endpoints.append(endpoints)
        all_edges.append(edges)

    endpoints = pd.concat(all_endpoints).join(scores, how="left")
    edges = pd.concat(all_edges, ignore_index=True)
    edges["same_tumor"] = edges["source_tumor"] == edges["target_tumor"]
    edges["tumor_pair"] = edges["source_tumor"] + " -> " + edges["target_tumor"]
    endpoints.to_csv(TABLE_DIR / "bridge_interface_cells.csv", index_label="cell")
    edges.to_csv(TABLE_DIR / "bridge_neighbor_edges.csv", index=False)
    edges.groupby(
        ["setting", "source_label", "target_label"], observed=True
    ).agg(
        directed_edges=("source_cell", "size"),
        same_tumor_edges=("same_tumor", "sum"),
        same_tumor_fraction=("same_tumor", "mean"),
        tumor_pairs=("tumor_pair", "nunique"),
        source_tumors=("source_tumor", "nunique"),
        target_tumors=("target_tumor", "nunique"),
    ).reset_index().to_csv(TABLE_DIR / "bridge_edge_summary.csv", index=False)
    summarize_by_tumor(endpoints, obs, labels).to_csv(
        TABLE_DIR / "bridge_by_tumor.csv", index=False
    )

    correlation_rows = []
    score_summary_rows = []
    for setting in ("Baseline", "lambda=0.5"):
        subset = endpoints[endpoints["setting"] == setting]
        for celltype in ("Epithelial cells", "Mesenchymal cells"):
            group_mask = labels == celltype
            group_cells = obs.index[group_mask]
            full = scores.loc[group_cells].copy()
            # Keep all cells in the group so non-interface cells are the control.
            local = obs.loc[group_cells, ["orig.ident"]].copy()
            local["outgoing_cross_fraction"] = 0.0
            local["interface_endpoint"] = False
            interface = subset[subset["celltype"] == celltype]
            local.loc[interface.index, "outgoing_cross_fraction"] = interface[
                "outgoing_cross_fraction"
            ]
            local.loc[interface.index, "interface_endpoint"] = True
            local = local.join(full)

            for score_name in MODULES:
                correlation, p_value = spearmanr(
                    local["outgoing_cross_fraction"], local[score_name]
                )
                correlation_rows.append(
                    {
                        "setting": setting,
                        "celltype": celltype,
                        "marker_score": score_name,
                        "n_cells": len(local),
                        "spearman_rho": float(correlation),
                        "p_value": float(p_value),
                    }
                )
                for is_interface, subset_scores in local.groupby(
                    "interface_endpoint", observed=True
                ):
                    score_summary_rows.append(
                        {
                            "setting": setting,
                            "celltype": celltype,
                            "marker_score": score_name,
                            "interface_endpoint": bool(is_interface),
                            "n_cells": len(subset_scores),
                            "median_score": float(subset_scores[score_name].median()),
                            "mean_score": float(subset_scores[score_name].mean()),
                        }
                    )

    pd.DataFrame(correlation_rows).to_csv(
        TABLE_DIR / "bridge_marker_correlations.csv", index=False
    )
    pd.DataFrame(score_summary_rows).to_csv(
        TABLE_DIR / "bridge_marker_score_summary.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, setting in zip(axes, ("Baseline", "lambda=0.5")):
        setting_endpoints = endpoints[endpoints["setting"] == setting]
        for celltype in ("Epithelial cells", "Mesenchymal cells"):
            mask = labels == celltype
            cell_ids = obs.index[mask]
            is_interface = cell_ids.isin(setting_endpoints.index)
            ax.scatter(
                scores.loc[cell_ids[~is_interface], "epithelial_score"],
                scores.loc[cell_ids[~is_interface], "emt_score"],
                s=1,
                alpha=0.12,
                color=COLORS[(setting, celltype)],
                label=f"{celltype} (other)",
                rasterized=True,
            )
            ax.scatter(
                scores.loc[cell_ids[is_interface], "epithelial_score"],
                scores.loc[cell_ids[is_interface], "emt_score"],
                s=9,
                alpha=0.7,
                color=COLORS[(setting, celltype)],
                edgecolors="black",
                linewidths=0.15,
                label=f"{celltype} interface",
                rasterized=True,
            )
        ax.set_title(setting)
        ax.set_xlabel("Epithelial marker score")
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("EMT-associated marker score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bridge_marker_scores.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "bridge_marker_scores.pdf", bbox_inches="tight")
    plt.close(fig)

    tumor_summary = pd.read_csv(TABLE_DIR / "bridge_by_tumor.csv")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    tumors = list(obs["orig.ident"].drop_duplicates())
    for ax, celltype in zip(
        axes, ("Epithelial cells", "Mesenchymal cells")
    ):
        for setting, color, marker in (
            ("Baseline", "#777777", "o"),
            ("lambda=0.5", "#0072B2", "s"),
        ):
            subset = tumor_summary[
                (tumor_summary["celltype"] == celltype)
                & (tumor_summary["setting"] == setting)
            ].set_index("tumor").reindex(tumors)
            ax.plot(
                np.arange(len(tumors)),
                subset["interface_fraction"],
                color=color,
                marker=marker,
                markersize=3,
                label=setting,
            )
        ax.set_ylabel(f"{celltype}\ninterface fraction")
        ax.legend(frameon=False)
    axes[-1].set_xticks(np.arange(len(tumors)))
    axes[-1].set_xticklabels(tumors, rotation=60, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bridge_interface_by_tumor.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "bridge_interface_by_tumor.pdf", bbox_inches="tight")
    plt.close(fig)

    print("Cross-group edge counts:")
    print(edges.groupby(["setting", "source_label", "target_label"]).size().to_string())
    print("\nInterface endpoints by tumor:")
    print(
        tumor_summary.groupby(["setting", "celltype"])["n_interface_endpoints"]
        .agg(["sum", "count", "mean"])
        .to_string()
    )
    print("\nMarker-score correlations:")
    print(pd.DataFrame(correlation_rows).to_string(index=False))


if __name__ == "__main__":
    main()
