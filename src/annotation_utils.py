"""Helpers for comparing LLM cell-type annotations against the Wu et al. 2021 labels.

The paper's labels (GEO metadata column ``celltype_minor``) are mapped onto a
scoring vocabulary. Free-text labels from CyteType and CASSIA are mapped onto the
same vocabulary with ordered keyword rules. Every scoring class has a parent
lineage, which gives the "major" level and the partial-credit rule.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# --------------------------------------------------------------------------
# 1. Paper labels -> scoring vocabulary
# --------------------------------------------------------------------------
# Distinctions no marker list can recover are collapsed and documented here:
#   * the four SCSubtype cancer classes (Basal/Her2/LumA/LumB SC) come from a
#     signature classifier, so they collapse to "Cancer epithelial"
#   * PVL Immature vs Differentiated and the three blood-endothelial states come
#     from pseudotime, so they collapse to "PVL" and "Vascular endothelial"
PAPER_MINOR_TO_SCORING = {
    "T cells CD4+": "CD4 T",
    "T cells CD8+": "CD8 T",
    "NK cells": "NK",
    "NKT cells": "NKT",
    "Cycling T-cells": "Cycling T",
    "B cells Memory": "Memory B",
    "B cells Naive": "Naive B",
    "Plasmablasts": "Plasmablast",
    "Macrophage": "Macrophage",
    "Monocyte": "Monocyte",
    "DCs": "DC",
    "Cycling_Myeloid": "Cycling myeloid",
    "Cancer Basal SC": "Cancer epithelial",
    "Cancer Her2 SC": "Cancer epithelial",
    "Cancer LumA SC": "Cancer epithelial",
    "Cancer LumB SC": "Cancer epithelial",
    "Cancer Cycling": "Cycling cancer",
    "Luminal Progenitors": "Luminal progenitor",
    "Mature Luminal": "Mature luminal",
    "Myoepithelial": "Myoepithelial",
    "CAFs MSC iCAF-like": "iCAF",
    "CAFs myCAF-like": "myCAF",
    "PVL Immature": "PVL",
    "PVL Differentiated": "PVL",
    "Cycling PVL": "Cycling PVL",
    "Endothelial ACKR1": "Vascular endothelial",
    "Endothelial CXCL12": "Vascular endothelial",
    "Endothelial RGS5": "Vascular endothelial",
    "Endothelial Lymphatic LYVE1": "Lymphatic endothelial",
}

# Every scoring class (including the "unspecified" ones a tool can produce)
# belongs to one major lineage. Major lineages follow celltype_major, with
# cancer and normal epithelial merged (no marker list separates them reliably;
# the paper needed inferCNV for that).
LINEAGE = {
    "CD4 T": "T/NK", "CD8 T": "T/NK", "NK": "T/NK", "NKT": "T/NK",
    "Cycling T": "T/NK", "T (unspecified)": "T/NK",
    "Memory B": "B", "Naive B": "B", "B (unspecified)": "B",
    "Plasmablast": "Plasmablast",
    "Macrophage": "Myeloid", "Monocyte": "Myeloid", "DC": "Myeloid",
    "Cycling myeloid": "Myeloid", "Myeloid (unspecified)": "Myeloid",
    "Cancer epithelial": "Epithelial", "Cycling cancer": "Epithelial",
    "Luminal progenitor": "Epithelial", "Mature luminal": "Epithelial",
    "Myoepithelial": "Epithelial", "Luminal (unspecified)": "Epithelial",
    "Epithelial (unspecified)": "Epithelial",
    "iCAF": "CAF", "myCAF": "CAF", "Fibroblast (unspecified)": "CAF",
    "PVL": "PVL", "Cycling PVL": "PVL",
    "Mesenchymal (unspecified)": "Mesenchymal (unspecified)",
    "Vascular endothelial": "Endothelial", "Lymphatic endothelial": "Endothelial",
    "Endothelial (unspecified)": "Endothelial",
    "Cycling (unspecified)": "Unmapped",
    "Unmapped": "Unmapped",
}

# Major-level pairs that earn partial credit: CAFs and PVL are both
# "Mesenchymal cells" in Fig. 1a.
MAJOR_PARTIAL = {
    ("CAF", "PVL"), ("PVL", "CAF"),
    ("CAF", "Mesenchymal (unspecified)"), ("PVL", "Mesenchymal (unspecified)"),
}


def paper_labels(obs: pd.DataFrame, level: str) -> pd.Series:
    """Per-cell reference labels at 'minor' or 'major' level."""
    minor = obs["celltype_minor"].astype(str).map(PAPER_MINOR_TO_SCORING)
    if minor.isna().any():
        missing = sorted(obs.loc[minor.isna(), "celltype_minor"].astype(str).unique())
        raise ValueError(f"celltype_minor values with no scoring class: {missing}")
    return minor if level == "minor" else minor.map(LINEAGE)


# --------------------------------------------------------------------------
# 2. Tool free text -> scoring vocabulary
# --------------------------------------------------------------------------
def _has(text: str, *patterns: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def harmonize_minor(label) -> str:
    """Map one free-text label from CyteType or CASSIA to the scoring vocabulary.

    Rules run in order; the first one that fires wins. Anything that matches no
    rule becomes "Unmapped" and should be checked by hand in the audit table.
    """
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return "Unmapped"
    s = str(label).lower().replace("-", " ").replace("_", " ")

    cycling = _has(s, r"cycl", r"prolif", r"mki67", r"dividing", r"mitotic", r"g2 ?/? ?m")
    t_like = _has(s, r"\bt cell", r"\bt lymph", r"\bcd[48]\b", r"\bnkt?\b", r"natural killer")
    myeloid_like = _has(s, r"myeloid", r"macrophage", r"monocyte", r"dendritic", r"\bdcs?\b")
    pvl_like = _has(s, r"pericyte", r"perivascular", r"\bpvl", r"smooth muscle", r"mural")
    epi_like = _has(s, r"epithel", r"cancer", r"tumou?r", r"malignan", r"carcinoma",
                    r"neoplas", r"luminal", r"basal")

    # Endothelial and plasma cells first: their names are distinctive.
    if _has(s, r"lymphatic"):
        return "Lymphatic endothelial"
    if _has(s, r"endotheli"):
        return "Vascular endothelial"
    if _has(s, r"plasma ?(cell|blast)", r"plasmablast", r"antibody secreting"):
        return "Plasmablast"

    if cycling:
        if t_like:
            return "Cycling T"
        if myeloid_like:
            return "Cycling myeloid"
        if pvl_like:
            return "Cycling PVL"
        if epi_like:
            return "Cycling cancer"
        return "Cycling (unspecified)"

    # Lymphocytes. NKT before NK before T.
    if _has(s, r"\bnkt\b", r"nk t cell", r"natural killer t"):
        return "NKT"
    if _has(s, r"\bnk\b", r"natural killer"):
        return "NK"
    if _has(s, r"\bcd8", r"cytotoxic t"):
        return "CD8 T"
    if _has(s, r"\bcd4", r"helper t", r"\bt ?helper", r"\btregs?\b", r"regulatory t", r"\btfh\b"):
        return "CD4 T"
    if _has(s, r"\bt cell", r"\bt lymph", r"\bt cells?\b"):
        return "T (unspecified)"

    if _has(s, r"memory b"):
        return "Memory B"
    if _has(s, r"na[iï]ve b"):
        return "Naive B"
    if _has(s, r"\bb cell", r"\bb lymph"):
        return "B (unspecified)"

    # Myeloid
    if _has(s, r"macrophage", r"\btams?\b"):
        return "Macrophage"
    if _has(s, r"monocyte"):
        return "Monocyte"
    if _has(s, r"dendritic", r"\bdcs?\b", r"\bpdcs?\b", r"\bcdc[12]?\b"):
        return "DC"
    if _has(s, r"myeloid", r"mononuclear phagocyte"):
        return "Myeloid (unspecified)"

    # Mesenchymal
    if _has(s, r"\bicaf", r"inflammatory (cancer associated )?fibro", r"inflammatory caf"):
        return "iCAF"
    if _has(s, r"\bmycaf", r"myofibroblast", r"myofibroblastic"):
        return "myCAF"
    if pvl_like:
        return "PVL"
    if _has(s, r"fibroblast", r"\bcafs?\b", r"stromal"):
        return "Fibroblast (unspecified)"
    if _has(s, r"mesenchym"):
        return "Mesenchymal (unspecified)"

    # Epithelial. Cancer before normal subtypes, so "basal-like tumor cells"
    # counts as cancer and not myoepithelial.
    if _has(s, r"cancer", r"tumou?r", r"malignan", r"carcinoma", r"neoplas"):
        return "Cancer epithelial"
    if _has(s, r"myoepithel", r"basal epithel", r"basal cell"):
        return "Myoepithelial"
    if _has(s, r"luminal progenitor"):
        return "Luminal progenitor"
    if _has(s, r"mature luminal", r"hormone sensing", r"luminal hs", r"lumhr"):
        return "Mature luminal"
    if _has(s, r"luminal"):
        return "Luminal (unspecified)"
    if _has(s, r"epithel"):
        return "Epithelial (unspecified)"

    return "Unmapped"


def harmonize(label, level: str) -> str:
    minor = harmonize_minor(label)
    return minor if level == "minor" else LINEAGE[minor]


# --------------------------------------------------------------------------
# 3. Scoring
# --------------------------------------------------------------------------
def agreement(reference: str, tool: str, level: str) -> str:
    """'match', 'partial' or 'mismatch' for one cluster.

    minor level: partial = right lineage, wrong or unspecified subtype.
    major level: partial = CAF vs PVL (both 'Mesenchymal cells' in Fig. 1a).
    """
    if reference == tool:
        return "match"
    if level == "minor":
        if LINEAGE.get(reference) == LINEAGE.get(tool) and LINEAGE.get(tool) != "Unmapped":
            return "partial"
        return "mismatch"
    return "partial" if (reference, tool) in MAJOR_PARTIAL else "mismatch"


def cluster_reference(clusters: pd.Series, ref: pd.Series) -> pd.DataFrame:
    """Majority paper label per cluster, its purity, and cluster size."""
    tab = pd.crosstab(clusters, ref)
    out = pd.DataFrame({
        "n_cells": tab.sum(axis=1),
        "reference": tab.idxmax(axis=1),
        "purity": (tab.max(axis=1) / tab.sum(axis=1)).round(3),
    })
    out.index = out.index.astype(str)
    order = sorted(out.index, key=lambda c: (0, int(c)) if c.isdigit() else (1, c))
    return out.loc[order]


def score_tools(clusters: pd.Series, ref_cells: pd.Series, tool_cluster_labels: dict,
                level: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score each tool against the paper.

    clusters            per-cell cluster IDs
    ref_cells           per-cell paper labels at this level
    tool_cluster_labels {tool_name: {cluster_id: harmonized label}}

    Returns (per_cluster table, summary table). The summary includes a ceiling:
    the cell-level agreement a perfect tool would get, given cluster purity.
    """
    clusters = clusters.astype(str)
    per_cluster = cluster_reference(clusters, ref_cells)

    summary = []
    oracle = clusters.map(per_cluster["reference"])
    ceiling = (oracle.values == ref_cells.values).mean()
    for tool, mapping in tool_cluster_labels.items():
        mapping = {str(k): v for k, v in mapping.items()}
        per_cluster[tool] = per_cluster.index.map(mapping)
        per_cluster[f"{tool}_agreement"] = [
            agreement(r, t, level) for r, t in zip(per_cluster["reference"], per_cluster[tool])
        ]
        cell_tool = clusters.map(mapping).astype(str)
        exact = (cell_tool.values == ref_cells.values).mean()
        lenient_map = dict(zip(per_cluster.index, per_cluster[f"{tool}_agreement"] != "mismatch"))
        summary.append({
            "tool": tool,
            "clusters_matched": f"{(per_cluster[f'{tool}_agreement'] == 'match').sum()} / {len(per_cluster)}",
            "cell_agreement_exact_%": round(100 * exact, 1),
            "cluster_agreement_lenient_%_cells": round(100 * clusters.map(lenient_map).mean(), 1),
            "cohens_kappa": round(cohen_kappa_score(ref_cells.values, cell_tool.values), 3),
            "ceiling_%": round(100 * ceiling, 1),
            "share_of_ceiling_%": round(100 * exact / ceiling, 1),
        })
    return per_cluster, pd.DataFrame(summary)
