"""Cells labeled normal by CyteType but malignant by CASSIA (clusters 11, 12), by patient."""
import os, glob
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TABLE_DIR, FIG_DIR = "results/tables", "results/figures"
a = pd.read_csv(os.path.join(TABLE_DIR, "cluster_assignments_major.csv.gz"), index_col=0)
clust = [c for c in a.columns if "leiden" in c][0]
a["patient"] = a.index.str.split("_").str[0]   # Wu barcodes start with the patient ID

# Optional: tumor subtype per patient from Wu et al. metadata, if present in the repo
subtype = {}
for f in glob.glob("**/metadata.csv", recursive=True):
    if ".git" in f:
        continue
    m = pd.read_csv(f, index_col=0)
    if {"orig.ident", "subtype"} <= set(m.columns):
        subtype = m.groupby("orig.ident")["subtype"].first().to_dict()
        print("Subtypes from:", f)
        break

# Count disputed cells per patient
sub = a[a[clust].isin([11, 12])]
t = pd.crosstab(sub["patient"], sub[clust]).reindex(columns=[11, 12], fill_value=0)
t.columns = ["cluster_11", "cluster_12"]
t["disputed_cells"] = t.sum(axis=1)
t["pct_of_patient_cells"] = (t["disputed_cells"]
                             / a["patient"].value_counts().reindex(t.index) * 100).round(1)
t["subtype"] = [subtype.get(p, "unknown") for p in t.index]
t = t.sort_values("disputed_cells")
t.to_csv(os.path.join(TABLE_DIR, "disputed_clusters_by_patient.csv"))

# Plot
colors = {"ER+": "#4C72B0", "HER2+": "#DD8452", "TNBC": "#C44E52", "unknown": "#999999"}
bar_colors = [colors.get(s, "#999999") for s in t["subtype"]]
labels = [f"{p} ({s})" if s != "unknown" else p for p, s in zip(t.index, t["subtype"])]
y = range(len(t))

fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True,
                               figsize=(13, max(4, 0.38 * len(t) + 1.5)))

ax1.barh(y, t["cluster_11"], color="#7A5195", label="Cluster 11 (GABRP-high)")
ax1.barh(y, t["cluster_12"], left=t["cluster_11"], color="#FFA600",
         label="Cluster 12 (CITED1-positive)")
for i, v in enumerate(t["disputed_cells"]):
    ax1.text(v, i, f" {v:,}", va="center", fontsize=8)
ax1.set_yticks(list(y))
ax1.set_yticklabels(labels, fontsize=8)
ax1.set_xlabel("Disputed cells (count)")
ax1.set_title("A. Disputed cells per patient", loc="left", fontweight="bold")
ax1.legend(loc="lower right", fontsize=8)

ax2.barh(y, t["pct_of_patient_cells"], color=bar_colors)
for i, v in enumerate(t["pct_of_patient_cells"]):
    ax2.text(v, i, f" {v:.1f}%", va="center", fontsize=8)
ax2.set_xlabel("% of patient's cells")
ax2.set_title("B. Share of each patient's sample", loc="left", fontweight="bold")
if subtype:
    ax2.legend(handles=[Patch(color=c, label=s) for s, c in colors.items()
                        if s in set(t["subtype"])], title="Tumor subtype",
               loc="lower right", fontsize=8)

fig.suptitle("Cells labeled normal by CyteType but malignant by CASSIA, by patient "
             f"({int(t['disputed_cells'].sum()):,} cells, {len(t)} patients)", fontsize=12)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG_DIR, f"disputed_cells_by_patient.{ext}"),
                dpi=300, bbox_inches="tight")
print(t.sort_values("disputed_cells", ascending=False).to_string())
