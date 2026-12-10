"""Figure: CyteType and CASSIA cancer vs normal calls against Wu et al. (inferCNV) labels."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load cluster assignments and Wu et al. labels; keep only epithelial cells
a = pd.read_csv("results/tables/cluster_assignments_major.csv.gz", index_col=0)
m = pd.read_csv("data/Wu_etal_2021_BRCA_scRNASeq/metadata.csv", index_col=0)
clust = [c for c in a.columns if "leiden" in c][0]
d = a.join(m["celltype_major"], how="inner")
d = d[d["celltype_major"].isin(["Cancer Epithelial", "Normal Epithelial"])].copy()
d[clust] = d[clust].astype(int)
d = d[d[clust].isin([3, 5, 6, 11, 12])].copy()
d["cancer"] = d["celltype_major"] == "Cancer Epithelial"

EPI = [3, 5, 6, 11, 12]
NAMES = {3: "Cycling", 5: "Luminal", 6: "Myoepithelial", 11: "GABRP-high", 12: "CITED1+"}
# Each tool's call per cluster, from its raw label (1 = malignant, 0 = normal)
calls = {"CyteType": {3: 1, 5: 0, 6: 0, 11: 0, 12: 0},
         "CASSIA":   {3: 1, 5: 0, 6: 0, 11: 1, 12: 1}}
COLORS = {"CyteType": "#4C72B0", "CASSIA": "#55A868"}

pct = d.groupby(clust)["cancer"].mean().reindex(EPI) * 100
n = d.groupby(clust).size().reindex(EPI)
n_cancer = int(d["cancer"].sum())
scores = {}
for t, c in calls.items():
    pred = d[clust].map(c).astype(bool)
    scores[t] = [(pred == d["cancer"]).mean() * 100,
                 (pred & d["cancer"]).sum() / n_cancer * 100]

fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 6),
                               gridspec_kw={"width_ratios": [1.5, 1]})

# Panel A: cluster composition with each tool's call
x = np.arange(len(EPI))
axA.bar(x, pct.values, color="#c0392b", label="Cancer (Wu et al., inferCNV)")
axA.bar(x, 100 - pct.values, bottom=pct.values, color="#7fb3d5", label="Normal")
for i, c in enumerate(EPI):
    inside = pct[c] > 10
    axA.text(i, pct[c] / 2 if inside else pct[c] + 2, f"{pct[c]:.0f}%",
             ha="center", color="white" if inside else "black", fontweight="bold")
labels = []
for c in EPI:
    truth = pct[c] > 50
    marks = "\n".join(
        f"{t}: {'M' if calls[t][c] else 'N'} {'(correct)' if bool(calls[t][c]) == truth else '(wrong)'}"
        for t in calls)
    labels.append(f"Cluster {c}: {NAMES[c]}\n({n[c]:,} cells)\n{marks}")
axA.set_xticks(x)
axA.set_xticklabels(labels, fontsize=9)
axA.set_ylim(0, 100)
axA.set_ylabel("% of epithelial cells in cluster")
axA.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False)
axA.set_title("A. Cancer content per cluster and each tool's call (M = malignant, N = normal)",
              loc="left", fontweight="bold", pad=30)

# Panel B: overall performance
metrics = ["Epithelial cells correctly\ncalled cancer vs normal",
           f"Cancer cells detected\n(of {n_cancer:,})"]
xb = np.arange(len(metrics))
w = 0.35
for i, t in enumerate(calls):
    bars = axB.bar(xb + (i - 0.5) * w, scores[t], w, color=COLORS[t], label=t)
    for b, v in zip(bars, scores[t]):
        axB.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=10)
axB.set_xticks(xb)
axB.set_xticklabels(metrics)
axB.set_ylim(0, 100)
axB.set_ylabel(f"% of {len(d):,} epithelial cells")
axB.legend(loc="upper right")
axB.set_title("B. Cancer vs normal performance", loc="left", fontweight="bold", pad=30)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"results/figures/llm_malignancy_major.{ext}", dpi=200, bbox_inches="tight")
print(pct.round(1))
print({t: [round(v, 1) for v in s] for t, s in scores.items()})
