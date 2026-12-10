"""LLM vs LLM comparison: CyteType vs CASSIA on Wu 2021 major clusters."""
import os, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TABLE_DIR, FIG_DIR = "results/tables", "results/figures"
df = pd.read_csv(os.path.join(TABLE_DIR, "label_audit_major.csv")).sort_values("leiden_major")

# Classify each epithelial call as malignant or normal from the tool's raw wording
MALIG_WORDS = ("malignan", "carcinoma", "cancer", "tumor cell")
def malignancy(raw, mapped):
    if mapped != "Epithelial":
        return "n/a"
    return "Malignant" if any(w in str(raw).lower() for w in MALIG_WORDS) else "Normal"

df["CyteType_malig"] = [malignancy(r, m) for r, m in zip(df.CyteType_raw, df.CyteType_mapped)]
df["CASSIA_malig"] = [malignancy(r, m) for r, m in zip(df.CASSIA_raw, df.CASSIA_mapped)]
df["coarse_agree"] = df.CyteType_mapped == df.CASSIA_mapped
df["malig_agree"] = df.CyteType_malig == df.CASSIA_malig
wrap = lambda s, w=40: "\n".join(textwrap.wrap(str(s), w))

fig = plt.figure(figsize=(20, 11))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 3.2], wspace=0.08)

# Panel A: coarse-label agreement heatmap, cells per CyteType x CASSIA category
cats = sorted(set(df.CyteType_mapped) | set(df.CASSIA_mapped))
mat = (pd.crosstab(df.CyteType_mapped, df.CASSIA_mapped, values=df.n_cells, aggfunc="sum")
         .reindex(index=cats, columns=cats).fillna(0))
axA = fig.add_subplot(gs[0])
axA.imshow(np.log10(mat.values + 1), cmap="Blues")
axA.set_xticks(range(len(cats)))
axA.set_xticklabels(cats, rotation=45, ha="right")
axA.set_yticks(range(len(cats)))
axA.set_yticklabels(cats)
for i in range(len(cats)):
    for j in range(len(cats)):
        v = int(mat.values[i, j])
        if v:
            axA.text(j, i, f"{v:,}", ha="center", va="center", fontsize=7,
                     color="white" if np.log10(v + 1) > 3.5 else "black")
axA.set_xlabel("CASSIA (mapped)")
axA.set_ylabel("CyteType (mapped)")
axA.set_title("A. Coarse-label agreement (cells)", loc="left", fontweight="bold")

# Panel B: per-cluster raw labels with malignancy calls
axB = fig.add_subplot(gs[1])
axB.axis("off")
cols = ["Cluster", "Cells", "Paper", "CyteType (raw)", "CASSIA (raw)",
        "Malignancy\n(CyteType / CASSIA)"]
rows = []
for _, r in df.iterrows():
    mal = "n/a" if r.CyteType_malig == "n/a" else f"{r.CyteType_malig} / {r.CASSIA_malig}"
    rows.append([int(r.leiden_major), f"{int(r.n_cells):,}", r.reference,
                 wrap(r.CyteType_raw), wrap(r.CASSIA_raw), mal])
tbl = axB.table(cellText=rows, colLabels=cols, loc="center", cellLoc="left", colLoc="left",
                colWidths=[0.06, 0.07, 0.10, 0.28, 0.32, 0.17])
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 3.0)
for (i, j), cell in tbl.get_celld().items():
    if i == 0:
        cell.set_facecolor("#dddddd")
        cell.set_text_props(fontweight="bold")
    elif not df.iloc[i - 1].malig_agree:
        cell.set_facecolor("#fde0dd")
axB.set_title("B. Per-cluster labels (shaded: tools disagree on normal vs malignant)",
              loc="left", fontweight="bold")

n_dis = int((~df.malig_agree).sum())
fig.suptitle(f"CyteType vs CASSIA, Wu et al. 2021 major clusters: "
             f"{int(df.coarse_agree.sum())}/{len(df)} agree on coarse type; "
             f"{n_dis} disagree on normal vs malignant", fontsize=13)

os.makedirs(FIG_DIR, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG_DIR, f"llm_vs_llm_major.{ext}"), dpi=300, bbox_inches="tight")
print(df[["leiden_major", "n_cells", "CyteType_malig", "CASSIA_malig"]].to_string(index=False))
