"""Build data/processed/wu2021_umap.h5ad with the same steps and settings as notebook 01,
using less memory, and print memory use after every step.

Runs only what notebook 02 needs: load -> QC -> Fig. 1a groups -> normalize/log ->
Seurat v3 HVGs -> scale + PCA -> Harmony (PCs 1-20, theta=2) -> neighbors -> UMAP -> save.
Skips notebook 01's theta sweep and Fig. 1b-f plotting, which don't change the saved object.

Memory savings that don't change any values:
  * starts from data/processed/counts_raw.h5ad (made by scripts/load_counts_lowmem.py)
  * layers["log"] shares the same matrix as X (the notebook stores two identical copies)
  * scaling/PCA uses a copy of the HVG columns of X only, not every layer

Usage (from the repo root):  python scripts/build_object_lowmem.py
"""
import faulthandler
import gc
import os
import sys
import time

faulthandler.enable()          # prints a traceback if the process crashes hard

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import harmonypy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
COUNTS_H5AD = os.path.join(PROCESSED, "counts_raw.h5ad")
OUT = os.path.join(PROCESSED, "wu2021_umap.h5ad")
SEED = 0
N_PCS_UMAP = 20
T0 = time.time()


def mem(step):
    rss = avail = "?"
    try:
        with open("/proc/self/status") as f:
            rss = next(l.split()[1] for l in f if l.startswith("VmRSS")) 
            rss = f"{int(rss) / 1e6:.1f} GB"
        with open("/proc/meminfo") as f:
            avail = next(l.split()[1] for l in f if l.startswith("MemAvailable"))
            avail = f"{int(avail) / 1e6:.1f} GB"
    except Exception:
        pass
    print(f"[{(time.time() - T0) / 60:5.1f} min] {step:<45s} process {rss:>8s} | free {avail:>8s}", flush=True)


if not os.path.exists(COUNTS_H5AD):
    sys.exit("Run python scripts/load_counts_lowmem.py first.")

# ---- load (same as notebook 01's counts_raw.h5ad branch) ----
adata = ad.read_h5ad(COUNTS_H5AD)
for col in adata.obs.columns:
    if isinstance(adata.obs[col].dtype, pd.CategoricalDtype):
        adata.obs[col] = adata.obs[col].astype(str)
adata.var_names_make_unique()
mem(f"loaded {adata.n_obs} cells x {adata.n_vars} genes")

# ---- QC (notebook 01 cell 2) ----
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, log1p=False)
n_before = adata.n_obs
keep = ((adata.obs["n_genes_by_counts"] > 200) & (adata.obs["total_counts"] > 250)
        & (adata.obs["pct_counts_mt"] < 20)).values
if not keep.all():
    adata = adata[keep].copy()
print(f"QC removed {n_before - adata.n_obs} cells; {adata.n_obs} remain")
sc.pp.filter_genes(adata, min_cells=3)
print(adata.n_vars, "genes kept")
gc.collect(); mem("QC + gene filter")

# ---- Fig. 1a groups (notebook 01 cell 3) ----
MAJOR_TO_FIG = {
    "T-cells": "T cells", "B-cells": "B cells", "Plasmablasts": "Plasmablasts", "Myeloid": "Myeloid cells",
    "Cancer Epithelial": "Epithelial cells", "Normal Epithelial": "Epithelial cells",
    "CAFs": "Mesenchymal cells", "PVL": "Mesenchymal cells", "Endothelial": "Endothelial cells",
}
TYPE_ORDER = ["T cells", "B cells", "Plasmablasts", "Myeloid cells",
              "Epithelial cells", "Cycling cells", "Mesenchymal cells", "Endothelial cells"]
TYPE_COLORS = {
    "T cells": "#56B4E9", "B cells": "#F0E442", "Plasmablasts": "#999999", "Myeloid cells": "#009E73",
    "Epithelial cells": "#E69F00", "Cycling cells": "#0072B2", "Mesenchymal cells": "#D55E00",
    "Endothelial cells": "#CC79A7",
}
fig_type = adata.obs["celltype_major"].map(MAJOR_TO_FIG)
fig_type[adata.obs["celltype_minor"].astype(str).str.contains("Cycling", case=False)] = "Cycling cells"
adata.obs["fig1_type"] = pd.Categorical(fig_type, categories=TYPE_ORDER)
adata.uns["fig1_type_colors"] = [TYPE_COLORS[t] for t in TYPE_ORDER]

# ---- normalize, HVGs (notebook 01 cell 4) ----
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.layers["log"] = adata.X          # same values as the notebook's .copy(); no second copy in memory
gc.collect(); mem("normalize + log1p")

for span in (0.3, 0.5, 0.8):
    try:
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=2000,
                                    layer="counts", batch_key="orig.ident", span=span)
        HVG_SPAN = span
        print(f"HVG selection used span={span}")
        break
    except ValueError as e:
        print(f"span={span} failed ({e}); widening")
gc.collect(); mem("highly variable genes")

# The raw counts are only needed for gene selection. Set them aside during PCA, Harmony and UMAP
# (saves ~1.4 GB) and reload the identical values from counts_raw.h5ad just before saving.
del adata.layers["counts"]
gc.collect(); mem("set raw counts aside")

hvg = ad.AnnData(X=adata.X[:, adata.var["highly_variable"].values].copy(),
                 obs=pd.DataFrame(index=adata.obs_names),
                 var=adata.var.loc[adata.var["highly_variable"]].copy())
sc.pp.scale(hvg, max_value=10)
mem("scaled HVG matrix")
sc.tl.pca(hvg, n_comps=100, svd_solver="arpack", random_state=SEED)
adata.obsm["X_pca"] = hvg.obsm["X_pca"]
adata.uns["pca"] = hvg.uns["pca"]
del hvg; gc.collect(); mem("PCA (100 PCs)")

# ---- Harmony + neighbors + UMAP (notebook 01 cell 5) ----
adata.obsm["X_pca20"] = adata.obsm["X_pca"][:, :N_PCS_UMAP]
ho = harmonypy.run_harmony(adata.obsm["X_pca20"].astype(np.float64), adata.obs, "orig.ident", theta=2.0,
                           max_iter_harmony=20, random_state=SEED)
Z = np.asarray(ho.Z_corr)
adata.obsm["X_pca20_harmony"] = Z if Z.shape[0] == adata.n_obs else Z.T
del ho, Z; gc.collect(); mem("Harmony")

sc.pp.neighbors(adata, use_rep="X_pca20_harmony", n_neighbors=30, metric="cosine", random_state=SEED)
mem("neighbors")
sc.tl.umap(adata, min_dist=0.3, random_state=42)
mem("UMAP")

raw = ad.read_h5ad(COUNTS_H5AD)
raw.var_names_make_unique()
adata.layers["counts"] = raw[adata.obs_names, adata.var_names].X.copy()
del raw; gc.collect(); mem("raw counts restored")

adata.write_h5ad(OUT)
mem("saved")
print(f"Saved {OUT}  (HVG span={HVG_SPAN})")
