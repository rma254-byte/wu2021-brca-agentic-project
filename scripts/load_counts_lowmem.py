"""Low-memory loader for the Wu et al. 2021 GEO count matrix.

Notebook 01 reads count_matrix_sparse.mtx with scipy.io.mmread, which holds the
whole file as 64-bit COO arrays, then makes a transposed CSR copy and a float32
copy. On a 16 GB Codespace that peak can exceed available memory.

This script streams the .mtx file in chunks into 32-bit arrays, builds the same
cells x genes float32 CSR matrix, attaches the same genes, barcodes and metadata,
and saves data/processed/counts_raw.h5ad. Notebook 01 loads that file when it
exists. The matrix is identical to the one the original code builds.

Usage (from the repo root):  python scripts/load_counts_lowmem.py
"""
import gc
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT = os.path.join(DATA_DIR, "processed", "counts_raw.h5ad")


def find_matrix_dir(root):
    for r, _, files in os.walk(root):
        if "count_matrix_sparse.mtx" in files:
            return r
    return None


def main():
    mtx_dir = find_matrix_dir(DATA_DIR)
    if mtx_dir is None:
        sys.exit("count_matrix_sparse.mtx not found under data/. Unpack the GEO tar.gz first "
                 "(or run notebook 01 once, which unpacks it).")
    mtx = os.path.join(mtx_dir, "count_matrix_sparse.mtx")

    # Header: comment lines start with %, then "n_genes n_cells nnz"
    with open(mtx) as f:
        n_skip = 0
        line = f.readline()
        while line.startswith("%"):
            n_skip += 1
            line = f.readline()
        n_genes, n_cells, nnz = map(int, line.split())
    n_skip += 1
    print(f"{n_genes} genes x {n_cells} cells, {nnz:,} non-zeros")

    rows = np.empty(nnz, dtype=np.int32)   # cell index (0-based)
    cols = np.empty(nnz, dtype=np.int32)   # gene index (0-based)
    vals = np.empty(nnz, dtype=np.float32)
    pos = 0
    reader = pd.read_csv(mtx, sep=r"\s+", skiprows=n_skip, header=None, names=["g", "c", "v"],
                         dtype={"g": np.int32, "c": np.int32, "v": np.float32},
                         chunksize=20_000_000, engine="c")
    for chunk in reader:
        n = len(chunk)
        cols[pos:pos + n] = chunk["g"].to_numpy() - 1
        rows[pos:pos + n] = chunk["c"].to_numpy() - 1
        vals[pos:pos + n] = chunk["v"].to_numpy()
        pos += n
        print(f"  read {pos:,} / {nnz:,}", flush=True)
        del chunk
    assert pos == nnz, f"expected {nnz} entries, read {pos}"

    counts = sparse.coo_matrix((vals, (rows, cols)), shape=(n_cells, n_genes)).tocsr()
    del rows, cols, vals
    gc.collect()
    counts.sum_duplicates()
    counts.sort_indices()

    genes = pd.read_csv(os.path.join(mtx_dir, "count_matrix_genes.tsv"), header=None, sep="\t")[0].values
    barcodes = pd.read_csv(os.path.join(mtx_dir, "count_matrix_barcodes.tsv"), header=None, sep="\t")[0].values
    meta = pd.read_csv(os.path.join(mtx_dir, "metadata.csv"), index_col=0)

    adata = ad.AnnData(X=counts, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=genes))
    adata.obs = adata.obs.join(meta)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    adata.write_h5ad(OUT)
    print(f"Saved {OUT}: {adata.n_obs} cells x {adata.n_vars} genes")


if __name__ == "__main__":
    main()
