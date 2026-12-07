# Data

This folder holds the GEO download. Nothing here is committed except this file.

**Source:** GEO accession [GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078)

**File:** `GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz` (in the supplementary files at the bottom of the GEO page)

Either run `bash scripts/download_data.sh` from the repo root, or download the file by hand and put it here:

```
data/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz
```

Notebook 01 unpacks it on first run into `data/Wu_etal_2021_BRCA_scRNASeq/`:

| File | Contents |
|---|---|
| `count_matrix_sparse.mtx` | raw UMI counts, genes x cells |
| `count_matrix_genes.tsv` | gene symbols |
| `count_matrix_barcodes.tsv` | cell barcodes |
| `metadata.csv` | `orig.ident` (tumor), `subtype`, `celltype_major`, `celltype_minor`, `celltype_subset` |

Notebook 01 also writes `data/processed/wu2021_umap.h5ad`, which notebook 02 reads.
