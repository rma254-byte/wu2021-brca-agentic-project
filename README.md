# Reproducing Wu et al. 2021 (breast cancer atlas) and benchmarking LLM cell-type annotation

This repository does two things with the public single-cell data from

> Wu, S.Z., Al-Eryani, G., Roden, D.L. *et al.* A single-cell and spatially resolved atlas of human breast cancers. *Nature Genetics* **53**, 1334-1347 (2021). https://doi.org/10.1038/s41588-021-00911-1

1. **Reproduces Fig. 1a-c** (integrated UMAP of all cells, canonical marker expression, and tumor-level cell-type proportions) in Python, following the paper's Methods and the authors' own code.
2. **Benchmarks two LLM annotation tools, CyteType and CASSIA,** against the authors' cell-type labels, which serve as the expert reference.

## Repository layout

```
.
├── data/
│   └── README.md                  where to put the GEO download (data itself is gitignored)
├── notebooks/
│   ├── 01_reproduce_fig1ab.ipynb               processing, integration, Fig. 1a/1b, checks
│   └── 02_llm_annotation_cytetype_cassia.ipynb clustering, CyteType, CASSIA, scoring
├── results/
│   ├── figures/                   PNG + PDF of every figure
│   └── tables/                    CSV of every table, including cached LLM outputs
├── scripts/
│   └── download_data.sh           fetches the GEO file
├── src/
│   └── annotation_utils.py        label harmonization and scoring
└── requirements.txt
```

## Quick start

```bash
git clone <this repo>
cd wu2021-brca-reproduction
pip install -r requirements.txt
bash scripts/download_data.sh            # or download by hand, see data/README.md
jupyter lab                              # run notebooks/01 then notebooks/02 from the notebooks/ folder
```

Notebook 01 needs roughly 16 GB of RAM and takes 10 to 30 minutes. Notebook 02 needs a CyteType API key and an OpenRouter API key (for CASSIA). Both are read from the environment variables `CYTETYPE_API_KEY` and `OPENROUTER_API_KEY` if set, otherwise the notebook prompts for them. Keys are never written to disk.

## Part 1: Fig. 1a-c

### Pipeline

Parameters come from the paper's Methods and from the authors' repository ([Swarbricklab-code/BrCa_cell_atlas](https://github.com/Swarbricklab-code/BrCa_cell_atlas)): `seurat_data_integration/config/seurat_CCA_params_file.csv`, `seurat_CCA_HPC_processing.R` and `figures_code/overview_figures_metrics.R`.

| Step | Paper (Seurat v3, R) | This repo (scanpy, Python) |
|---|---|---|
| Cell QC | EmptyDrops, then genes > 200, UMIs > 250, mito < 20% | same cutoffs (GEO data is pre-filtered; removes 0 cells) |
| Gene filter | `CreateSeuratObject` default, min.cells = 3 | `filter_genes(min_cells=3)` |
| Normalization | LogNormalize, scale factor 10,000 | `normalize_total(1e4)` + `log1p` |
| Variable genes | vst, 2,000 per tumor | `flavor="seurat_v3"`, 2,000, `batch_key="orig.ident"` |
| Scaling, PCA | ScaleData, 100 PCs | clip at 10, 100 PCs |
| Integration | CCA anchors, dims 1:30 | **Harmony** on tumor ID, PCs 1-20 |
| UMAP | PCs 1-20 (`UMAPSIG20`), RunUMAP defaults | PCs 1-20, 30 neighbors, cosine, min_dist 0.3 |
| Cell labels | Garnett + canonical markers | authors' labels from GEO metadata |
| Colors | `temp_colour_pal_2` | same hex codes |

### Deviations from the paper

- **Integration method.** Scanpy has no CCA anchor integration, so Harmony replaces it. The UMAP layout therefore differs in position and shape. Cell-type identities and marker patterns do not.
- **Cell count.** The GEO release contains 100,064 cells from 26 tumors. The paper reports 130,246. The difference is in the public release, not in filtering.
- **Annotation.** Cell labels are the authors' own (GEO `celltype_major` / `celltype_minor`). The reproduction covers processing, integration and visualization, not the Garnett classification.
- **Fig. 1a groups.** The column the authors plotted (`celltype_major_fig`) is not in the GEO metadata. It is rebuilt as: cancer + normal epithelial to *Epithelial*, CAFs + PVL to *Mesenchymal*, and every `celltype_minor` containing "Cycling" to *Cycling*.

### Results

- All eight lineages in Fig. 1a form distinct populations, and each of the eight Fig. 1b markers (*EPCAM*, *MKI67*, *CD3D*, *CD68*, *MS4A1*, *JCHAIN*, *PECAM1*, *PDGFRB*) is confined to its expected population.
- Immune and stromal cells mixed across all 26 tumors after integration; cancer epithelial cells kept patient-specific structure, consistent with paper Fig. 1d.
- Harmony converged in 13 iterations.
- **Where Harmony and CCA differ:**
  - Harmony split the *Mesenchymal* group into two islands: one 99.3% CAFs (6,367 of 6,410 cells), the other 96.3% PVL (5,330 of 5,536).
  - Harmony placed cycling cells beside their own lineage instead of in one proliferative cluster. By lineage the cycling cells are 72% cancer (5,359), 21% T cell (1,528), 6% myeloid (463) and under 1% PVL (50).

  Neither difference mislabels any cell. CCA weighted the shared proliferation program more heavily; Harmony kept lineage identity.

Figures: `results/figures/fig1a_umap_celltypes`, `fig1b_marker_umaps`, `fig1c_tumor_compositions`, `integration_check`. Tables: `results/tables/fig1c_tumor_compositions.csv`, `mesenchymal_island_purity.csv`, `cycling_cells_by_lineage.csv`, `run_summary.csv`.

## Part 2: CyteType and CASSIA vs the paper

### Design

1. **Clusters.** Leiden on the integrated neighbor graph from notebook 01. The resolution is chosen from a sweep (cluster count near the number of reference classes, high purity) and fixed **before** either tool runs.
2. **Markers.** Wilcoxon rank-sum DGE per cluster on log-normalized expression; top 50 genes per cluster.
3. **Annotation.** Both tools get the same neutral study description. CyteType receives a blinded AnnData containing only expression, cluster IDs, UMAP and DGE results; every metadata column (author labels, subtype, patient) is removed. CASSIA receives the marker table only.
4. **Caching.** Each tool's output is saved to `results/tables/{tool}_{level}.csv`. Reruns load the cache instead of calling the API.
5. **Harmonization.** Free-text labels are mapped to a shared vocabulary by ordered keyword rules in `src/annotation_utils.py`. The full mapping is saved to `results/tables/label_audit_{level}.csv` for manual review.
6. **Reference.** Each cluster's reference is the majority author label among its cells. Its **purity** (share of cells carrying that label) sets the ceiling for any tool that labels whole clusters.

### Label levels

Set `LEVEL` at the top of notebook 02.

- **major** (8 classes): T/NK, B, Plasmablast, Myeloid, Epithelial, CAF, PVL, Endothelial. Cancer and normal epithelial are merged because marker genes cannot separate them (the paper used inferCNV). CAF vs PVL earns partial credit, since Fig. 1a groups them.
- **minor** (about 20 classes): for example CD4 T, CD8 T, NK, NKT, Memory B, Naive B, Macrophage, Monocyte, DC, iCAF, myCAF, Luminal progenitor, Mature luminal, Myoepithelial, Vascular vs Lymphatic endothelial, and a cycling class per lineage. The right lineage with the wrong or unspecified subtype earns partial credit.

Collapsed at minor level, because no marker list can recover them: the four SCSubtype cancer classes (signature classifier) become *Cancer epithelial*; PVL Immature/Differentiated and the three blood-endothelial states (pseudotime) become *PVL* and *Vascular endothelial*. The full mapping is `PAPER_MINOR_TO_SCORING` in `src/annotation_utils.py`.

### Metrics

| Metric | Meaning |
|---|---|
| clusters matched | clusters whose tool label equals the reference |
| cell agreement, exact | % of cells whose cluster's tool label equals that cell's own author label |
| cluster agreement, lenient | % of cells in clusters scored match or partial |
| Cohen's kappa | cell-level agreement corrected for chance |
| ceiling | cell agreement a perfect cluster-level tool would reach, given cluster purity |
| share of ceiling | exact agreement divided by ceiling |

Outputs: `results/figures/llm_vs_paper_{level}`, `umap_paper_vs_llm_{level}`, and `results/tables/summary_scores_{level}.csv`, `per_cluster_scores_{level}.csv`.

## Software

Tested with Python 3.12, scanpy 1.10+, anndata 0.10+, harmonypy 0.0.10+. See `requirements.txt`.

## Citation

If you use this code, cite the original paper above, plus scanpy (Wolf et al. 2018), Harmony (Korsunsky et al. 2019), CyteType and CASSIA.
