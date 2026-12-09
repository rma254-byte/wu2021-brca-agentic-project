# Reproducing Wu et al. 2021 (breast cancer atlas) and benchmarking LLM cell-type annotation

This repository does two things with the public single-cell data from

> Wu, S.Z., Al-Eryani, G., Roden, D.L. *et al.* A single-cell and spatially resolved atlas of human breast cancers. *Nature Genetics* **53**, 1334-1347 (2021). https://doi.org/10.1038/s41588-021-00911-1

1. **Reproduces Fig. 1a-f** in Python: the integrated all-cell UMAP, canonical marker expression, tumor-level cell-type proportions, and epithelial-only UMAPs colored by patient, subtype, and the available GEO epithelial annotation.
2. **Benchmarks two LLM annotation tools, CyteType and CASSIA,** against the authors' cell-type labels, which serve as the expert reference.

## Repository layout

```
.
├── data/
│   └── README.md                  where to put the GEO download (data itself is gitignored)
├── notebooks/
│   ├── 01_reproduce_fig1ab.ipynb               processing, integration, Fig. 1a-f, checks
│   └── 02_llm_annotation_cytetype_cassia.ipynb clustering, CyteType, CASSIA, scoring
├── results/
│   ├── figures/                   PNG + PDF of every figure
│   └── tables/                    CSV of every table, including cached LLM outputs
├── scripts/
│   ├── download_data.sh           fetches the GEO file
│   ├── sweep_harmony.py           compares Harmony, graph, and UMAP parameters
│   ├── paper_like_harmony_umap.py  tests paper-like integration/UMAP dimensions
│   └── analyze_epithelial_mesenchymal_bridge.py  inspects interface cells and markers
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

Notebook 01 needs roughly 16 GB of RAM and takes 10 to 30 minutes. Notebook 02 uses the CyteType and CASSIA APIs; see [API setup](#api-setup-for-notebook-02) below before running it.

## Part 1: Fig. 1a-f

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
- **Fig. 1c patient order.** Patient IDs follow the published Figure 1(c) sequence from left to right within each subtype panel.
- **Fig. 1d-f epithelial subset.** The epithelial-only UMAP is recomputed from uncorrected PCA dimensions 1-20 using cells from tumors with at least 200 epithelial cells (17 tumors, 22,740 cells in the public GEO release). Harmony is not applied so tumor-specific structure remains visible. GEO supplies Cancer Epithelial and Normal Epithelial labels, but not the paper's inferCNV `unassigned` class; Fig. 1f is therefore an explicitly labeled proxy, not an exact inferCNV reproduction.

### Results

- All eight lineages in Fig. 1a form distinct populations, and each of the eight Fig. 1b markers (*EPCAM*, *MKI67*, *CD3D*, *CD68*, *MS4A1*, *JCHAIN*, *PECAM1*, *PDGFRB*) is confined to its expected population.
- Immune and stromal cells mixed across all 26 tumors after integration; cancer epithelial cells kept patient-specific structure, consistent with paper Fig. 1d.
- **Fig. 1d-f.** The epithelial-only panels share a UMAP recomputed on the uncorrected PCA embedding: panel d is colored by patient, panel e by clinical subtype, and panel f by the available Cancer Epithelial / Normal Epithelial GEO labels. The GEO subset meeting the paper's 200-cell threshold contains 17 tumors and 22,740 epithelial cells; the source metadata has no inferCNV `unassigned` class.
- Harmony converged in 13 iterations.
- **Paper-shaped Python dimension comparison.** Run `python scripts/paper_like_harmony_umap.py` to compare the current Harmony 20 / graph 20 baseline with Harmony 30 followed by a graph and UMAP on corrected dimensions 1-20 (matching the paper's 30 integration / 20 UMAP dimensions), plus a 30 / 30 sensitivity comparison. The first-20 graph after 30D Harmony had a 1.28% epithelial-mesenchymal directed edge fraction, versus 1.48% at baseline; the endothelial-to-mesenchymal kNN edge fraction was effectively unchanged (0.139% vs 0.137%). The 30 / 30 graph further reduced epithelial-mesenchymal edges to 0.94%. The plots do not show a clearly stronger bridge in the paper-shaped condition. Mean tumor-neighbor mixing was 70.6% for 30 / 20 versus 70.1% at baseline, and 67.3% for 30 / 30.
  - This is a dimension-matched Harmony approximation, **not** a reproduction of Seurat CCA. It holds the current preprocessing and public GEO cell set fixed; UMAP coordinates themselves are independently optimized and should not be compared point-for-point. The comparison figure is `results/figures/paper_like_harmony_umap_comparison.png` / `.pdf`, and graph metrics are in `results/tables/paper_like_harmony_umap_metrics.csv`.
- **Python-only Harmony parameter sweep.** The current baseline already used Harmony's default `theta=2`; it is now specified explicitly. The staged, one-factor-at-a-time sweep varies `theta` (0.5, 1, 2, 4), `sigma` (0.1, 0.2), fixed `lamb` (0.5, 1, 2 versus automatic), PCs (20 and 30), graph neighbors (15, 30, 50, 100), and UMAP `min_dist` / `spread`. It is exploratory, not a factorial search; interactions and random seeds were not tested. Run `python scripts/sweep_harmony.py` for 20 PCs and `python scripts/sweep_harmony.py --pc-count 30` for 30 PCs.
  - At 30 neighbors, the directed epithelial-mesenchymal kNN edge fraction was 1.48% for the baseline (`PC20`, `theta=2`, `sigma=0.1`, automatic `lamb`), 2.43% for fixed `lamb=0.5`, and 0.94% with 30 PCs.
  - The endothelial-to-mesenchymal kNN edge fraction stayed near 0.14% across these settings (about 0.13–0.15%). Neither fixed `lamb` nor UMAP layout settings produced a clear increase in this graph connectivity.
  - Increasing `n_neighbors` from 15 to 100 modestly raised epithelial-mesenchymal edge fraction (1.33% to 1.70% at baseline), while endothelial-to-mesenchymal kNN connectivity remained around 0.13–0.14%. Larger neighborhoods also increase cross-tumor mixing, so that increase alone is not evidence of a biological continuum.
  - Repeating the integration sweep with 30 PCs reduced epithelial-mesenchymal edges in every matched setting: from 1.48% to 0.94% at baseline and from 2.43% to 1.13% at `lamb=0.5`. Endothelial-to-mesenchymal kNN edges remained essentially unchanged (about 0.13–0.15%). Mean tumor mixing was also lower with 30 PCs, by roughly 2–3 percentage points.

  These edge fractions are properties of the directed kNN graph, not UMAP coordinates. UMAP `min_dist` and `spread` alter the displayed layout, not the underlying neighbor graph. The PC20 and PC30 parameter tables, direct comparison, and layout comparisons are in `results/tables/harmony_parameter_sweep.csv`, `results/tables/harmony_parameter_sweep_pc30.csv`, `results/tables/harmony_pc20_pc30_comparison.csv`, `results/tables/harmony_neighbors_sweep.csv`, `results/tables/harmony_neighbors_sweep_pc30.csv`, `results/tables/harmony_umap_layout_sweep.csv`, and `results/figures/harmony_umap_layout_sweep.png` / `harmony_umap_layout_sweep_pc30.png`. The earlier theta-only outputs are exploratory; their `theta=0` entry is a no-Harmony PCA control, not a Harmony run with `theta=0`.
- **Interface-cell follow-up.** `python scripts/analyze_epithelial_mesenchymal_bridge.py` compares the baseline graph with PC20 / `lambda=0.5`, lists cross-group neighbor edges, summarizes interface cells by tumor, and scores epithelial, EMT-associated, and stromal marker programs.
  - Most directed epithelial-mesenchymal edges join cells from **different tumors**: 98.3% at baseline and 98.7% with `lambda=0.5`. These are expression-space neighbors after integration, not evidence that the cells are physically adjacent within a tumor.
  - Epithelial interface endpoints occurred in 17 of the 22 tumors containing epithelial cells, but were concentrated: about 69% came from CID4471 and CID4513. With `lambda=0.5`, 59% of epithelial endpoints were author-labeled *Myoepithelial* and 31% *Cancer Basal SC*.
  - Within the pooled epithelial group, interface endpoints had lower epithelial-marker scores and higher EMT-associated / stromal scores than other epithelial cells. But mesenchymal endpoints showed no corresponding increase in epithelial or EMT scores. This is an asymmetric signal, not clear evidence of a reciprocal epithelial-to-mesenchymal continuum; subtype composition, especially myoepithelial cells, may explain much of the apparent bridge.

  Tables include `bridge_edge_summary.csv`, `bridge_by_tumor.csv`, `bridge_interface_cells.csv`, `bridge_marker_correlations.csv`, and `bridge_marker_score_summary.csv`; plots are `bridge_marker_scores.png` and `bridge_interface_by_tumor.png`.
- **Epithelial–mesenchymal marker follow-up.** `python scripts/analyze_epithelial_mesenchymal_transition.py` compares the default graph with PC20 / `lambda=0.5` and `lambda=0.25`, using a 30-neighbor cosine graph and UMAP `min_dist=0.3` (`random_state=42`) for the fixed-lambda runs. Interface epithelial cells are those with at least one mesenchymal neighbor.
  - Marker scores are the mean of per-gene z-scores from log-normalized expression across all cells. The epithelial identity panel is *EPCAM, KRT7, KRT8, KRT18, KRT19,* and *CDH1*; the mesenchymal ECM panel is *COL1A1, COL1A2, DCN, LUM, PDGFRA,* and *FAP*; the contractile/PVL panel is *ACTA2, TAGLN,* and *PDGFRB*; the EMT-associated marker panel is *VIM* and *FN1*; the EMT transcription-regulator panel is *SNAI1, ZEB1,* and *TWIST1*. These exploratory panels are not a validated EMT signature or trajectory.
  - Of 23,485 epithelial cells, 778 had a mesenchymal neighbor at baseline, 1,180 with `lambda=0.5`, and 1,194 with `lambda=0.25` (3.31%, 5.02%, and 5.08%). The directed epithelial-to-mesenchymal edge fraction was 1.113%, 1.954%, and 1.940%, respectively.
  - Interface epithelial cells had lower epithelial identity scores and higher mesenchymal / EMT-associated scores in all settings. Mean interface-minus-other-epithelial score differences for default / `lambda=0.5` / `lambda=0.25` were −1.23 / −1.09 / −1.09 for epithelial identity, +0.66 / +0.47 / +0.46 for ECM, +1.48 / +1.70 / +1.73 for contractile markers, +1.48 / +1.20 / +1.19 for EMT-associated markers, and +0.20 / +0.16 / +0.16 for EMT regulators. The two fixed-lambda settings are similar; these interface associations do not demonstrate a cell-state trajectory or fate change.
  - This is a descriptive graph-interface analysis, not trajectory or fate-mapping evidence for EMT. Tables are `epithelial_mesenchymal_marker_summary.csv`, `epithelial_mesenchymal_by_tumor.csv`, and `epithelial_interface_cells.csv`; plots are `epithelial_mesenchymal_marker_scores.png` / `.pdf` and `epithelial_mesenchymal_umap_comparison.png` / `.pdf`.
- **Where Harmony and CCA differ:**
  - Harmony split the *Mesenchymal* group into two islands: one 99.3% CAFs (6,367 of 6,410 cells), the other 96.3% PVL (5,330 of 5,536).
  - Harmony placed cycling cells beside their own lineage instead of in one proliferative cluster. By lineage the cycling cells are 72% cancer (5,359), 21% T cell (1,528), 6% myeloid (463) and under 1% PVL (50).

  Neither difference mislabels any cell. CCA weighted the shared proliferation program more heavily; Harmony kept lineage identity.

Figures: `results/figures/fig1a_umap_celltypes`, `fig1b_marker_umaps`, `fig1c_tumor_compositions`, `fig1d_epithelial_by_patient`, `fig1e_epithelial_by_subtype`, `fig1f_epithelial_by_annotation`, `integration_check`. Tables: `results/tables/fig1c_tumor_compositions.csv`, `mesenchymal_island_purity.csv`, `cycling_cells_by_lineage.csv`, `run_summary.csv`.

## Part 2: CyteType and CASSIA vs the paper

### Design

1. **Clusters.** Leiden on the integrated neighbor graph from notebook 01. The resolution is chosen from a sweep (cluster count near the number of reference classes, high purity) and fixed **before** either tool runs.
2. **Markers.** Wilcoxon rank-sum DGE per cluster on log-normalized expression; top 50 genes per cluster.
3. **Annotation.** Both tools get the same neutral study description. CyteType receives a blinded AnnData containing only expression, cluster IDs, UMAP and DGE results; every metadata column (author labels, subtype, patient) is removed. CASSIA receives the marker table only.
4. **Caching.** Each tool's output is saved to `results/tables/{tool}_{level}.csv`. Reruns load the cache instead of calling the API.
5. **Harmonization.** Free-text labels are mapped to a shared vocabulary by ordered keyword rules in `src/annotation_utils.py`. The full mapping is saved to `results/tables/label_audit_{level}.csv` for manual review.
6. **Reference.** Each cluster's reference is the majority author label among its cells. Its **purity** (share of cells carrying that label) sets the ceiling for any tool that labels whole clusters.

### API setup for notebook 02

Run notebook 02 from the `notebooks/` directory, after notebook 01. The first run calls the annotation services; successful results are cached in `results/tables/cytetype_{level}.csv` and `cassia_{level}.csv`. Later runs load those files instead of calling the APIs. The notebook prompts for each key if its environment variable is not set.

#### CyteType

1. Sign in at [cytetype.nygen.io/login](https://cytetype.nygen.io/login) with an institutional email address and verify with the emailed code.
2. In the dashboard, choose **Personal → API keys → Create API key**. Copy the key when it is displayed; it is only shown once.
3. Paste it at the notebook's `CyteType API key` prompt, or set `CYTETYPE_API_KEY` in your environment before starting Jupyter.

The notebook passes this key directly to CyteType; it does not automatically use a key saved with `cytetype setup`. CyteType offers academic/non-commercial use within its [usage limits](https://docs.nygen.io/CyteType/platform/limits/); commercial use requires a license. See the [CyteType sign-in and API key guide](https://docs.nygen.io/CyteType/getting-started/sign-in/) for details.

#### CASSIA via OpenRouter

1. Create an account at [OpenRouter](https://openrouter.ai/).
2. Open [Settings → Keys](https://openrouter.ai/settings/keys) and create an API key.
3. Paste it at the notebook's `OpenRouter API key` prompt, or set `OPENROUTER_API_KEY` in your environment before starting Jupyter.

CASSIA does not issue a separate key for this workflow. The notebook sends requests through OpenRouter using the configured model (`anthropic/claude-sonnet-4.6`); check current model availability, pricing, and your OpenRouter usage limits before running. See the [CASSIA API setup guide](https://docs.cassia.bio/en/docs/r/setting-up-cassia/) and [OpenRouter quickstart](https://openrouter.ai/docs/quickstart).

Keep keys private; do not put them in the notebook or commit them. API calls may incur charges. CyteType receives a blinded AnnData with expression, cluster IDs, UMAP coordinates, and differential-expression results; paper labels, patient IDs, and subtype metadata are removed. CASSIA receives the cluster marker table and study context.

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

Outputs: `results/figures/llm_vs_paper_{level}`, separate `umap_paper_vs_{cytetype|cassia}_{level}` comparisons, and separate `top10_degs_{cytetype|cassia}_{level}` dot plots. Summary tables are saved to `results/tables/summary_scores_{level}.csv` and `per_cluster_scores_{level}.csv`.

## Software

Tested with Python 3.12, scanpy 1.10+, anndata 0.10+, harmonypy 0.0.10+. See `requirements.txt`.

## Citation

If you use this code, cite the original paper above, plus scanpy (Wolf et al. 2018), Harmony (Korsunsky et al. 2019), CyteType and CASSIA.
