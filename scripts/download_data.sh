#!/usr/bin/env bash
# Download the Wu et al. 2021 scRNA-seq release from GEO into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
FILE="GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
URL="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/${FILE}"
mkdir -p data
if [ -f "data/${FILE}" ]; then
  echo "data/${FILE} already exists"
  exit 0
fi
echo "Downloading ${URL}"
curl -L --fail -o "data/${FILE}" "${URL}"
echo "Saved to data/${FILE}"
