#!/bin/bash
# Usage: bash scripts/download_dataset.sh [OUTPUT_DIR]
set -e

OUT=${1:-data/COCA}

huggingface-cli download relacsdataset/COCA --repo-type dataset --local-dir "${OUT}"

mkdir -p "${OUT}/train" "${OUT}/test"
for archive in "${OUT}"/archives/train_tars/*.tar.xz; do
    echo "Extracting ${archive}"
    tar -xJf "${archive}" -C "${OUT}/train"
done
tar -xJf "${OUT}/archives/test_tars/test.tar.xz" -C "${OUT}/test"
