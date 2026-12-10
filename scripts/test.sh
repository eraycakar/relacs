#!/bin/bash
# Usage: bash scripts/test.sh CHECKPOINT [DATA_DIR] [OUTPUT] [PROTOCOL]
# PROTOCOL: paper (default) or windows, see docs/EVALUATION.md
set -e

CHECKPOINT=${1:?"usage: bash scripts/test.sh CHECKPOINT [DATA_DIR] [OUTPUT] [PROTOCOL]"}
DATA_DIR=${2:-data/COCA}
OUTPUT=${3:-predictions.json}
PROTOCOL=${4:-paper}

python predict.py \
    --video_dir "${DATA_DIR}/test" \
    --checkpoint "${CHECKPOINT}" \
    --output "${OUTPUT}" \
    --num_frames 16 \
    --protocol "${PROTOCOL}"

python evaluate.py \
    --predictions "${OUTPUT}" \
    --annotations "${DATA_DIR}/test.json"
