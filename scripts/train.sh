#!/bin/bash
# Usage: bash scripts/train.sh [DATA_DIR] [SAVE_DIR]
set -e

DATA_DIR=${1:-data/COCA}
SAVE_DIR=${2:-checkpoints}
NUM_GPUS=$(python -c "import torch; print(max(torch.cuda.device_count(), 1))")

torchrun --standalone --nproc_per_node=${NUM_GPUS} train.py \
    --train_annotation "${DATA_DIR}/train.json" \
    --video_dir "${DATA_DIR}/train" \
    --save_dir "${SAVE_DIR}" \
    --num_frames 16 \
    --sampling segments \
    --epochs 50 \
    --batch_size 8 \
    --lr 1e-4
