#!/usr/bin/env bash
set -euo pipefail

# MTV-Large uses the same recipe as scripts/train_base.sh; only the defaults below differ.
# Paper setting: 100M samples x 32 epochs = 3.2B seen samples, global batch size 6144
# (WORLD_SIZE * GPUS * PER_DEVICE_BATCH_SIZE * GRAD_ACC = 6144).
export PRETRAINED_MODEL=${PRETRAINED_MODEL:-"google/siglip-large-patch16-256"}
export OUTPUT_DIR=${OUTPUT_DIR:-"./outputs/mtv-large-patch16-256"}
export JOB_NAME=${JOB_NAME:-"mtv-large-patch16-256"}
export PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-96}

exec bash "$(dirname "${BASH_SOURCE[0]}")/train_base.sh"
