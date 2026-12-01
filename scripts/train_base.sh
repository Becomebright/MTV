#!/usr/bin/env bash
set -euo pipefail

# Distributed configuration (defaults to single-node 8-GPU training)
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-"29500"}
WORLD_SIZE=${WORLD_SIZE:-1}
RANK=${RANK:-0}
GPUS=${GPUS:-8}

# Model and data paths
PRETRAINED_MODEL=${PRETRAINED_MODEL:-"google/siglip-base-patch16-224"}
DATA_PATH=${DATA_PATH:-"data/datacomp"}
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs/mtv-base-patch16-224"}
JOB_NAME=${JOB_NAME:-"mtv-base-patch16-224"}

# Training schedule (paper setting: 100M samples x 32 epochs = 3.2B seen samples, global batch size 8192)
# Adjust PER_DEVICE_BATCH_SIZE and GRAD_ACC based on your node count (WORLD_SIZE * GPUS * PER_DEVICE_BATCH_SIZE * GRAD_ACC = 8192).
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-256}
GRAD_ACC=${GRAD_ACC:-1}
MAX_SAMPLES=${MAX_SAMPLES:-100000000}
MAX_SEEN_SAMPLES=${MAX_SEEN_SAMPLES:-3200000000}
MAX_STEPS=${MAX_STEPS:-$(( MAX_SEEN_SAMPLES / GPUS / WORLD_SIZE / PER_DEVICE_BATCH_SIZE / GRAD_ACC ))}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
SAVE_STEPS=${SAVE_STEPS:-10000}
DEPTH_SIZE=${DEPTH_SIZE:-518}
# Set to a checkpoint directory (e.g. ${OUTPUT_DIR}/checkpoint-10000) to continue an interrupted run
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

export TOKENIZERS_PARALLELISM=true

echo "Job: ${JOB_NAME} | Nodes: ${WORLD_SIZE} | GPUs/node: ${GPUS} | Max steps: ${MAX_STEPS}"

torchrun \
    --master_addr "${MASTER_ADDR}" \
    --master_port "${MASTER_PORT}" \
    --nnodes "${WORLD_SIZE}" \
    --nproc_per_node "${GPUS}" \
    --node_rank "${RANK}" \
    multitask_self.py \
    --pretrained_model "${PRETRAINED_MODEL}" \
    --data_path "${DATA_PATH}" \
    --depth_size "${DEPTH_SIZE}" \
    --from_scratch True \
    --train_vl True \
    --max_samples "${MAX_SAMPLES}" \
    --freeze_text False \
    --train_dinov2 True \
    --train_ibot True \
    --train_koleo True \
    --train_depth True \
    --train_cloc True \
    --optim adamw_torch \
    --bf16 True \
    --weight_decay 0.0 \
    --adam_beta2 0.98 \
    --learning_rate 5e-4 \
    --max_grad_norm 1.0 \
    --max_steps "${MAX_STEPS}" \
    --warmup_steps "${WARMUP_STEPS}" \
    --lr_scheduler_type constant \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --dataloader_num_workers 8 \
    --gradient_accumulation_steps "${GRAD_ACC}" \
    --ddp_find_unused_parameters False \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps "${SAVE_STEPS}" \
    --logging_steps 10 \
    --output_dir "${OUTPUT_DIR}" \
    --report_to tensorboard \
    --run_name "${JOB_NAME}" \
    ${RESUME_FROM_CHECKPOINT:+--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}"}
