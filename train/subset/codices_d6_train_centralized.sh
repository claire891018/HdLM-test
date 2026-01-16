#!/bin/bash
set -e

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# ---------------------------
# Storage / Cache (避免寫爆 /home/jovyan)
# ---------------------------

# PROJECT_ROOT=/datasets/soc-20260112144638
PROJECT_ROOT=/datasets/soc-20260114102638
EXP_ROOT=$PROJECT_ROOT/exp
HF_HOME=$PROJECT_ROOT/hf_cache
MODEL_DIR=$PROJECT_ROOT/models/Llama-3.2-1B-Instruct

export HF_HOME=$HF_HOME
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export TOKENIZERS_PARALLELISM=false

export MODEL_DIR=$PROJECT_ROOT/models/Llama-3.2-1B-Instruct

mkdir -p "$EXP_ROOT" "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" "$MODEL_DIR"

# ---------------------------
# Single-node / Multi-GPU
# ---------------------------
NNODES=1
GPUS_PER_NODE=2
NODE_RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12346

# ---------------------------
# One-time download then offline
# ---------------------------
# 第一次跑：DOWNLOAD_ONLY=1 ./train.sh  -> 先下載模型到 $MODEL_DIR
# 之後跑：./train.sh -> 離線訓練
DOWNLOAD_ONLY=${DOWNLOAD_ONLY:-0}

cd utils/LLaMA-Factory || exit 1

if [ "$DOWNLOAD_ONLY" = "1" ]; then
  echo "[Download] Online mode: downloading model to $MODEL_DIR"
  unset HF_DATASETS_OFFLINE
  unset TRANSFORMERS_OFFLINE

  # 需要 HF_TOKEN 才能抓 llama（請用平台 secret 注入，不要寫死）
  python - <<'PY'
import os
from huggingface_hub import snapshot_download

model_id = "meta-llama/Llama-3.2-1B-Instruct"
local_dir = os.environ["MODEL_DIR"]
token = os.environ.get("HF_TOKEN")
if not token:
    raise RuntimeError("HF_TOKEN is required for downloading gated LLaMA model.")
snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    token=token,
)
print("✅ Downloaded to:", local_dir)
PY

  echo "✅ Model download complete. Now run without DOWNLOAD_ONLY=1 for offline training."
  exit 0
fi

# 離線模式（確保訓練不再上網）
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------------------------
# Train
# ---------------------------
torchrun \
  --nproc_per_node $GPUS_PER_NODE \
  --nnodes $NNODES \
  --node_rank $NODE_RANK \
  --master_addr $MASTER_ADDR \
  --master_port $MASTER_PORT \
  src/train.py \
  --stage sft \
  --do_train true \
  --finetuning_type full \
  --model_name_or_path "$MODEL_DIR" \
  --template Llama_Q5TA \
  --dataset CODICES-d6-subset-centralized \
  --train_hdlm_depth6 true \
  --use_enhanced_hdlm false \
  --use_contrastive_loss false \
  --thought_layer_indices "2,5,8,11,14" \
  --thought_loss_weights "3,3,2,2,1" \
  --final_loss_weight 1.0 \
  --cutoff_len 4096 \
  --max_samples 10000000000 \
  --overwrite_cache true \
  --gradient_checkpointing true \
  --preprocessing_num_workers 8 \
  --output_dir "$EXP_ROOT/hdlm_codices_depth6_subset_centralized_4096" \
  --overwrite_output_dir true \
  --logging_strategy steps \
  --logging_steps 1 \
  --logging_first_step true \
  --report_to none \
  --save_strategy steps \
  --save_steps 500 \
  --save_total_limit 3 \
  --plot_loss false \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 3 \
  --learning_rate 5.0e-6 \
  --num_train_epochs 4.0 \
  --lr_scheduler_type linear \
  --warmup_ratio 0.0 \
  --weight_decay 0.01 \
  --bf16 true \
  --flash_attn fa2 \
  --ddp_timeout 360000000 \
  --max_grad_norm 1.0 \
  --use_cache false
