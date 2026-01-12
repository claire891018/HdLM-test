#!/bin/bash
set -e

# ---------------------------
# NCCL / Distributed safety
# ---------------------------
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# ---------------------------
# Single-node / single-GPU (GX10)
# ---------------------------
NNODES=1
GPUS_PER_NODE=1
NODE_RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12345

# ---------------------------
# Offline mode
# ---------------------------
cd utils/LLaMA-Factory || exit 1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ---------------------------
# Train (CODICES Depth3) - SMALL TEST
# ---------------------------
torchrun \
  --nproc_per_node $GPUS_PER_NODE \
  --nnodes $NNODES \
  --node_rank $NODE_RANK \
  --master_addr $MASTER_ADDR \
  --master_port $MASTER_PORT \
  src/train.py \
  \
  --train_hdlm_depth3 \
  --first_layer_index 8 \
  --second_layer_index 12 \
  --first_loss_weight 3.0 \
  --second_loss_weight 2.0 \
  --final_loss_weight 1.0 \
  \
  --model_name_or_path meta-llama/Llama-3.2-1B-Instruct \
  --template Llama_Q2TA \
  --stage sft \
  --do_train true \
  --finetuning_type full \
  \
  --dataset CODICES-HTC \
  --cutoff_len 8192 \
  \
  --packing false \
  --max_samples 512 \
  --overwrite_cache true \
  --preprocessing_num_workers 4 \
  \
  --output_dir /exp/hdlm_codices_d3_1b_k12_smalltest \
  --logging_steps 10 \
  --save_strategy steps \
  --save_steps 50 \
  --plot_loss true \
  --overwrite_output_dir true \
  \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 5.0e-6 \
  --num_train_epochs 1.0 \
  --lr_scheduler_type linear \
  --warmup_ratio 0.1 \
  --bf16 true \
  --ddp_timeout 360000000 \
  --weight_decay 0.01
