#!/bin/bash
# 多機分散式訓練啟動腳本 - 增強版 V3 (Long Context 12288 + Enhanced HDLM)

# 進入容器內的專案目錄
cd /workspace/utils/LLaMA-Factory || exit 1

# 設定離線模式
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 啟動多機訓練
accelerate launch --config_file /workspace/config_finetuning.yaml \
  src/train.py \
  --stage sft \
  --do_train true \
  --finetuning_type full \
  --model_name_or_path meta-llama/Llama-3.2-1B-Instruct \
  --template Llama_Q5TA \
  --dataset CODICES-d6-HTC \
  --train_hdlm_depth6 true \
  --use_enhanced_hdlm true \
  --use_contrastive_loss false \
  --thought_layer_indices "2,5,8,11,14" \
  --thought_loss_weights "3,3,2,2,1" \
  --final_loss_weight 1.0 \
  --cutoff_len 12288 \
  --max_samples 10000000000 \
  --overwrite_cache true \
  --preprocessing_num_workers 8 \
  --output_dir /workspace/exp/hdlm_codices_depth6_enhanced_long_ctx \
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