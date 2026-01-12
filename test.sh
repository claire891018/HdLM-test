export HF_TOKEN=your_huggingface_token_here

docker exec \
  -e HF_TOKEN=$HF_TOKEN \
  -e NCCL_SOCKET_IFNAME=192.168 \
  -it $FINETUNING_CONTAINER bash -c '
  bash /workspace/install-requirements;
  accelerate launch --config_file=/workspace/configs/test_config_finetuning.yaml /workspace/test_Llama3_3B_Full_finetuning.py'