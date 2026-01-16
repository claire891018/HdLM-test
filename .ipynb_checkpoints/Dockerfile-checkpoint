FROM nvcr.io/nvidia/pytorch:25.01-py3

WORKDIR /workspace

RUN apt-get update && apt-get install -y \
    git git-lfs curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    transformers==4.49.0 \
    datasets==2.21.0 \
    tokenizers==0.21.4 \
    accelerate==0.34.2 \
    peft==0.13.2 \
    trl==0.9.6 \
    sentencepiece \
    safetensors \
    scipy \
    scikit-learn \
    tqdm \
    numpy \
    aiohttp \
    gradio

ENV HF_HOME=/workspace/.cache/huggingface
ENV TOKENIZERS_PARALLELISM=false

ARG HF_TOKEN
ARG MODEL_ID=meta-llama/Llama-3.2-1B-Instruct
ENV HF_TOKEN=${HF_TOKEN}
ENV MODEL_ID=${MODEL_ID}

RUN python - <<'PY'
import os
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM

token = os.environ.get("HF_TOKEN")
print("Using HF_TOKEN:", token)
if not token:
    raise RuntimeError("HF_TOKEN is required at build time")
try:
    login(token=token)

    model_id = os.environ.get("MODEL_ID", "meta-llama/Llama-3.2-1B-Instruct")
    AutoTokenizer.from_pretrained(model_id)
    AutoModelForCausalLM.from_pretrained(model_id)
    print("✅ Model cached successfully:", model_id)
except Exception as e:
    print("❌ Failed to cache model:", str(e))
PY

ENV HF_DATASETS_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

