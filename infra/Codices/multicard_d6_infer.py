# infra/Codices/multicard_d6_infer.py
import json
import re
import torch
import numpy as np
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
import sys, os
from sklearn.metrics import f1_score
import argparse

"""
python infra/Codices/multicard_d6_infer.py \
  --model_path /workspace/HdLM/exp/hdlm_codices_depth6_enhanced \
  --data_path /workspace/HdLM/data/Depth6/Codices_clean/alpaca_datasets/codices_test_depth6_multilabel_codes.json \
  --thought_layer_indices 2,5,8,11,14 \
  --max_new_tokens 32 \
  --num_beams 1 \
  --num_gpus 1
---
python infra/Codices/multicard_d6_infer.py \
  --model_path /project/soc-20260112144638/exp/hdlm_codices_depth6_12288 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_clean/alpaca_datasets/codices_test_depth6_multilabel_codes.json \
  --thought_layer_indices 2,5,8,11,14 \
  --max_new_tokens 32 \
  --num_beams 1 \
  --num_gpus 2
"""
# -------------------------------------------------
# Path
# -------------------------------------------------
sys.path.insert(0, "/home/jovyan/HdLM-test/utils/LLaMA-Factory/src")

from llamafactory.model.hdlm_utils.hdlm_depth6 import Depth6_HdLMModel
from transformers import AutoTokenizer


# -------------------------------------------------
# Utils
# -------------------------------------------------
EOT = "<|eot_id|>"

# 合法 code：數字(.數字)*，例如 2、3.12、5.3.5.1.1
CODE_RE = re.compile(r"\b\d+(?:\.\d+)*\b")

def decode_after_prompt(tokenizer, output_ids, prompt_len: int) -> str:
    text = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=False)
    # cut at first eot if exists
    return text.split(EOT)[0].strip()

def normalize_code(x: str) -> str:
    return x.strip().strip(",")

def parse_codes(text: str) -> set[str]:
    """
    從模型輸出或 GT 的 assistant 欄位中抽出 codes set。
    允許輸出包含多餘文字，只抓像 2.3.4 這種 pattern。
    """
    if not text:
        return set()
    # 常見情況：正好是逗號分隔 codes
    # 但也可能有其他字，所以用 regex 保險
    codes = CODE_RE.findall(text)
    return set(normalize_code(c) for c in codes if normalize_code(c))

def get_gt_codes(item: dict) -> set[str]:
    """
    論文對齊：GT 就是 item['assistant'] (或 item['response']) 這一串 multi-label codes
    """
    gt_text = item.get("assistant", item.get("response", ""))
    return parse_codes(gt_text)

def set_generation_config_safe(model):
    # 避免 do_sample=False 但 temperature/top_p 造成 warning
    try:
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.do_sample = False
            if hasattr(model.generation_config, "temperature"):
                model.generation_config.temperature = 1.0
            if hasattr(model.generation_config, "top_p"):
                model.generation_config.top_p = 1.0
    except Exception:
        pass


# -------------------------------------------------
# Inference Worker
# -------------------------------------------------
def inference_worker(
    rank,
    data_path,
    model_path,
    thought_layer_indices,
    total_workers,
    max_new_tokens,
    num_beams,
):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    with open(data_path, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    shard = np.array_split(full_data, total_workers)[rank]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = Depth6_HdLMModel.from_pretrained(
        model_path,
        tokenizer_path=model_path,
        thought_layer_indices=thought_layer_indices,
        thought_loss_weights=[1, 1, 1, 1, 1],  # ctor needs
        final_loss_weight=1.0,
        has_subtask=True,
        record_losses=False,
    ).to(device)

    set_generation_config_safe(model)

    # 你 repo 原本用的 eos 設定（沿用）
    eos_token_id = [128001, 128009]
    pad_token_id = tokenizer.eos_token_id

    os.makedirs("codices_sub_results", exist_ok=True)
    results = []

    for item in tqdm(shard, desc=f"GPU-{rank}"):

        system_prompt = item.get("system", "")
        query = item.get("input", "")
        subtasks = [item.get(f"subtask_{i}", "") for i in range(1, 6)]

        # ===== base prompt =====
        prompt = (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\n"
            + system_prompt
            + EOT
            + "<|start_header_id|>user<|end_header_id|>\n\n"
            + query
            + EOT
        )

        # ===== thought_1..5 =====
        for i in range(1, 6):
            p = prompt + f"<|start_header_id|>thought_{i}<|end_header_id|>\n\n"
            input_ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=False).to(device)
            attn = torch.ones_like(input_ids)

            gen = model.generate(
                use_thought_head=i,
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
            thought_out = decode_after_prompt(tokenizer, gen[0], input_ids.shape[1])

            # close thought_i, then insert provided subtask_i
            prompt = (
                p
                + thought_out
                + EOT
                + f"<|start_header_id|>subtask_{i}<|end_header_id|>\n\n"
                + subtasks[i - 1]
                + EOT
            )

        # ===== final assistant =====
        p = prompt + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        input_ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=False).to(device)
        attn = torch.ones_like(input_ids)

        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        final_text = decode_after_prompt(tokenizer, gen[0], input_ids.shape[1])

        pred_codes = sorted(parse_codes(final_text))
        gt_codes = sorted(get_gt_codes(item))

        results.append({
            "pred_text": final_text,
            "pred_codes": pred_codes,
            "gt_codes": gt_codes,
        })

    with open(f"codices_sub_results/d6_part_{rank}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


# -------------------------------------------------
# Evaluation (multi-label micro/macro F1)
# -------------------------------------------------
def evaluate_multilabel_f1(all_results):
    # micro-F1 via global TP/FP/FN
    TP = FP = FN = 0
    all_labels = set()

    for r in all_results:
        gt = set(r["gt_codes"])
        pred = set(r["pred_codes"])

        TP += len(gt & pred)
        FP += len(pred - gt)
        FN += len(gt - pred)

        all_labels |= gt
        all_labels |= pred

    micro_p = TP / max(TP + FP, 1)
    micro_r = TP / max(TP + FN, 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-8)

    # macro-F1: per-label F1 average
    f1s = []
    for label in sorted(all_labels):
        tp = fp = fn = 0
        for r in all_results:
            gt = set(r["gt_codes"])
            pred = set(r["pred_codes"])
            if label in gt and label in pred:
                tp += 1
            elif label in pred and label not in gt:
                fp += 1
            elif label in gt and label not in pred:
                fn += 1

        if tp + fp + fn == 0:
            continue

        p = tp / max(tp + fp, 1)
        rr = tp / max(tp + fn, 1)
        f1s.append(2 * p * rr / max(p + rr, 1e-8))

    macro_f1 = sum(f1s) / max(len(f1s), 1)

    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "tp": TP,
        "fp": FP,
        "fn": FN,
        "num_labels": len(all_labels),
    }


# -------------------------------------------------
# Main
# -------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--thought_layer_indices", default="2,5,8,11,14")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--num_gpus", type=int, default=1)
    args = parser.parse_args()

    thought_layer_indices = [int(x) for x in args.thought_layer_indices.split(",") if x.strip()]

    mp.set_start_method("spawn", force=True)

    with mp.Pool(args.num_gpus) as pool:
        pool.map(
            partial(
                inference_worker,
                data_path=args.data_path,
                model_path=args.model_path,
                thought_layer_indices=thought_layer_indices,
                total_workers=args.num_gpus,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            ),
            range(args.num_gpus),
        )

    all_results = []
    for i in range(args.num_gpus):
        with open(f"codices_sub_results/d6_part_{i}.json", "r", encoding="utf-8") as f:
            all_results.extend(json.load(f))

    metrics = evaluate_multilabel_f1(all_results)
    print("Micro-F1:", metrics["micro_f1"])
    print("Macro-F1:", metrics["macro_f1"])
    print(f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} labels={metrics['num_labels']}")
