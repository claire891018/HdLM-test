# infra/Codices/multicard_d6_infer_v2.py
"""
python infra/Codices/multicard_d6_infer_v2.py \
  --model_path /datasets/soc-20260114102638/exp/hdlm_codices_depth6_ori_4096_epoch8 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_clean/alpaca_datasets/codices_test_depth6_multilabel_codes.json \
  --thought_layer_indices 2,5,8,11,14 \
  --max_new_tokens 32 \
  --num_beams 1 \
  --num_gpus 2 \
  --max_prompt_tokens 8192 \
  --log_long_threshold 7000 \
  --empty_cache_every 50 \
  --file_prefix ORI_4096_epoch8

datasets/soc-20260114102638/exp/hdlm_codices_depth6_ch3_without_4096

python infra/Codices/multicard_d6_infer_v2.py \
  --model_path /datasets/soc-20260114102638/exp/hdlm_codices_depth6_ch3_only_4096 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_filter_ch3/alpaca_datasets/codices_test_depth6_only_ch3.json \
  --thought_layer_indices 2,5,8,11,14 \
  --max_new_tokens 32 \
  --num_beams 1 \
  --num_gpus 2 \
  --max_prompt_tokens 8192 \
  --log_long_threshold 7000 \
  --empty_cache_every 50 \
  --file_prefix CH3_ONLY_4096

python infra/Codices/multicard_d6_infer_v2.py \
  --model_path /datasets/soc-20260114102638/exp/hdlm_codices_depth6_subset_other_4096 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_subsets_constitutional_controls/other/alpaca_datasets/other_test_depth6_multilabel_codes.json \
  --thought_layer_indices 2,5,8,11,14 \
  --max_new_tokens 32 \
  --num_beams 1 \
  --num_gpus 2 \
  --max_prompt_tokens 8192 \
  --log_long_threshold 7000 \
  --empty_cache_every 50 \
  --file_prefix SUBSET_OTHER_4096
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

# -------------------------------------------------
# Import LLaMA-Factory (你的路徑)
# -------------------------------------------------
sys.path.insert(0, "/home/jovyan/HdLM-test/utils/LLaMA-Factory/src")
from llamafactory.model.hdlm_utils.hdlm_depth6 import Depth6_HdLMModel

# -------------------------------------------------
# Constants / Regex
# -------------------------------------------------
EOT = "<|eot_id|>"
CODE_RE = re.compile(r"\b\d+(?:\.\d+)*\b")  # e.g. 2, 3.12, 5.3.5.1.1


# -------------------------------------------------
# Utils
# -------------------------------------------------
def decode_after_prompt(tokenizer, output_ids, prompt_len: int) -> str:
    text = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=False)
    return text.split(EOT)[0].strip()


def normalize_code(x: str) -> str:
    return x.strip().strip(",")


def parse_codes(text: str) -> set[str]:
    """從模型輸出或 GT assistant 欄位抽出 codes set。"""
    if not text:
        return set()
    codes = CODE_RE.findall(text)
    return set(normalize_code(c) for c in codes if normalize_code(c))


def get_gt_codes(item: dict) -> set[str]:
    """GT 就是 item['assistant'] (或 item['response']) 的 multi-label codes。"""
    gt_text = item.get("assistant", item.get("response", ""))
    return parse_codes(gt_text)


def set_generation_config_safe(model):
    """避免 do_sample=False 但 temperature/top_p warning。"""
    try:
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.do_sample = False
            if hasattr(model.generation_config, "temperature"):
                model.generation_config.temperature = 1.0
            if hasattr(model.generation_config, "top_p"):
                model.generation_config.top_p = 1.0
    except Exception:
        pass


def build_input(tokenizer, text: str, device, max_length: int):
    """
    truncation: left-truncation（保留尾端 max_length tokens）
    """
    enc = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    )
    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]

    if input_ids.shape[1] > max_length:
        input_ids = input_ids[:, -max_length:]
        attn = attn[:, -max_length:]

    return input_ids.to(device), attn.to(device)


# -------------------------------------------------
# Inference Worker
# -------------------------------------------------
def inference_worker(
    rank: int,
    *,
    data_path: str,
    model_path: str,
    thought_layer_indices: list[int],
    total_workers: int,
    max_new_tokens: int,
    num_beams: int,
    max_prompt_tokens: int,
    log_long_threshold: int,
    empty_cache_every: int,
    file_prefix: str,
    out_base_dir: str,
):
    # GPU device
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    data_path = Path(data_path)
    model_path = str(model_path)

    # shard data
    with data_path.open("r", encoding="utf-8") as f:
        full_data = json.load(f)

    shard = np.array_split(full_data, total_workers)[rank]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = Depth6_HdLMModel.from_pretrained(
        model_path,
        tokenizer_path=model_path,
        thought_layer_indices=thought_layer_indices,
        thought_loss_weights=[1, 1, 1, 1, 1],
        final_loss_weight=1.0,
        has_subtask=True,
        record_losses=False,
        torch_dtype=torch.bfloat16,  # 若不支援可改 float16
    ).to(device)

    model.eval()
    set_generation_config_safe(model)

    eos_token_id = [128001, 128009]
    pad_token_id = tokenizer.eos_token_id

    # 統一輸出資料夾：codices_sub_results/{file_prefix}/
    out_dir = Path(out_base_dir) / file_prefix
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    with torch.inference_mode():
        for step, item in enumerate(tqdm(shard, desc=f"GPU-{rank}")):
            system_prompt = item.get("system", "")
            query = item.get("input", "")
            subtasks = [item.get(f"subtask_{i}", "") for i in range(1, 6)]

            # base prompt
            prompt = (
                "<|begin_of_text|>"
                "<|start_header_id|>system<|end_header_id|>\n\n"
                + system_prompt
                + EOT
                + "<|start_header_id|>user<|end_header_id|>\n\n"
                + query
                + EOT
            )

            # thought_1..5
            for i in range(1, 6):
                p = prompt + f"<|start_header_id|>thought_{i}<|end_header_id|>\n\n"

                input_ids, attn = build_input(
                    tokenizer, p, device=device, max_length=max_prompt_tokens
                )
                tok_len = int(input_ids.shape[1])
                if tok_len >= log_long_threshold:
                    print(f"[rank{rank}] step={step} thought_{i} long_prompt_tokens={tok_len}")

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

                # close thought_i, insert provided subtask_i
                prompt = (
                    p
                    + thought_out
                    + EOT
                    + f"<|start_header_id|>subtask_{i}<|end_header_id|>\n\n"
                    + subtasks[i - 1]
                    + EOT
                )

            # final assistant
            p = prompt + "<|start_header_id|>assistant<|end_header_id|>\n\n"
            input_ids, attn = build_input(
                tokenizer, p, device=device, max_length=max_prompt_tokens
            )

            tok_len = int(input_ids.shape[1])
            if tok_len >= log_long_threshold:
                print(f"[rank{rank}] step={step} assistant long_prompt_tokens={tok_len}")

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

            results.append(
                {
                    "pred_text": final_text,
                    "pred_codes": pred_codes,
                    "gt_codes": gt_codes,
                    "prompt_tokens": tok_len,
                }
            )

            if empty_cache_every > 0 and (step + 1) % empty_cache_every == 0:
                torch.cuda.empty_cache()

    # ✅ 統一寫在 prefix 資料夾
    part_path = out_dir / f"d6_part_{rank}.json"
    part_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[rank{rank}] saved -> {part_path}")


# -------------------------------------------------
# Evaluation (multi-label micro/macro F1)
# -------------------------------------------------
def evaluate_multilabel_f1(all_results):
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
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--thought_layer_indices", default="2,5,8,11,14")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--max_prompt_tokens", type=int, default=8192)
    parser.add_argument("--log_long_threshold", type=int, default=7000)
    parser.add_argument("--empty_cache_every", type=int, default=50)
    parser.add_argument("--file_prefix", default="ORI_8192")
    parser.add_argument("--out_base_dir", default="codices_sub_results")  # 可改成絕對路徑

    args = parser.parse_args()

    thought_layer_indices = [int(x) for x in args.thought_layer_indices.split(",") if x.strip()]

    # multiprocessing on CUDA：spawn 比較安全
    mp.set_start_method("spawn", force=True)

    # 跑多卡 worker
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
                max_prompt_tokens=args.max_prompt_tokens,
                log_long_threshold=args.log_long_threshold,
                empty_cache_every=args.empty_cache_every,
                file_prefix=args.file_prefix,
                out_base_dir=args.out_base_dir,
            ),
            range(args.num_gpus),
        )

    # 合併 + 評估
    out_dir = Path(args.out_base_dir) / args.file_prefix
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for i in range(args.num_gpus):
        part_path = out_dir / f"d6_part_{i}.json"
        if not part_path.exists():
            raise FileNotFoundError(f"Missing part file: {part_path}")
        all_results.extend(json.loads(part_path.read_text(encoding="utf-8")))

    metrics = evaluate_multilabel_f1(all_results)

    print("Micro-F1:", metrics["micro_f1"])
    print("Macro-F1:", metrics["macro_f1"])
    print(f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} labels={metrics['num_labels']}")

    # 另存彙整結果與 metrics
    merged_path = out_dir / "merged_results.json"
    metrics_path = out_dir / "metrics.json"
    merged_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Results dir:", str(out_dir))
    print("Merged saved:", str(merged_path))
    print("Metrics saved:", str(metrics_path))


if __name__ == "__main__":
    main()
