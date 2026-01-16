# -*- coding: utf-8 -*-
"""
True Baseline Inference for HdLM Depth6 (No Data Leakage)
# 1. 先用 debug 模式測試（只跑 3 個樣本）
python infra/Codices/d6_god.py \
  --model_path /datasets/soc-20260114102638/exp/hdlm_codices_depth6_ori_4096_epoch8 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_clean/alpaca_datasets/codices_test_depth6_multilabel_codes.json \
  --thesaurus_csv /home/jovyan/HdLM-test/data/systematic_thesaurus.csv \
  --mode dynamic \
  --num_gpus 1 \
  --file_prefix DEBUG_TEST \
  --debug

# 2. 確認沒問題後，跑完整的 dynamic mode
python infra/Codices/d6_god.py \
  --model_path /datasets/soc-20260114102638/exp/hdlm_codices_depth6_ori_4096_epoch8 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_clean/alpaca_datasets/codices_test_depth6_multilabel_codes.json \
  --thesaurus_csv /home/jovyan/HdLM-test/data/systematic_thesaurus.csv \
  --mode dynamic \
  --num_gpus 2 \
  --file_prefix ORI_4096_epoch8_dynamic

# 3. 跑 true baseline (none mode)
python infra/Codices/d6_god.py \
  --model_path /datasets/soc-20260114102638/exp/hdlm_codices_depth6_ori_4096_epoch8 \
  --data_path /home/jovyan/HdLM-test/data/Depth6/Codices_clean/alpaca_datasets/codices_test_depth6_multilabel_codes.json \
  --thesaurus_csv /home/jovyan/HdLM-test/data/systematic_thesaurus.csv \
  --mode none \
  --num_gpus 2 \
  --file_prefix ORI_4096_epoch8_none
"""

import argparse
import csv
import json
import multiprocessing as mp
import re
import sys
from functools import partial
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

# -------------------------------------------------
# Import LLaMA-Factory
# -------------------------------------------------
sys.path.insert(0, "/home/jovyan/HdLM-test/utils/LLaMA-Factory/src")
from llamafactory.model.hdlm_utils.hdlm_depth6 import Depth6_HdLMModel

EOT = "<|eot_id|>"
CODE_RE = re.compile(r"\b\d+(?:\.\d+)*\b")  # 2, 2.3, 5.2.2.12

# -----------------------------
# Ontology from CSV (NO leakage)
# -----------------------------
def build_ontology_from_thesaurus(csv_path: str) -> dict:
    """
    systematic_thesaurus.csv columns:
      code,label,keyword_chain
    Build:
      ontology[parent][child] = child_label
    """
    ontology = defaultdict(dict)
    all_codes = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            code = (r.get("code") or "").strip()
            label = (r.get("label") or "").strip()
            if not code:
                continue
            all_codes.append(code)

            if "." in code:
                parent = code.rsplit(".", 1)[0]
                ontology[parent][code] = label
            else:
                ontology.setdefault(code, {})  # root node

    # ensure deterministic order later
    return dict(ontology)


def get_root_labels(ontology: dict) -> list[str]:
    roots = [k for k in ontology.keys() if "." not in k]
    return sorted(roots, key=lambda x: (len(x), x))


# -----------------------------
# Parsing helpers
# -----------------------------
def normalize_code(x: str) -> str:
    return x.strip().strip(",")


def parse_labels_from_text(text: str) -> list[str]:
    if not text:
        return []
    labs = CODE_RE.findall(text)
    out, seen = [], set()
    for x in labs:
        x = normalize_code(x)
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def decode_after_prompt(tokenizer, output_ids, prompt_len: int) -> str:
    text = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=False)
    return text.split(EOT)[0].strip()


def parse_codes(text: str) -> set[str]:
    return set(parse_labels_from_text(text))


def get_gt_codes(item: dict) -> set[str]:
    gt_text = item.get("assistant", item.get("response", ""))
    return parse_codes(gt_text)


def set_generation_config_safe(model):
    """
    Set generation config for greedy decoding.
    Fixed: temperature and top_p should be None (not 1.0) when do_sample=False
    """
    try:
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.do_sample = False
            if hasattr(model.generation_config, "temperature"):
                model.generation_config.temperature = None  # Fixed
            if hasattr(model.generation_config, "top_p"):
                model.generation_config.top_p = None  # Fixed
    except Exception as e:
        print(f"Warning: Could not set generation config: {e}")


def build_input(tokenizer, text: str, device, max_length: int):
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


def build_subtask_text(parents: list[str], ontology: dict, fallback_roots: list[str]) -> str:
    """
    Given parents (from model thought output), return:
      Label list:\n{parent: {child: label, ...}, ...}\n\nAnswer:\n
    
    CRITICAL FIX: Use repr() instead of json.dumps() to match training format!
    Training format uses single quotes: {'2': {'2.1': 'label', ...}}
    json.dumps() uses double quotes: {"2": {"2.1": "label", ...}}
    
    If parents invalid/empty -> fallback_roots.
    """
    if not parents:
        parents = fallback_roots

    label_list = {}
    for p in parents:
        children = ontology.get(p, {})
        if children:
            label_list[p] = children

    # if nothing found, fallback to roots (non-empty children)
    if not label_list:
        label_list = {p: ontology.get(p, {}) for p in fallback_roots if ontology.get(p, {})}

    # Use repr() to match training format (single quotes)
    return f"Label list:\n{repr(label_list)}\n\nAnswer:\n"


# -----------------------------
# Metrics
# -----------------------------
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


# -----------------------------
# Worker
# -----------------------------
def inference_worker(
    rank: int,
    *,
    data_path: str,
    model_path: str,
    thesaurus_csv: str,
    thought_layer_indices: list[int],
    total_workers: int,
    max_new_tokens: int,
    num_beams: int,
    max_prompt_tokens: int,
    log_long_threshold: int,
    empty_cache_every: int,
    file_prefix: str,
    out_base_dir: str,
    mode: str,  # "dynamic" | "none"
    debug_mode: bool = False,
):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    data_path = Path(data_path)

    # load data
    with data_path.open("r", encoding="utf-8") as f:
        full_data = json.load(f)
    shard = np.array_split(full_data, total_workers)[rank]
    
    # Debug mode: only process first 3 samples
    if debug_mode:
        shard = shard[:3]
        print(f"[rank{rank}] 🐛 DEBUG MODE: Only processing {len(shard)} samples")

    # build ontology from CSV (same for all samples)
    ontology = build_ontology_from_thesaurus(thesaurus_csv)
    fallback_roots = get_root_labels(ontology)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # Debug: print tokenizer info
    if rank == 0 and debug_mode:
        print(f"\n{'='*80}")
        print("TOKENIZER INFO")
        print(f"{'='*80}")
        print(f"EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
        print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
        eot_id = tokenizer.encode("<|eot_id|>", add_special_tokens=False)
        print(f"EOT token: <|eot_id|> (ID: {eot_id})")
        print(f"{'='*80}\n")

    model = Depth6_HdLMModel.from_pretrained(
        model_path,
        tokenizer_path=model_path,
        thought_layer_indices=thought_layer_indices,
        thought_loss_weights=[1, 1, 1, 1, 1],
        final_loss_weight=1.0,
        has_subtask=True,          # template still includes subtask blocks, but we control content
        record_losses=False,
        torch_dtype=torch.bfloat16,
    ).to(device)

    model.eval()
    set_generation_config_safe(model)
    
    # Debug: print model info
    if rank == 0 and debug_mode:
        print(f"\n{'='*80}")
        print("MODEL INFO")
        print(f"{'='*80}")
        print(f"thought_layer_indices: {thought_layer_indices}")
        print(f"Number of thought heads: {len(model.thought_heads)}")
        print(f"has_subtask: {model.has_subtask}")
        print(f"{'='*80}\n")

    eos_token_id = [128001, 128009]
    pad_token_id = tokenizer.eos_token_id

    out_dir = Path(out_base_dir) / file_prefix
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    with torch.inference_mode():
        for step, item in enumerate(tqdm(shard, desc=f"GPU-{rank}")):
            is_debug_sample = (step == 0 and rank == 0 and debug_mode)
            
            system_prompt = item.get("system", "")
            query = item.get("input", "")

            base_prompt = (
                "<|begin_of_text|>"
                "<|start_header_id|>system<|end_header_id|>\n\n"
                + system_prompt
                + EOT
                + "<|start_header_id|>user<|end_header_id|>\n\n"
                + query
                + EOT
            )

            prompt = base_prompt
            thoughts = {}

            if mode == "dynamic":
                # thought_1..5 with dynamic subtask from ontology
                for i in range(1, 6):
                    p = prompt + f"<|start_header_id|>thought_{i}<|end_header_id|>\n\n"
                    input_ids, attn = build_input(tokenizer, p, device=device, max_length=max_prompt_tokens)
                    tok_len = int(input_ids.shape[1])
                    
                    if is_debug_sample:
                        print(f"\n{'='*80}")
                        print(f"THOUGHT_{i} GENERATION (use_thought_head={i})")
                        print(f"{'='*80}")
                        print(f"Prompt length: {tok_len} tokens")
                    
                    if tok_len >= log_long_threshold:
                        print(f"[rank{rank}] step={step} thought_{i} long_prompt_tokens={tok_len}")

                    gen = model.generate(
                        use_thought_head=i,  # 1..5 for thought heads
                        input_ids=input_ids,
                        attention_mask=attn,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                        do_sample=False,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                    )
                    thought_out = decode_after_prompt(tokenizer, gen[0], input_ids.shape[1])
                    thoughts[f"think_{i}"] = thought_out
                    
                    if is_debug_sample:
                        print(f"Generated output: '{thought_out}'")
                        
                        # Check for repetition
                        tokens = thought_out.split(',')
                        unique = set(t.strip() for t in tokens if t.strip())
                        if len(unique) == 1 and len(tokens) > 3:
                            print(f"⚠️  WARNING: Repetition detected! Same token repeated {len(tokens)} times")
                        
                        # Check for empty output
                        if not thought_out or len(thought_out.strip()) < 2:
                            print(f"⚠️  WARNING: Empty or very short output!")

                    parents = parse_labels_from_text(thought_out)
                    dynamic_subtask = build_subtask_text(parents, ontology, fallback_roots)
                    
                    if is_debug_sample:
                        print(f"Parsed parent codes: {parents}")
                        print(f"Dynamic subtask (first 300 chars):")
                        print(dynamic_subtask[:300] + "..." if len(dynamic_subtask) > 300 else dynamic_subtask)

                    # close thought_i, insert dynamic subtask_i
                    prompt = (
                        p
                        + thought_out
                        + EOT
                        + f"<|start_header_id|>subtask_{i}<|end_header_id|>\n\n"
                        + dynamic_subtask
                        + EOT
                    )

            elif mode == "none":
                # no hierarchical help: go straight to assistant (true baseline)
                if is_debug_sample:
                    print(f"\n{'='*80}")
                    print("MODE: NONE (No hierarchical guidance)")
                    print(f"{'='*80}\n")
                pass
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # final assistant
            p = prompt + "<|start_header_id|>assistant<|end_header_id|>\n\n"
            input_ids, attn = build_input(tokenizer, p, device=device, max_length=max_prompt_tokens)
            tok_len = int(input_ids.shape[1])
            
            if is_debug_sample:
                print(f"\n{'='*80}")
                print(f"FINAL ASSISTANT GENERATION (use_thought_head=0)")
                print(f"{'='*80}")
                print(f"Total prompt length: {tok_len} tokens")
            
            if tok_len >= log_long_threshold:
                print(f"[rank{rank}] step={step} assistant long_prompt_tokens={tok_len}")

            gen = model.generate(
                use_thought_head=0,  # 0 for final LM head
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
            final_text = decode_after_prompt(tokenizer, gen[0], input_ids.shape[1])
            
            if is_debug_sample:
                print(f"Final output: '{final_text}'")

            pred_codes = sorted(parse_codes(final_text))
            gt_codes = sorted(get_gt_codes(item))
            
            if is_debug_sample:
                print(f"\nPredicted codes: {pred_codes}")
                print(f"Ground truth codes: {gt_codes}")
                print(f"Match: {set(pred_codes) == set(gt_codes)}")
                print(f"{'='*80}\n")

            rec = {
                "pred_text": final_text,
                "pred_codes": pred_codes,
                "gt_codes": gt_codes,
                "prompt_tokens": tok_len,
                "mode": mode,
            }
            rec.update(thoughts)  # save think_1..5 for debugging
            results.append(rec)

            if empty_cache_every > 0 and (step + 1) % empty_cache_every == 0:
                torch.cuda.empty_cache()

    part_path = out_dir / f"part_{mode}_{rank}.json"
    part_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[rank{rank}] saved -> {part_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--thesaurus_csv", required=True, help="HdLM-test/data/systematic_thesaurus.csv")
    parser.add_argument("--thought_layer_indices", default="2,5,8,11,14")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--max_prompt_tokens", type=int, default=8192)
    parser.add_argument("--log_long_threshold", type=int, default=7000)
    parser.add_argument("--empty_cache_every", type=int, default=50)
    parser.add_argument("--file_prefix", default="TRUE_EVAL")
    parser.add_argument("--out_base_dir", default="codices_true_results")
    parser.add_argument("--mode", choices=["dynamic", "none"], default="dynamic")
    parser.add_argument("--debug", action="store_true", help="Debug mode: only process 3 samples with detailed output")

    args = parser.parse_args()
    thought_layer_indices = [int(x) for x in args.thought_layer_indices.split(",") if x.strip()]

    mp.set_start_method("spawn", force=True)

    with mp.Pool(args.num_gpus) as pool:
        pool.map(
            partial(
                inference_worker,
                data_path=args.data_path,
                model_path=args.model_path,
                thesaurus_csv=args.thesaurus_csv,
                thought_layer_indices=thought_layer_indices,
                total_workers=args.num_gpus,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                max_prompt_tokens=args.max_prompt_tokens,
                log_long_threshold=args.log_long_threshold,
                empty_cache_every=args.empty_cache_every,
                file_prefix=args.file_prefix,
                out_base_dir=args.out_base_dir,
                mode=args.mode,
                debug_mode=args.debug,
            ),
            range(args.num_gpus),
        )

    out_dir = Path(args.out_base_dir) / args.file_prefix
    all_results = []
    for i in range(args.num_gpus):
        part_path = out_dir / f"part_{args.mode}_{i}.json"
        if not part_path.exists():
            raise FileNotFoundError(f"Missing part file: {part_path}")
        all_results.extend(json.loads(part_path.read_text(encoding="utf-8")))

    metrics = evaluate_multilabel_f1(all_results)

    merged_path = out_dir / f"merged_{args.mode}.json"
    metrics_path = out_dir / f"metrics_{args.mode}.json"
    merged_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"Mode: {args.mode}")
    print(f"Micro-F1: {metrics['micro_f1']}")
    print(f"Macro-F1: {metrics['macro_f1']}")
    print(f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} labels={metrics['num_labels']}")
    print(f"\nResults directory: {out_dir}")
    print(f"Merged results: {merged_path}")
    print(f"Metrics: {metrics_path}")
    print("="*80)


if __name__ == "__main__":
    main()