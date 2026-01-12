# infra/Codices/multicard_d3_infer.py
import json
import torch
import numpy as np
from tqdm import tqdm
import multiprocessing
from multiprocessing import Pool
from functools import partial
import sys, os
from sklearn.metrics import f1_score
import argparse

# ✅ 加的是「src 資料夾」
sys.path.insert(0, "/workspace/HdLM/utils/LLaMA-Factory/src")

# ✅ Depth3
from llamafactory.model.hdlm_utils.hdlm_depth3 import Depth3_HdLMModel
from transformers import AutoTokenizer


def _decode_until_eot(tokenizer, gen_ids, prompt_len):
    """Decode generated tokens after prompt, cut at <|eot_id|> if present."""
    text = tokenizer.decode(gen_ids[prompt_len:], skip_special_tokens=False)
    return text.split("<|eot_id|>")[0].strip()


def inference_worker(
    rank,
    data_path,
    model_path,
    first_layer_index=8,
    second_layer_index=12,
    total_workers=1,
    max_new_tokens=64,
    num_beams=1,
):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    with open(data_path, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    data_slice = np.array_split(full_data, total_workers)[rank]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    os.makedirs("./codices_sub_results", exist_ok=True)

    model = Depth3_HdLMModel.from_pretrained(
        model_path,
        tokenizer_path=model_path,
        first_layer_index=first_layer_index,
        second_layer_index=second_layer_index,
    ).to(device)

    # ✅ FIX: silence sampling-related warnings (we do greedy/beam decoding)
    #        keep framework unchanged; just reset generation_config defaults.
    try:
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.do_sample = False
            if hasattr(model.generation_config, "temperature"):
                model.generation_config.temperature = 1.0
            if hasattr(model.generation_config, "top_p"):
                model.generation_config.top_p = 1.0
    except Exception:
        pass

    # 你原本 repo 用的 eos 設定（沿用）
    eos_token_id = [128001, 128009]
    pad_token_id = tokenizer.eos_token_id

    results = []
    for item in tqdm(data_slice, desc=f"GPU-{rank}"):
        system_prompt = item["system"]
        query = item["input"]
        subtask_1 = item.get("subtask_1", "")
        subtask_2 = item.get("subtask_2", "")

        # ====== 1) build base prompt ======
        # 注意：Depth3 模型裡 header token ids 是 first_thought/second_thought/assistant/subtask_1/subtask_2
        base = (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\n"
            + system_prompt
            + "<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            + query
            + "<|eot_id|>"
        )

        # ====== 2) first_thought (use_first_head) ======
        p1 = base + "<|start_header_id|>first_thought<|end_header_id|>\n\n"
        input_ids = tokenizer.encode(p1, return_tensors="pt", add_special_tokens=False).to(device)
        attention_mask = torch.ones_like(input_ids, device=device)

        gen1 = model.generate(
            use_first_head=True,
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=pad_token_id,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            eos_token_id=eos_token_id,
        )
        l1 = _decode_until_eot(tokenizer, gen1[0], prompt_len=input_ids.shape[1])

        # ====== 3) second_thought (use_second_head) ======
        p2 = (
            p1
            + l1 + "<|eot_id|>"
            + "<|start_header_id|>subtask_1<|end_header_id|>\n\n"
            + subtask_1
            + "<|eot_id|>"
            + "<|start_header_id|>second_thought<|end_header_id|>\n\n"
        )
        input_ids = tokenizer.encode(p2, return_tensors="pt", add_special_tokens=False).to(device)
        attention_mask = torch.ones_like(input_ids, device=device)

        gen2 = model.generate(
            use_second_head=True,
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=pad_token_id,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            eos_token_id=eos_token_id,
        )
        l2 = _decode_until_eot(tokenizer, gen2[0], prompt_len=input_ids.shape[1])

        # ====== 4) assistant (final head) ======
        p3 = (
            p2
            + l2 + "<|eot_id|>"
            + "<|start_header_id|>subtask_2<|end_header_id|>\n\n"
            + subtask_2
            + "<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        input_ids = tokenizer.encode(p3, return_tensors="pt", add_special_tokens=False).to(device)
        attention_mask = torch.ones_like(input_ids, device=device)

        gen3 = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=pad_token_id,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            eos_token_id=eos_token_id,
        )
        l3 = _decode_until_eot(tokenizer, gen3[0], prompt_len=input_ids.shape[1])

        results.append({
            "l1": str(l1),
            "l2": str(l2),
            "l3": str(l3),
            "true_l1": str(item.get("think_1", "")),
            "true_l2": str(item.get("think_2", "")),
            "true_l3": str(item.get("assistant", "")),
        })

    with open(f"./codices_sub_results/result_part_{rank}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


def evaluate_depth3(all_results):
    true_joint = [f"{r['true_l1']}-{r['true_l2']}-{r['true_l3']}" for r in all_results]
    pred_joint = [f"{r['l1']}-{r['l2']}-{r['l3']}" for r in all_results]

    correct_joint = sum(1 for t, p in zip(true_joint, pred_joint) if t == p)
    acc_joint = correct_joint / max(len(all_results), 1)

    unique_labels = list(set(true_joint + pred_joint))
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}

    true_ids = [label_to_id[x] for x in true_joint]
    pred_ids = [label_to_id[x] for x in pred_joint]

    micro_f1 = f1_score(true_ids, pred_ids, average="micro")
    macro_f1 = f1_score(true_ids, pred_ids, average="macro")

    return {
        "acc_joint": round(acc_joint, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--first_layer_index", type=int, default=8)
    parser.add_argument("--second_layer_index", type=int, default=12)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_beams", type=int, default=1)
    args = parser.parse_args()

    multiprocessing.set_start_method("spawn", force=True)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path {args.model_path} does not exist")
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data path {args.data_path} does not exist")

    num_gpus = 1  # ✅ 你只有一張 GX10
    with Pool(num_gpus) as pool:
        pool.map(
            partial(
                inference_worker,
                data_path=args.data_path,
                model_path=args.model_path,
                first_layer_index=args.first_layer_index,
                second_layer_index=args.second_layer_index,
                total_workers=num_gpus,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            ),
            range(num_gpus),
        )

    all_results = []
    for rank in range(num_gpus):
        with open(f"./codices_sub_results/result_part_{rank}.json", "r", encoding="utf-8") as f:
            all_results.extend(json.load(f))

    metrics = evaluate_depth3(all_results)
    print(f"Joint ACC (L1+L2+L3): {metrics['acc_joint']}")
    print(f"Micro-F1: {metrics['micro_f1']}")
    print(f"Macro-F1: {metrics['macro_f1']}")
