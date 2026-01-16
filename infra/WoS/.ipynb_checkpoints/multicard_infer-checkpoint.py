import json
import torch
import types
import numpy as np
from tqdm import tqdm
import multiprocessing
from multiprocessing import Pool
from functools import partial
import sys, os
from pathlib import Path
from sklearn.metrics import f1_score
import argparse

# ✅ 加的是「src 資料夾」
sys.path.insert(0, "/workspace/HdLM/utils/LLaMA-Factory/src")

# ✅ 用正確的 package 路徑 import
from llamafactory.model.hdlm_utils.hdlm_depth2 import Depth2_HdLMModel

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

def inference_worker(rank, data_path, model_path,
                     intermediate_layer_index=16, total_workers=8):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    with open(data_path, "r") as f:
        full_data = json.load(f)

    data_slice = np.array_split(full_data, total_workers)[rank]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"


    # ✅ 先建資料夾避免寫檔失敗
    os.makedirs("./wos_sub_results", exist_ok=True)

    # ✅ 關鍵：補上 Depth2_HdLMModel.__init__ 必要參數
    #    has_subtask 要設 True/False 取決於你訓練時是不是做 subtask (Depth2 L1+L2 通常是 True)
    model = Depth2_HdLMModel.from_pretrained(
        model_path,
        has_subtask=True,
        tokenizer_path=model_path,
        think_layer_index=intermediate_layer_index,  # 你原本用來控制中間層的位置
    ).to(device)

    results = []
    for item in tqdm(data_slice, desc=f"GPU-{rank}"):
        l1, l2 = model.chat(
            tokenizer=tokenizer,
            query=item["input"],
            system_prompt=item["system"],
            think=True,
            dataset="WOS",
        )
        results.append({
            "l1": str(l1),
            "l2": str(l2),
            "true_l1": item["think"],
            "true_l2": item["assistant"],  # 你這邊 key 名字如果拼錯(assistant)也會出事，自己確認
        })

    with open(f"./wos_sub_results/result_part_{rank}.json", "w") as f:
        json.dump(results, f, ensure_ascii=False)

def evaluate_hierarchical(all_results):

    true_joint = [f"{res['true_l1']}-{res['true_l2']}" for res in all_results]
    pred_joint = [f"{res['l1']}-{res['l2']}" for res in all_results]

    correct_joint = sum(1 for t, p in zip(true_joint, pred_joint) if t == p)
    acc_joint = correct_joint / len(all_results)

    unique_labels = list(set(true_joint + pred_joint))
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    true_ids = [label_to_id[label] for label in true_joint]
    pred_ids = [label_to_id[label] for label in pred_joint]

    micro_f1 = f1_score(true_ids, pred_ids, average='micro')
    macro_f1 = f1_score(true_ids, pred_ids, average='macro')

    return {
        'acc_joint': round(acc_joint, 4),
        'micro_f1': round(micro_f1, 4),
        'macro_f1': round(macro_f1, 4)
    }
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                      help="Path to the trained model")
    parser.add_argument("--intermediate_layer_index", type=int, default=16,
                      help="First classification layer index (default: 16)")
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path {args.model_path} does not exist")
    data_path = "data/Depth2/WoS/alpaca_datasets/wos_test_data.json"
    system_prompt = '''You are a research assistant, your task is to categorize a research article by determining its domain and area. Your judgment will be based on the article's abstract and keywords, and you will use provided lists of domains and areas. You must strictly output the ID corresponding to your classification at each step.'''  # 保持原有prompt
    
    num_gpus = 1  # according your gpu number
    with Pool(num_gpus) as pool:
        pool.map(partial(inference_worker,
                        data_path=data_path,
                        model_path=args.model_path,
                        intermediate_layer_index=args.intermediate_layer_index),
                 range(num_gpus))
    
    all_results = []
    for rank in range(num_gpus):
        with open(f'./wos_sub_results/result_part_{rank}.json') as f:
            all_results.extend(json.load(f))
    metrics = evaluate_hierarchical(all_results)

    print(f"Joint ACC (L1+L2): {metrics['acc_joint']}")
    print(f"Micro-F1: {metrics['micro_f1']}")
    print(f"Macro-F1: {metrics['macro_f1']}")