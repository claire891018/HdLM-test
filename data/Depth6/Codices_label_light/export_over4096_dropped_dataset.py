import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

# ========= 設定 =========
BASE = Path("/workspace/HdLM/data/Depth6/Codices_clean/alpaca_datasets")

SPLITS = {
    "train": BASE / "codices_train_depth6_multilabel_codes.json",
    "val":   BASE / "codices_val_depth6_multilabel_codes.json",
    "test":  BASE / "codices_test_depth6_multilabel_codes.json",
}

TOKENIZER_PATH = "/workspace/HdLM/exp/hdlm_codices_depth6_clean"  # 或 base model
CUTOFF = 4096

OUT_DIR = Path("/workspace/HdLM/data/Depth6/Codices_clean/alpaca_datasets_tok4096")
# 會輸出：
#  - codices_{split}_depth6_multilabel_codes_tok4096_kept.json
#  - codices_{split}_depth6_multilabel_codes_tok4096_dropped.json
#  - codices_{split}_tok4096_dropped_index.jsonl
#  - summary_tok4096.json

# ========= Header template（必須與訓練一致） =========
def build_full_prompt(item: dict) -> str:
    text = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        + item.get("system", "")
        + "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        + item.get("input", "")
        + "<|eot_id|>"
    )

    for i in range(1, 6):
        text += (
            f"<|start_header_id|>thought_{i}<|end_header_id|>\n\n"
            + item.get(f"think_{i}", "")
            + "<|eot_id|>"
            f"<|start_header_id|>subtask_{i}<|end_header_id|>\n\n"
            + item.get(f"subtask_{i}", "")
            + "<|eot_id|>"
        )

    text += (
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        + item.get("assistant", "")
    )
    return text


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"cutoff": CUTOFF, "tokenizer": TOKENIZER_PATH, "splits": {}}

    for split, ds_path in SPLITS.items():
        data = json.loads(ds_path.read_text(encoding="utf-8"))
        kept, dropped = [], []
        token_list = []

        dropped_index_path = OUT_DIR / f"codices_{split}_tok4096_dropped_index.jsonl"
        fout = dropped_index_path.open("w", encoding="utf-8")

        for idx, item in enumerate(tqdm(data, desc=f"filter {split}")):
            prompt = build_full_prompt(item)
            n = count_tokens(tokenizer, prompt)
            token_list.append(n)

            if n > CUTOFF:
                dropped.append(item)
                # 另外輸出索引+token，方便你回查原資料
                fout.write(json.dumps({"idx": idx, "total_tokens": n}, ensure_ascii=False) + "\n")
            else:
                kept.append(item)

        fout.close()

        arr = np.array(token_list, dtype=np.int32)

        split_stats = {
            "input_path": str(ds_path),
            "samples_total": int(len(arr)),
            "samples_kept": int(len(kept)),
            "samples_dropped": int(len(dropped)),
            "dropped_ratio_pct": float((len(dropped) / max(1, len(arr))) * 100.0),
            "min": int(arr.min()) if len(arr) else 0,
            "mean": float(arr.mean()) if len(arr) else 0.0,
            "p95": float(np.percentile(arr, 95)) if len(arr) else 0.0,
            "p99": float(np.percentile(arr, 99)) if len(arr) else 0.0,
            "max": int(arr.max()) if len(arr) else 0,
            "over_4096": int((arr > CUTOFF).sum()) if len(arr) else 0,
            "dropped_index_jsonl": str(dropped_index_path),
        }

        kept_path = OUT_DIR / f"codices_{split}_depth6_multilabel_codes_tok4096_kept.json"
        dropped_path = OUT_DIR / f"codices_{split}_depth6_multilabel_codes_tok4096_dropped.json"
        write_json(kept_path, kept)
        write_json(dropped_path, dropped)

        split_stats["kept_path"] = str(kept_path)
        split_stats["dropped_path"] = str(dropped_path)

        summary["splits"][split] = split_stats

        print(f"\n===== {split.upper()} =====")
        print(f"total   : {split_stats['samples_total']}")
        print(f"kept    : {split_stats['samples_kept']}")
        print(f"dropped : {split_stats['samples_dropped']} ({split_stats['dropped_ratio_pct']:.2f}%)")
        print(f"min/mean/p95/p99/max = {split_stats['min']}/{split_stats['mean']:.1f}/{split_stats['p95']:.0f}/{split_stats['p99']:.0f}/{split_stats['max']}")

    summary_path = OUT_DIR / "summary_tok4096.json"
    write_json(summary_path, summary)
    print(f"\n[OK] Saved summary: {summary_path}")
    print(f"[OK] Output dir    : {OUT_DIR}")


if __name__ == "__main__":
    main()
