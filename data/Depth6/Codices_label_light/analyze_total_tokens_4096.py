import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

# ========= 設定 =========
BASE = Path("/workspace/HdLM/data/Depth6/Codices_clean/alpaca_datasets")
TOKENIZER_PATH = "/workspace/HdLM/exp/hdlm_codices_depth6_clean"  # 或 base model
CUTOFF = 4096

SPLITS = {
    "train": BASE / "codices_train_depth6_multilabel_codes.json",
    "val":   BASE / "codices_val_depth6_multilabel_codes.json",
    "test":  BASE / "codices_test_depth6_multilabel_codes.json",
}

# ========= Header template（與訓練一致） =========
def build_full_prompt(item: dict) -> str:
    text = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        + item["system"]
        + "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        + item["input"]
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


# ========= 主程式 =========
def analyze_split(name: str, path: Path, tokenizer):
    data = json.loads(path.read_text(encoding="utf-8"))
    tokens = []

    for item in tqdm(data, desc=f"counting {name}"):
        prompt = build_full_prompt(item)
        tokens.append(count_tokens(tokenizer, prompt))

    arr = np.array(tokens)

    stats = {
        "split": name,
        "samples": len(arr),
        "min": int(arr.min()),
        "mean": float(arr.mean()),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "over_4096": int((arr > CUTOFF).sum()),
        "over_4096_ratio": float((arr > CUTOFF).mean() * 100),
    }

    return stats, pd.DataFrame({
        "split": name,
        "total_tokens": arr,
        "over_4096": arr > CUTOFF,
    })


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_PATH,
        use_fast=True
    )

    all_stats = []
    all_rows = []

    for name, path in SPLITS.items():
        stats, df = analyze_split(name, path, tokenizer)
        all_stats.append(stats)
        all_rows.append(df)

        # terminal summary
        print(f"\n===== {name.upper()} =====")
        print(f"samples        : {stats['samples']}")
        print(f"min / mean / p95 / p99 / max")
        print(f"{stats['min']} / {stats['mean']:.1f} / {stats['p95']:.0f} / {stats['p99']:.0f} / {stats['max']}")
        print(f"> {CUTOFF} tokens : {stats['over_4096']} ({stats['over_4096_ratio']:.2f}%)")

    # save CSV
    out_dir = BASE.parent / "total_token_analysis_4096"
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(all_stats).to_csv(out_dir / "summary_by_split.csv", index=False)
    pd.concat(all_rows, ignore_index=True).to_csv(out_dir / "per_sample_tokens.csv", index=False)

    print(f"\n[OK] saved to {out_dir}")


if __name__ == "__main__":
    main()
