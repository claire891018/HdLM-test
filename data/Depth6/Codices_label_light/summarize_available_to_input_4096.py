# data/Depth6/Codices_clean/summarize_available_to_input_4096.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt

# ===== Config =====
DATA_PATH = Path("data/Depth6/Codices_clean/alpaca_datasets/codices_train_depth6_multilabel_codes.json")
TOKENIZER_PATH = "/workspace/HdLM/exp/hdlm_codices_depth6_clean"

CUTOFF = 4096        # 你目前的 cutoff
SAFETY = 64          # 安全邊界（避免邊界誤差）
TARGET = CUTOFF - SAFETY

BIN_SIZE = 200       # available 分桶
TOPK = 50            # 最極端樣本數（available 最小）
OUT_DIR = Path("data/Depth6/Codices_clean/available_input_summary_4096")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===== LLaMA3 header serialization (match your training) =====
BEGIN = "<|begin_of_text|>"
EOT = "<|eot_id|>"

def seg(role, content, eot=True):
    content = content or ""
    if eot:
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}{EOT}"
    else:
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}"

def count(tok, s):
    return len(tok.encode(s, add_special_tokens=False))

def build_prompt(item, include):
    parts = [BEGIN]
    if "system" in include:
        parts.append(seg("system", item.get("system", "")))
    if "input" in include:
        parts.append(seg("user", item.get("input", "")))
    for i in range(1, 6):
        if f"thought_{i}" in include:
            parts.append(seg(f"thought_{i}", item.get(f"think_{i}", "")))
        if f"subtask_{i}" in include:
            parts.append(seg(f"subtask_{i}", item.get(f"subtask_{i}", "")))
    if "assistant" in include:
        parts.append(seg("assistant", item.get("assistant", ""), eot=False))
    return "".join(parts)

def q(x, p):
    return float(np.percentile(x, p))

def safe_percentile(x, p):
    x = np.asarray(x)
    return float(np.percentile(x, p)) if x.size > 0 else np.nan

def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    full_keys = (
        ["system", "input"]
        + [f"thought_{i}" for i in range(1, 6)]
        + [f"subtask_{i}" for i in range(1, 6)]
        + ["assistant"]
    )

    rows = []
    for idx, item in enumerate(tqdm(data, desc="computing tokens")):
        full = build_prompt(item, full_keys)
        total_tokens = count(tok, full)

        input_only = build_prompt(item, ["system", "input"])
        input_tokens = count(tok, input_only)

        other_tokens = total_tokens - input_tokens
        available_input = TARGET - other_tokens  # 真正能留給 input 的 token 空間（含 safety）

        # 若 available < input，表示 input 需要被裁切；若 available<0，表示連 input header 都不夠
        input_trunc_need = max(0, input_tokens - max(0, available_input))

        rows.append({
            "sample_id": idx,
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "other_prompt_tokens": other_tokens,
            "available_input_tokens": available_input,
            "need_truncate_input_tokens": input_trunc_need,
            "is_structural_overflow": available_input < 0,  # ✅ 新增：available<0
        })

    df = pd.DataFrame(rows)

    # ===== 0) 統計 available_input_tokens < 0 的數量 =====
    neg_mask = df["available_input_tokens"] < 0
    n_neg = int(neg_mask.sum())
    ratio_neg = n_neg / len(df) * 100 if len(df) > 0 else 0.0
    neg_min = df.loc[neg_mask, "available_input_tokens"].min() if n_neg > 0 else None

    # ===== 1) 每筆對照檔（檔名固定）=====
    pairs_path = OUT_DIR / "pairs_input_vs_available.csv"
    df.to_csv(pairs_path, index=False, encoding="utf-8")
    print(f"[OK] saved: {pairs_path}")

    # ===== 2) 依 available 分桶統計（檔名固定）=====
    # bins 覆蓋所有 available 值（含負值）
    min_av = int(np.floor(df["available_input_tokens"].min() / BIN_SIZE) * BIN_SIZE)
    max_av = int(np.ceil(df["available_input_tokens"].max() / BIN_SIZE) * BIN_SIZE)
    if min_av == max_av:
        max_av = min_av + BIN_SIZE

    bins = list(range(min_av, max_av + BIN_SIZE, BIN_SIZE))
    labels = [f"[{b},{b+BIN_SIZE})" for b in bins[:-1]]

    df["available_bin"] = pd.cut(
        df["available_input_tokens"],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True
    )

    # observed=False：保留舊行為、消除 FutureWarning
    g = df.groupby("available_bin", dropna=False, observed=False)

    summary = g.agg(
        count=("sample_id", "count"),
        avail_min=("available_input_tokens", "min"),
        avail_mean=("available_input_tokens", "mean"),
        avail_p50=("available_input_tokens", "median"),
        avail_p95=("available_input_tokens", lambda x: safe_percentile(x, 95)),
        avail_p99=("available_input_tokens", lambda x: safe_percentile(x, 99)),
        input_mean=("input_tokens", "mean"),
        input_p50=("input_tokens", "median"),
        input_p95=("input_tokens", lambda x: safe_percentile(x, 95)),
        input_p99=("input_tokens", lambda x: safe_percentile(x, 99)),
        trunc_rate=("need_truncate_input_tokens", lambda x: float(np.mean(np.asarray(x) > 0)) if len(x) > 0 else np.nan),
        trunc_mean=("need_truncate_input_tokens", "mean"),
        trunc_p95=("need_truncate_input_tokens", lambda x: safe_percentile(x, 95)),
        trunc_p99=("need_truncate_input_tokens", lambda x: safe_percentile(x, 99)),
        overflow_rate=("is_structural_overflow", lambda x: float(np.mean(np.asarray(x, dtype=bool))) if len(x) > 0 else np.nan),
    ).reset_index()

    # 移除空 bin（count=0）
    summary = summary[summary["count"] > 0].copy()

    summary_path = OUT_DIR / "summary_by_available_bins.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"[OK] saved: {summary_path}")

    # ===== 3) 極端樣本 Top-K（檔名固定）=====
    topk_df = df.sort_values("available_input_tokens", ascending=True).head(TOPK)
    topk_path = OUT_DIR / f"top{TOPK}_smallest_available.csv"
    topk_df.to_csv(topk_path, index=False, encoding="utf-8")
    print(f"[OK] saved: {topk_path}")

    # ===== 4) 數字總覽（終端機輸出）=====
    av = df["available_input_tokens"].to_numpy()
    inp = df["input_tokens"].to_numpy()
    oth = df["other_prompt_tokens"].to_numpy()
    trunc = df["need_truncate_input_tokens"].to_numpy()

    print("\n===== Overall (cutoff=4096, target=cutoff-safety) =====")
    print(f"TARGET={TARGET} (CUTOFF={CUTOFF} SAFETY={SAFETY})  BIN_SIZE={BIN_SIZE}")
    print(f"samples={len(df)}")
    print(f"other_prompt_tokens:    min={oth.min():.0f} p50={q(oth,50):.0f} p95={q(oth,95):.0f} p99={q(oth,99):.0f} max={oth.max():.0f}")
    print(f"available_input_tokens: min={av.min():.0f} p50={q(av,50):.0f} p95={q(av,95):.0f} p99={q(av,99):.0f} max={av.max():.0f}")
    print(f"input_tokens:           min={inp.min():.0f} p50={q(inp,50):.0f} p95={q(inp,95):.0f} p99={q(inp,99):.0f} max={inp.max():.0f}")
    print(f"truncate_needed:        rate={(trunc>0).mean()*100:.2f}% mean={trunc.mean():.1f} p95={q(trunc,95):.0f} p99={q(trunc,99):.0f} max={trunc.max():.0f}")

    print("\n===== available_input_tokens < 0 (structural overflow) =====")
    print(f"count = {n_neg}")
    print(f"ratio = {ratio_neg:.2f}%")
    print(f"most negative value = {neg_min:.0f}" if neg_min is not None else "most negative value = N/A")

    # =========================
    # Visualization (PNG)
    # =========================

    # (A) Histogram: input vs other_prompt
    fig = plt.figure(figsize=(10, 5))
    plt.hist(df["input_tokens"], bins=60, alpha=0.7, label="input_tokens")
    plt.hist(df["other_prompt_tokens"], bins=60, alpha=0.7, label="other_prompt_tokens")
    plt.xlabel("Tokens")
    plt.ylabel("Count")
    plt.title("Distribution: input_tokens vs other_prompt_tokens")
    plt.legend()
    outA = OUT_DIR / "hist_input_vs_other.png"
    plt.tight_layout()
    plt.savefig(outA, dpi=200)
    plt.close(fig)

    # (B) Histogram: available_input_tokens with thresholds
    fig = plt.figure(figsize=(10, 5))
    plt.hist(df["available_input_tokens"], bins=60)
    plt.axvline(0, linestyle="--", label="0")
    plt.axvline(500, linestyle="--", label="500")
    plt.axvline(1000, linestyle="--", label="1000")
    plt.axvline(1500, linestyle="--", label="1500")
    plt.xlabel("Available tokens for input (TARGET - other_prompt_tokens)")
    plt.ylabel("Count")
    plt.title(f"Distribution: available_input_tokens (cutoff={CUTOFF}, safety={SAFETY}, target={TARGET})")
    plt.legend()
    outB = OUT_DIR / "hist_available_input_tokens.png"
    plt.tight_layout()
    plt.savefig(outB, dpi=200)
    plt.close(fig)

    # (C) CDF: other_prompt_tokens (structural overhead)
    x = np.sort(df["other_prompt_tokens"].to_numpy())
    y = np.arange(1, len(x) + 1) / len(x)
    fig = plt.figure(figsize=(8, 5))
    plt.plot(x, y)
    for v, name in [(q(x,95), "p95"), (q(x,99), "p99"), (x.max(), "max")]:
        plt.axvline(v, linestyle="--", label=f"{name}={v:.0f}")
    plt.xlabel("other_prompt_tokens")
    plt.ylabel("CDF")
    plt.title("CDF: other_prompt_tokens (right tail = overhead risk)")
    plt.legend()
    outC = OUT_DIR / "cdf_other_prompt_tokens.png"
    plt.tight_layout()
    plt.savefig(outC, dpi=200)
    plt.close(fig)

    # (D) Scatter: available_input_tokens vs input_tokens
    # ✅ available<0 的點用紅色標出
    fig = plt.figure(figsize=(7, 6))
    ok = df[~neg_mask]
    bad = df[neg_mask]

    plt.scatter(ok["available_input_tokens"], ok["input_tokens"], s=8, label="available>=0")
    if len(bad) > 0:
        plt.scatter(bad["available_input_tokens"], bad["input_tokens"], s=12, label="available<0", color="red")

    lo = min(df["available_input_tokens"].min(), df["input_tokens"].min())
    hi = max(df["available_input_tokens"].max(), df["input_tokens"].max())
    plt.plot([lo, hi], [lo, hi], linestyle="--", label="y=x (needs trunc above)")
    plt.xlabel("available_input_tokens")
    plt.ylabel("input_tokens")
    plt.title("Scatter: available_input_tokens vs input_tokens (red=structural overflow)")
    plt.legend()
    outD = OUT_DIR / "scatter_available_vs_input.png"
    plt.tight_layout()
    plt.savefig(outD, dpi=200)
    plt.close(fig)

    # (E) Top-K worst cases bar: input vs available (clipped>=0)
    worst = topk_df.sort_values("available_input_tokens", ascending=True).copy()
    fig = plt.figure(figsize=(12, 5))
    xidx = np.arange(len(worst))
    plt.bar(xidx, worst["input_tokens"].to_numpy(), alpha=0.7, label="input_tokens")
    plt.bar(xidx, np.maximum(worst["available_input_tokens"].to_numpy(), 0), alpha=0.7,
            label="available_input_tokens (clipped>=0)")
    plt.xlabel(f"Worst {TOPK} samples (sorted by smallest available)")
    plt.ylabel("Tokens")
    plt.title(f"Top-{TOPK} Worst Cases: input vs available (cutoff={CUTOFF})")
    plt.legend()
    outE = OUT_DIR / f"top{TOPK}_worst_cases_bar.png"
    plt.tight_layout()
    plt.savefig(outE, dpi=200)
    plt.close(fig)

    print("\n[OK] Plots saved:")
    print(f" - {outA}")
    print(f" - {outB}")
    print(f" - {outC}")
    print(f" - {outD}")
    print(f" - {outE}")
    print("\n[Done]")

if __name__ == "__main__":
    main()
