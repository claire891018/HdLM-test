import json
import ast
from pathlib import Path
from typing import Any, Dict, List, Tuple


def is_ch3(code: str) -> bool:
    """
    判斷是否為 ch3
    ch3 定義：code == '3' 或以 '3.' 開頭
    """
    code = str(code).strip()
    return code == "3" or code.startswith("3.")


def split_codes(s: str) -> List[str]:
    if not s:
        return []
    return [c.strip() for c in str(s).split(",") if c.strip()]


def join_codes(codes: List[str]) -> str:
    # 去重 + 排序，保證 deterministic
    return ",".join(sorted(set(codes)))


def filter_codes(codes: List[str], mode: str) -> List[str]:
    if mode == "remove_ch3":
        return [c for c in codes if not is_ch3(c)]
    if mode == "only_ch3":
        return [c for c in codes if is_ch3(c)]
    raise ValueError(f"Unknown mode: {mode}")


# -----------------------------
# subtask parsing / rebuilding
# -----------------------------
def parse_subtask_dict(subtask_text: str) -> Tuple[Any, str]:
    """
    subtask_text 形如：
      Label list:
      { ...dict... }

      Answer:
      (可能還有其他文字)

    回傳：
      obj: dict 或 None
      template: 用 {DICT} 當佔位符的模板（若解析失敗則回傳原文）
    """
    if not subtask_text or "Label list:" not in subtask_text:
        return None, subtask_text

    try:
        _, rest = subtask_text.split("Label list:\n", 1)
        dict_str, tail = rest.split("\n\nAnswer:\n", 1)
        obj = ast.literal_eval(dict_str)  # 只解析 python dict literal
        template = "Label list:\n{DICT}\n\nAnswer:\n" + tail
        return obj, template
    except Exception:
        return None, subtask_text


def rebuild_subtask_text(template: str, obj: Any) -> str:
    if "{DICT}" not in template:
        return template
    return template.replace("{DICT}", str(obj))


def filter_subtask_obj(obj: Any, mode: str) -> Any:
    """
    obj 預期為：
      { parent_code: { child_code: "label [code]", ... }, ... }
    mode:
      - remove_ch3: 移除 parent 為 ch3 的整段，以及 child 為 ch3 的項目
      - only_ch3  : 只保留 parent 為 ch3 的整段，child 也只保留 ch3
    """
    if not isinstance(obj, dict):
        return obj

    new_obj: Dict[Any, Any] = {}
    for parent, children in obj.items():
        p = str(parent).strip()

        if mode == "remove_ch3" and is_ch3(p):
            continue
        if mode == "only_ch3" and not is_ch3(p):
            continue

        if isinstance(children, dict):
            new_children: Dict[Any, Any] = {}
            for child_code, label in children.items():
                c = str(child_code).strip()
                if mode == "remove_ch3" and is_ch3(c):
                    continue
                if mode == "only_ch3" and not is_ch3(c):
                    continue
                new_children[child_code] = label

            if new_children:
                new_obj[parent] = new_children
        else:
            # 如果 children 不是 dict，保守保留（但通常不會發生）
            new_obj[parent] = children

    return new_obj


def process_file(in_path: Path, out_path: Path, mode: str) -> Dict[str, Any]:
    """
    會做：
    1) assistant 依 mode 過濾
    2) think_1..think_5 依 mode 過濾
    3) subtask_1..subtask_5 依 mode 過濾（父節點/子節點）
    4) 保留原始順序（不會重排 new_data），但會「刪掉」 kept 之外的樣本
    5) 額外在每筆加上：
       - orig_index: 原本在檔案中的 index
       - filter_mode: remove_ch3 / only_ch3
       - filter_action: kept / removed (若 removed 則不寫入輸出檔；會寫在 index_log)
    6) 另存 index_log.json（記錄每個 orig_index 的結果與前後 labels）
    """
    data = json.loads(in_path.read_text(encoding="utf-8"))

    new_data: List[dict] = []
    index_log: List[dict] = []

    for orig_idx, item in enumerate(data):
        original_assistant = item.get("assistant", "")
        original_codes = split_codes(original_assistant)

        kept_codes = filter_codes(original_codes, mode)

        if not kept_codes:
            index_log.append(
                {
                    "orig_index": orig_idx,
                    "action": "removed",
                    "mode": mode,
                    "assistant_before": join_codes(original_codes),
                    "assistant_after": "",
                }
            )
            continue

        # kept
        new_item = dict(item)
        new_item["orig_index"] = orig_idx
        new_item["filter_mode"] = mode
        new_item["assistant"] = join_codes(kept_codes)

        # think_1..think_5
        for k in range(1, 6):
            key = f"think_{k}"
            new_item[key] = join_codes(filter_codes(split_codes(item.get(key, "")), mode))

        # subtask_1..subtask_5
        for k in range(1, 6):
            skey = f"subtask_{k}"
            obj, template = parse_subtask_dict(item.get(skey, ""))
            if obj is None:
                # 解析不到就原封不動（但通常都解析得到）
                continue
            obj2 = filter_subtask_obj(obj, mode)
            new_item[skey] = rebuild_subtask_text(template, obj2)

        new_data.append(new_item)

        index_log.append(
            {
                "orig_index": orig_idx,
                "action": "kept",
                "mode": mode,
                "assistant_before": join_codes(original_codes),
                "assistant_after": new_item["assistant"],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(new_data, ensure_ascii=False, indent=2), encoding="utf-8")

    log_path = out_path.with_suffix("")  # 去掉 .json
    log_path = log_path.parent / (log_path.name + "_index_log.json")
    log_path.write_text(json.dumps(index_log, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "log": str(log_path),
        "mode": mode,
        "total_in": len(data),
        "total_out": len(new_data),
        "removed": len(data) - len(new_data),
    }
    print(
        f"[OK] {in_path.name} -> {out_path.name} | mode={mode} | in={summary['total_in']} out={summary['total_out']} removed={summary['removed']}"
    )
    print(f"     index_log -> {log_path.name}")
    return summary


def main():
    # 原始資料夾
    src_base = Path("/home/jovyan/HdLM-test/data/Depth6/Codices_clean/alpaca_datasets")

    # 新輸出資料夾（你指定的）
    out_base = Path("/home/jovyan/HdLM-test/data/Depth6/Codices_filter_ch3/alpaca_datasets")
    out_base.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    for split in ["train", "val", "test"]:
        src = src_base / f"codices_{split}_depth6_multilabel_codes.json"

        # A) 移除 ch3
        all_summaries.append(
            process_file(
                src,
                out_base / f"codices_{split}_depth6_no_ch3.json",
                mode="remove_ch3",
            )
        )

        # B) 只保留 ch3
        all_summaries.append(
            process_file(
                src,
                out_base / f"codices_{split}_depth6_only_ch3.json",
                mode="only_ch3",
            )
        )

    # 另存總結
    (out_base / "_summary.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] Saved summary -> {out_base / '_summary.json'}")


if __name__ == "__main__":
    main()
