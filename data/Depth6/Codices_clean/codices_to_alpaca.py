import json
from pathlib import Path
import pandas as pd

# ========== Prompts ==========
SYS_PROMPT = (
    "You are an AI assistant who is very familiar with hierarchical classification. "
    "Your task is to analyze the provided legal case summary and determine its category step by step. "
    "You must strictly output the ID(s) corresponding to your classification at each step. "
    "If multiple labels apply, output multiple IDs separated by commas with no spaces."
)

USER_PROMPT = (
    "### Text:\n{text}\n\n"
    "### Task\n"
    "Based on the above context, select the most appropriate option ID(s) from the list of labels.\n\n"
    "Label list:\n{label_list}\n\n"
    "Answer:\n"
)

SUBTASK_PROMPT = (
    "Label list:\n{label_list}\n\n"
    "Answer:\n"
)

# ------------------------------------------------
# Load code -> label
# ------------------------------------------------
def load_code2label(thesaurus_csv: Path) -> dict:
    df = pd.read_csv(thesaurus_csv)
    df["code"] = df["code"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    return dict(zip(df["code"], df["label"]))

# ------------------------------------------------
# Load taxonomy: parent -> [children_code]
# format: Root\t1\t2\t3... or 5.3\t5.3.1\t5.3.2...
# ------------------------------------------------
def load_children_from_taxonomy(taxonomy_path: Path) -> dict:
    children = {}
    for line in taxonomy_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) >= 2:
            children[parts[0]] = parts[1:]
    return children

# ------------------------------------------------
# leaf code -> prefixes (code path)
# e.g. 5.3.13.27.1 -> ["5","5.3","5.3.13","5.3.13.27","5.3.13.27.1"]
# and clamp to max_depth
# ------------------------------------------------
def code_to_prefixes(leaf_code: str, max_depth: int = 6):
    parts = [p for p in str(leaf_code).strip().split(".") if p]
    return [".".join(parts[: i + 1]) for i in range(min(len(parts), max_depth))]

def build_label_list_by_codes(parent_code: str, children: dict, code2label: dict):
    """
    return dict keyed by *child_code* (NOT local integer id)
    { "3.9": "Rule of law [3.9]", "3.10": "Certainty of the law [3.10]" ... }
    """
    kids = children.get(parent_code, [])
    out = {}
    for c in kids:
        name = code2label.get(c, c)
        out[c] = f"{name} [{c}]"
    return out

# ------------------------------------------------
# Main conversion
# Output fields:
#   system, input,
#   think_1..think_5: comma-separated codes at that depth (multi-label union)
#   subtask_1..subtask_5: dict keyed by parent_code -> {child_code: label}
#   assistant: comma-separated *original leaf codes* (aligned with input labels)
# ------------------------------------------------
def convert_split_to_alpaca_depth6_codes(
    split_json: Path,
    out_json: Path,
    children: dict,
    code2label: dict,
    max_depth: int = 6,
):
    data = json.loads(split_json.read_text(encoding="utf-8"))
    alpaca = []

    # Root candidates shown in input
    root_list = build_label_list_by_codes("Root", children, code2label)
    root_list_str = str(root_list)

    for item in data:
        text = item.get("text", "")
        labels = item.get("labels", [])
        if not text or not labels:
            continue

        # Build per-label prefix paths
        traces = []
        for leaf in labels:
            prefixes = code_to_prefixes(leaf, max_depth=max_depth)
            if not prefixes:
                continue
            # Also ensure this path is valid in taxonomy edges as far as possible
            valid = True
            # Root -> prefixes[0]
            if prefixes[0] not in children.get("Root", []):
                valid = False
            else:
                for i in range(1, len(prefixes)):
                    parent = prefixes[i - 1]
                    child = prefixes[i]
                    if child not in children.get(parent, []):
                        valid = False
                        break
            if valid:
                traces.append((leaf, prefixes))

        if not traces:
            continue

        # think_k: union of codes at each depth (k=1..5)
        think = [""] * (max_depth - 1)
        for k in range(1, max_depth):  # k=1..5
            s = set()
            for _, prefixes in traces:
                if len(prefixes) >= k:
                    s.add(prefixes[k - 1])  # code at depth k
            think[k - 1] = ",".join(sorted(s)) if s else ""

        # subtask_k: show candidates conditioned on the selected parent(s) at that depth
        subtask = [""] * (max_depth - 1)
        for k in range(1, max_depth):  # k=1..5, subtask_k lists children of parents at depth k
            parent_codes = set()
            for _, prefixes in traces:
                if len(prefixes) >= k:
                    parent_codes.add(prefixes[k - 1])

            obj = {}
            for p in sorted(parent_codes):
                obj[p] = build_label_list_by_codes(p, children, code2label)
            subtask[k - 1] = SUBTASK_PROMPT.format(label_list=str(obj))

        # assistant: aligned with original labels (leaf codes), comma-separated
        assistant = ",".join(sorted(set(leaf for leaf, _ in traces)))

        record = {
            "system": SYS_PROMPT,
            "input": USER_PROMPT.format(text=text, label_list=root_list_str),
            "assistant": assistant,
        }
        for i in range(max_depth - 1):
            record[f"think_{i+1}"] = think[i]
            record[f"subtask_{i+1}"] = subtask[i]

        alpaca.append(record)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(alpaca, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {split_json.name} -> {out_json} | samples={len(alpaca)}")

def main():
    base = Path("/workspace/HdLM/data/Depth6/Codices_clean")
    taxonomy = base / "codices.taxonomy"
    thesaurus = base / "systematic_thesaurus.csv"

    out_dir = base / "alpaca_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    code2label = load_code2label(thesaurus)
    children = load_children_from_taxonomy(taxonomy)

    # debug dumps
    (base / "code2label.json").write_text(json.dumps(code2label, ensure_ascii=False, indent=2), encoding="utf-8")
    (base / "children.json").write_text(json.dumps(children, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved code2label.json / children.json to {base}")

    for split in ["train", "val", "test"]:
        convert_split_to_alpaca_depth6_codes(
            base / f"{split}_split.json",
            out_dir / f"codices_{split}_depth6_multilabel_codes.json",
            children,
            code2label,
            max_depth=6,
        )

if __name__ == "__main__":
    main()
