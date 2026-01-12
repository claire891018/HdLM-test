import json, torch
from transformers import AutoTokenizer

model_path = "/exp/hdlm_codices_d3_1b_k12"  # 換成你的
data_path  = "data/Depth3/Codices/alpaca_datasets/codices_test_depth3_multilabel_codes.json"

tok = AutoTokenizer.from_pretrained(model_path)

# 你 inference 用的是 first_thought / second_thought / subtask_1 / subtask_2 / assistant
headers = {
  "first_thought": tok.encode("<|start_header_id|>first_thought<|end_header_id|>", add_special_tokens=False),
  "second_thought": tok.encode("<|start_header_id|>second_thought<|end_header_id|>", add_special_tokens=False),
  "subtask_1": tok.encode("<|start_header_id|>subtask_1<|end_header_id|>", add_special_tokens=False),
  "subtask_2": tok.encode("<|start_header_id|>subtask_2<|end_header_id|>", add_special_tokens=False),
  "assistant": tok.encode("<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False),
}

def find(seq, sub):
    if not sub: return []
    L=len(sub)
    out=[]
    for i in range(len(seq)-L+1):
        if seq[i:i+L]==sub:
            out.append(i)
    return out

x = json.load(open(data_path,"r",encoding="utf-8"))

# 隨便抽幾筆看
for idx in [0,1,2,3,4,5,6,7,8,9]:
    item = x[idx]
    text = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + item["system"] + "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n" + item["input"] + "<|eot_id|>"
        "<|start_header_id|>first_thought<|end_header_id|>\n\n" + item.get("think_1","") + "<|eot_id|>"
        "<|start_header_id|>subtask_1<|end_header_id|>\n\n" + item.get("subtask_1","") + "<|eot_id|>"
        "<|start_header_id|>second_thought<|end_header_id|>\n\n" + item.get("think_2","") + "<|eot_id|>"
        "<|start_header_id|>subtask_2<|end_header_id|>\n\n" + item.get("subtask_2","") + "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n" + item.get("assistant","") + "<|eot_id|>"
    )
    ids = tok.encode(text, add_special_tokens=False)
    print("==== idx", idx, "len", len(ids))
    for k,v in headers.items():
        pos = find(ids, v)
        print(k, pos[:3])
