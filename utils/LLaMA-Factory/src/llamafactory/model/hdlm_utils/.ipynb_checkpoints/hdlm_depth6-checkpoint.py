# -*- coding: utf-8 -*-
"""
HdLM Depth6 (5 thought steps + final assistant)

Path suggestion:
  utils/LLaMA-Factory/src/llamafactory/model/hdlm_utils/hdlm_depth6.py

Design goals (match your Depth2 fixes):
- Find headers using input_ids (NOT labels)
- Header token ids do NOT include "\n\n" (robust to templates)
- safe_ce_loss for empty-mask safety
- Thought spans: thought_i -> subtask_i (if exists) else -> assistant
- Assistant span: assistant -> end (or until next <|eot_id|> if packed)
- Generation: use_thought_head = 1..5 selects corresponding head; 0 selects final head
"""

from __future__ import annotations

import re
import json
from typing import List, Tuple, Optional, Dict, Any

import torch
import torch.nn.functional as F
from torch import nn

from transformers import AutoTokenizer, LlamaPreTrainedModel, LlamaModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.cache_utils import StaticCache


# -----------------------------
# Utils
# -----------------------------
def safe_ce_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """
    logits: [N, V]
    labels: [N]
    If no valid tokens, return 0 loss tied to graph (so backward is safe).
    """
    valid = labels.ne(ignore_index)
    denom = valid.sum()
    if denom.item() == 0:
        return logits.sum() * 0.0

    loss = F.cross_entropy(logits, labels, ignore_index=ignore_index, reduction="sum")
    return loss / denom


def _find_subsequence_indices(sequence: torch.Tensor, subsequence: List[int]) -> List[int]:
    """
    Find all start indices where subsequence matches in a 1D tensor sequence.
    sequence: torch.LongTensor [seq_len]
    subsequence: List[int]
    """
    if not subsequence:
        return []
    sub = torch.tensor(subsequence, device=sequence.device, dtype=sequence.dtype)
    L = len(subsequence)
    out = []
    # naive scan (OK for moderate seq_len; called per batch)
    for i in range(0, sequence.numel() - L + 1):
        if torch.equal(sequence[i : i + L], sub):
            out.append(i)
    return out


def _parse_id_list(text: str) -> str:
    """
    Robustly parse something like:
      "2,4" or " 2 , 4 " or "ID: 2,4"
    Return "2,4" or "-1" if none.
    """
    # allow negative just in case, but you mostly use non-negative
    nums = re.findall(r"-?\d+", text)
    if not nums:
        return "-1"
    # if original contains commas, preserve multi; otherwise keep first
    if "," in text:
        # keep order as they appear in text
        return ",".join(nums)
    return nums[0]


# -----------------------------
# Depth6 HdLM
# -----------------------------
class Depth6_HdLMModel(LlamaPreTrainedModel):
    """
    5 thought steps + final assistant (Depth6 path)
    - thought_1..thought_5 are supervised by 5 intermediate heads
    - assistant is supervised by final head

    Args:
      thought_layer_indices: list[int] length 5 (e.g., [4, 8, 12, 16, 20])
      thought_loss_weights: list[float] length 5
      final_loss_weight: float
    """

    _tied_weights_keys = ["lm_head.weight"]

    def __init__(
        self,
        config,
        tokenizer_path: str,
        thought_layer_indices: Optional[List[int]] = None,   # len=5
        thought_loss_weights: Optional[List[float]] = None,  # len=5
        final_loss_weight: float = 1.0,
        record_losses: bool = False,
        has_subtask: bool = True,
    ):
        super().__init__(config)

        self.model = LlamaModel(config)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.vocab_size = config.vocab_size

        # final head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 5 intermediate heads
        self.has_subtask = has_subtask
        self.thought_layer_indices = thought_layer_indices or [None] * 5
        if len(self.thought_layer_indices) != 5:
            raise ValueError("thought_layer_indices must be length 5 for Depth6 (thought_1..thought_5).")

        self.thought_heads = nn.ModuleList()
        for _ in range(5):
            self.thought_heads.append(nn.Linear(config.hidden_size, config.vocab_size, bias=False))

        # loss weights
        if thought_loss_weights is None:
            thought_loss_weights = [1.0] * 5
        if len(thought_loss_weights) != 5:
            raise ValueError("thought_loss_weights must be length 5.")
        self.thought_loss_weights = thought_loss_weights
        self.final_loss_weight = final_loss_weight

        # recording
        self.record_losses = record_losses
        if self.record_losses:
            self.final_losses: List[float] = []
            self.thought_losses: List[List[float]] = [[] for _ in range(5)]

        # -------------------------
        # Header token ids (NO \n\n)
        # -------------------------
        self.thought_token_ids = [
            self.tokenizer.encode(f"<|start_header_id|>thought_{i}<|end_header_id|>", add_special_tokens=False)
            for i in range(1, 6)
        ]
        self.subtask_token_ids = [
            self.tokenizer.encode(f"<|start_header_id|>subtask_{i}<|end_header_id|>", add_special_tokens=False)
            for i in range(1, 6)
        ]
        self.assistant_token_ids = self.tokenizer.encode(
            "<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False
        )
        self.eot_token_id = self.tokenizer.encode("<|eot_id|>", add_special_tokens=False)
        # eot_token_id should be a single id for llama3 templates; but keep as list for subseq matching
        if isinstance(self.eot_token_id, list) and len(self.eot_token_id) == 1:
            self.eot_token_id = self.eot_token_id[0]
        elif isinstance(self.eot_token_id, list) and len(self.eot_token_id) > 1:
            # fallback: use the last token as eot marker; rarely happens
            self.eot_token_id = self.eot_token_id[-1]

        self.post_init()

    # ---- HF standard ----
    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def clone_lm_head_to_thought_heads(self):
        """
        Initialize thought heads from final head (recommended before training).
        """
        for i in range(5):
            self.thought_heads[i].weight.data = self.lm_head.weight.data.clone()

    # -----------------------------
    # Forward
    # -----------------------------
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        use_thought_head: int = 0,  # generation switch: 1..5 => thought_i, else final
        **kwargs,
    ):
        use_thought_head = kwargs.get("use_thought_head", use_thought_head)

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,  # we need intermediate layers
            return_dict=return_dict,
        )

        final_hidden_states = outputs[0]
        final_logits = self.lm_head(final_hidden_states).float()

        # intermediate logits (computed lazily below when needed)
        thought_logits_list: List[Optional[torch.Tensor]] = [None] * 5

        loss = None
        final_loss = None
        thought_losses: List[Optional[torch.Tensor]] = [None] * 5

        # -----------------------------
        # Loss computation
        # -----------------------------
        if labels is not None:
            batch_size = labels.size(0)

            # masks: [B, T]
            thought_masks = [torch.zeros_like(labels, dtype=torch.float32) for _ in range(5)]
            assistant_mask = torch.zeros_like(labels, dtype=torch.float32)

            # We must find headers on input_ids (labels may contain -100)
            for b in range(batch_size):
                seq = input_ids[b]

                # find occurrences (support packed samples)
                thought_starts = [_find_subsequence_indices(seq, self.thought_token_ids[i]) for i in range(5)]
                subtask_starts = [_find_subsequence_indices(seq, self.subtask_token_ids[i]) for i in range(5)]
                assistant_starts = _find_subsequence_indices(seq, self.assistant_token_ids)

                if not assistant_starts:
                    continue

                # For each occurrence k, define an end boundary for assistant segment:
                # end at next eot after assistant header, or end of sequence if missing
                for k, a_start in enumerate(assistant_starts):
                    a_content_start = a_start + len(self.assistant_token_ids)

                    # assistant segment end: next eot token id after a_content_start
                    tail = seq[a_content_start:]
                    eot_positions = (tail == self.eot_token_id).nonzero(as_tuple=False)
                    if eot_positions.numel() > 0:
                        a_end = a_content_start + int(eot_positions[0].item())
                    else:
                        a_end = seq.numel()

                    # mark assistant span
                    assistant_mask[b, a_content_start:a_end] = 1

                    # thought_i spans for this same occurrence k:
                    # [thought_i_end, subtask_i_start) if available else [thought_i_end, assistant_start)
                    for i in range(5):
                        if len(thought_starts[i]) <= k:
                            continue
                        t_start = thought_starts[i][k]
                        t_content_start = t_start + len(self.thought_token_ids[i])

                        # prefer paired subtask_i start
                        if self.has_subtask and len(subtask_starts[i]) > k:
                            s_start = subtask_starts[i][k]
                            if s_start > t_content_start:
                                thought_masks[i][b, t_content_start:s_start] = 1
                        else:
                            # fallback: until assistant header
                            if a_start > t_content_start:
                                thought_masks[i][b, t_content_start:a_start] = 1

            # ---- compute thought losses ----
            loss_f = None  # not used; we use safe_ce_loss

            # Thought heads (only if layer index is provided)
            for i in range(5):
                layer_idx = self.thought_layer_indices[i]
                if layer_idx is None:
                    continue

                hs = outputs.hidden_states[layer_idx]
                thought_logits = self.thought_heads[i](hs)  # [B, T, V]
                thought_logits_list[i] = thought_logits

                shift_logits = thought_logits[..., :-1, :].contiguous()
                masked_labels = torch.where(thought_masks[i] > 0, labels, torch.tensor(-100, device=labels.device))
                shift_labels = masked_labels[..., 1:].contiguous()

                thought_losses[i] = safe_ce_loss(
                    shift_logits.view(-1, self.vocab_size),
                    shift_labels.view(-1).to(shift_logits.device),
                )

            # ---- compute final loss ----
            shift_final_logits = final_logits[..., :-1, :].contiguous()
            masked_assistant_labels = torch.where(assistant_mask > 0, labels, torch.tensor(-100, device=labels.device))
            shift_assistant_labels = masked_assistant_labels[..., 1:].contiguous()

            final_loss = safe_ce_loss(
                shift_final_logits.view(-1, self.vocab_size),
                shift_assistant_labels.view(-1).to(shift_final_logits.device),
            )

            # ---- total loss ----
            total = final_loss * float(self.final_loss_weight)
            for i in range(5):
                if thought_losses[i] is not None:
                    total = total + thought_losses[i] * float(self.thought_loss_weights[i])
            loss = total

            if self.record_losses:
                self.final_losses.append(float(final_loss.detach().cpu().item()))
                for i in range(5):
                    v = thought_losses[i]
                    self.thought_losses[i].append(float(v.detach().cpu().item()) if v is not None else 0.0)

        # -----------------------------
        # Choose logits for generation
        # -----------------------------
        if use_thought_head in (1, 2, 3, 4, 5):
            idx = use_thought_head - 1
            layer_idx = self.thought_layer_indices[idx]
            if layer_idx is None:
                logits = final_logits
            else:
                if thought_logits_list[idx] is None:
                    hs = outputs.hidden_states[layer_idx]
                    thought_logits_list[idx] = self.thought_heads[idx](hs)
                logits = thought_logits_list[idx].float()
        else:
            logits = final_logits

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    # -----------------------------
    # Generation hook
    # -----------------------------
    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        use_thought_head = kwargs.get("use_thought_head", 0)

        if past_key_values is not None:
            if inputs_embeds is not None:
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        if inputs_embeds is not None and cache_position is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

        if isinstance(past_key_values, StaticCache) and attention_mask is not None and attention_mask.ndim == 2:
            if model_inputs["inputs_embeds"] is not None:
                batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
                device = model_inputs["inputs_embeds"].device
            else:
                batch_size, sequence_length = model_inputs["input_ids"].shape
                device = model_inputs["input_ids"].device

            dtype = self.lm_head.weight.dtype
            min_dtype = torch.finfo(dtype).min

            attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
                attention_mask=attention_mask,
                sequence_length=sequence_length,
                target_length=past_key_values.get_max_length(),
                dtype=dtype,
                device=device,
                min_dtype=min_dtype,
                cache_position=cache_position,
                batch_size=batch_size,
            )

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "use_thought_head": use_thought_head,
            }
        )
        return model_inputs

    # -----------------------------
    # Simple multi-step chat helper
    # -----------------------------
    @torch.no_grad()
    def chat_depth6(
        self,
        tokenizer,
        query: str,
        system_prompt: str,
        subtask_texts: Optional[List[str]] = None,
        max_length: Optional[int] = None,
        max_new_tokens: int = 64,
        num_beams: int = 1,
        do_sample: bool = False,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        temperature: float = 1.0,
        logits_processor=None,
        eos_token_id=None,
        **kwargs,
    ) -> Dict[str, str]:
        """
        Depth6 inference template:
          system -> user(query) -> thought_1 -> subtask_1 -> ... -> thought_5 -> subtask_5 -> assistant

        subtask_texts:
          list length 5, already-built prompts for subtask_1..5
          If None, subtask blocks will be empty strings (still valid for generation).
        """
        if subtask_texts is None:
            subtask_texts = [""] * 5
        if len(subtask_texts) != 5:
            raise ValueError("subtask_texts must be length 5 (subtask_1..subtask_5).")

        # default eos: llama3 uses [128001, 128009] in your scripts
        if eos_token_id is None:
            eos_token_id = [128001, 128009]

        input_text = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            + system_prompt
            + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            + query
            + "<|eot_id|>"
        )

        outputs: Dict[str, str] = {}

        # sequential thoughts
        for i in range(1, 6):
            input_text += f"<|start_header_id|>thought_{i}<|end_header_id|>\n\n"
            input_ids = tokenizer.encode(input_text, return_tensors="pt", add_special_tokens=False).to(self.device)
            attention_mask = torch.ones_like(input_ids, device=self.device)

            gen = self.generate(
                use_thought_head=i,
                input_ids=input_ids,
                attention_mask=attention_mask,
                pad_token_id=tokenizer.eos_token_id,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                logits_processor=logits_processor,
                eos_token_id=eos_token_id,
                **kwargs,
            )

            raw = tokenizer.decode(gen[0][len(input_ids[0]) :], skip_special_tokens=False).split("<|eot_id|>")[0]
            label = _parse_id_list(raw)
            outputs[f"thought_{i}"] = label

            # append thought + subtask_i
            input_text += f"{label}<|eot_id|><|start_header_id|>subtask_{i}<|end_header_id|>\n\n"
            input_text += f"{subtask_texts[i-1]}<|eot_id|>"

        # final assistant
        input_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        input_ids = tokenizer.encode(input_text, return_tensors="pt", add_special_tokens=False).to(self.device)
        attention_mask = torch.ones_like(input_ids, device=self.device)

        gen = self.generate(
            use_thought_head=0,
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            logits_processor=logits_processor,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        raw = tokenizer.decode(gen[0][len(input_ids[0]) :], skip_special_tokens=True)
        outputs["assistant"] = raw.strip()
        return outputs
