from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaPreTrainedModel, LlamaConfig, DynamicCache, StaticCache, Cache, \
    LlamaModel
from transformers import AutoTokenizer, LlamaForCausalLM
import inspect
import math
import copy
import os
import time
import json
import warnings
from collections import defaultdict
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask, \
    _prepare_4d_causal_attention_mask_for_sdpa
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.utils import (
    logging,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

from .hdlm_prompts import (
    esc_subtask1_prompt,
    esc_subtask2_prompt,
    dbp_subtask_prompt,
    id2strategy,
    Label1,
    Label2,
    Label3,
)


class Depth3_HdLMModel(LlamaPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config, tokenizer_path,first_layer_index=None, second_layer_index=None,
                 final_loss_weight=1, first_loss_weight=1, second_loss_weight=1,
                 record_losses=False):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if first_layer_index is not None:
            self.first_layer_index = first_layer_index
            self.first_lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.first_layer_index = None

        if second_layer_index is not None:
            self.second_layer_index = second_layer_index
            self.second_lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.second_layer_index = None

        self.final_loss_weight = final_loss_weight
        self.first_loss_weight = first_loss_weight
        self.second_loss_weight = second_loss_weight
        self.record_losses = record_losses

        if self.record_losses:
            self.final_losses = []
            self.first_losses = []
            self.second_losses = []

        self.first_thought_token_ids = self.tokenizer.encode(
            "<|start_header_id|>first_thought<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        self.second_thought_token_ids = self.tokenizer.encode(
            "<|start_header_id|>second_thought<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        self.assistant_token_ids = self.tokenizer.encode(
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        self.subtask_1_token_ids = self.tokenizer.encode(
            "<|start_header_id|>subtask_1<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        self.subtask_2_token_ids = self.tokenizer.encode(
            "<|start_header_id|>subtask_2<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        self.end_token_ids = self.tokenizer.encode("<|eot_id|>", add_special_tokens=False)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def clone_lm_head_to_new_lm_head(self):
        self.first_lm_head.weight.data = self.lm_head.weight.data.clone()
        self.second_lm_head.weight.data = self.lm_head.weight.data.clone()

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
        use_first_head=False,
        use_second_head=False,
         **kwargs,
    ):
        use_first_head = kwargs.get("use_first_head", use_first_head)
        use_second_head = kwargs.get("use_second_head", use_second_head)

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=return_dict,
        )

        final_hidden_states = outputs[0]
        final_logits = self.lm_head(final_hidden_states)
        final_logits = final_logits.float()

        first_logits = None
        second_logits = None

        loss = None
        final_loss = None
        first_loss = None
        second_loss = None

        if labels is not None:
            # ---- helpers (minimal changes) ----
            def find_subsequence_indices(sequence: torch.Tensor, subsequence: List[int]) -> List[int]:
                subseq_len = len(subsequence)
                if subseq_len == 0:
                    return []
                idxs = []
                subseq = torch.tensor(subsequence, device=sequence.device, dtype=sequence.dtype)
                for i in range(sequence.size(0) - subseq_len + 1):
                    if torch.equal(sequence[i:i + subseq_len], subseq):
                        idxs.append(i)
                return idxs

            def find_first_eot_after(sequence: torch.Tensor, start: int) -> Optional[int]:
                if start >= sequence.size(0):
                    return None
                eot_starts = find_subsequence_indices(sequence[start:], self.end_token_ids)
                if len(eot_starts) == 0:
                    return None
                return start + eot_starts[0]  # end boundary (exclude eot)

            loss_fct = nn.CrossEntropyLoss()

            def safe_ce_loss(logits_3d: torch.Tensor, target_2d: torch.Tensor) -> Optional[torch.Tensor]:
                shift_logits = logits_3d[..., :-1, :].contiguous()
                shift_labels = target_2d[..., 1:].contiguous()
                if (shift_labels != -100).sum().item() == 0:
                    return None
                return loss_fct(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1).to(shift_logits.device),
                )

            def ensure_tensor_loss(maybe_loss: Optional[torch.Tensor], anchor: torch.Tensor) -> torch.Tensor:
                # DDP-safe: always return a Tensor on correct device/dtype with grad path possible
                if maybe_loss is None:
                    return anchor.sum() * 0.0
                return maybe_loss

            # ---- build masks ----
            batch_size = labels.size(0)
            sequence_length = labels.size(1)

            first_thought_loss_mask = torch.zeros_like(labels, dtype=torch.float32)
            second_thought_loss_mask = torch.zeros_like(labels, dtype=torch.float32)
            assistant_loss_mask = torch.zeros_like(labels, dtype=torch.float32)

            for batch_idx in range(batch_size):
                seq = input_ids[batch_idx]  # IMPORTANT: parse on input_ids not labels

                first_thought_start_list = find_subsequence_indices(seq, self.first_thought_token_ids)
                second_thought_start_list = find_subsequence_indices(seq, self.second_thought_token_ids)
                subtask_1_start_list = find_subsequence_indices(seq, self.subtask_1_token_ids)
                subtask_2_start_list = find_subsequence_indices(seq, self.subtask_2_token_ids)
                assistant_start_list = find_subsequence_indices(seq, self.assistant_token_ids)

                if (
                    len(first_thought_start_list) > 0
                    and len(assistant_start_list) > 0
                    and len(second_thought_start_list) == len(first_thought_start_list)
                    and len(subtask_1_start_list) == len(first_thought_start_list)
                    and len(subtask_2_start_list) == len(first_thought_start_list)
                    and len(assistant_start_list) == len(first_thought_start_list)
                ):
                    for i in range(len(first_thought_start_list)):
                        ft_start = first_thought_start_list[i] + len(self.first_thought_token_ids)
                        st1_start = subtask_1_start_list[i]
                        if ft_start < st1_start:
                            first_thought_loss_mask[batch_idx, ft_start:st1_start] = 1

                        st_start = second_thought_start_list[i] + len(self.second_thought_token_ids)
                        st2_start = subtask_2_start_list[i]
                        if st_start < st2_start:
                            second_thought_loss_mask[batch_idx, st_start:st2_start] = 1

                        as_start = assistant_start_list[i] + len(self.assistant_token_ids)
                        as_end = find_first_eot_after(seq, as_start)
                        if as_end is None:
                            as_end = sequence_length
                        if as_start < as_end:
                            assistant_loss_mask[batch_idx, as_start:as_end] = 1

            # ---- compute losses ----
            # NOTE: DDP-safe rule: ALWAYS include all heads in loss graph each iteration.
            # We do this by converting None -> 0.0 Tensor AND adding 0.0*head.weight.sum() anchors.

            # 1) First head
            if self.first_layer_index is not None:
                first_hidden_states = outputs.hidden_states[self.first_layer_index]
                first_logits = self.first_lm_head(first_hidden_states)
                first_labels = torch.where(first_thought_loss_mask > 0, input_ids, torch.tensor(-100, device=input_ids.device))
                first_loss = safe_ce_loss(first_logits, first_labels)
                print(f">>> First_loss: {first_loss}")

            # 2) Second head
            if self.second_layer_index is not None:
                second_hidden_states = outputs.hidden_states[self.second_layer_index]
                second_logits = self.second_lm_head(second_hidden_states)
                second_labels = torch.where(second_thought_loss_mask > 0, input_ids, torch.tensor(-100, device=input_ids.device))
                second_loss = safe_ce_loss(second_logits, second_labels)
                print(f">>> Second_loss: {second_loss}")

            # 3) Final head (assistant)
            assistant_labels = torch.where(assistant_loss_mask > 0, input_ids, torch.tensor(-100, device=input_ids.device))
            final_loss = safe_ce_loss(final_logits, assistant_labels)
            print(f">>> Final_loss: {final_loss}")

            # ---- TOTAL LOSS: always Tensor, always touches all heads ----
            final_loss_t = ensure_tensor_loss(final_loss, final_logits)
            first_loss_t = ensure_tensor_loss(first_loss, final_logits)
            second_loss_t = ensure_tensor_loss(second_loss, final_logits)

            loss = (
                final_loss_t * self.final_loss_weight
                + first_loss_t * self.first_loss_weight
                + second_loss_t * self.second_loss_weight
            )

            # Anchor heads into graph every step (even when their supervised span is empty)
            # so DDP never sees "unused parameters".
            if self.first_layer_index is not None:
                loss = loss + (0.0 * self.first_lm_head.weight.sum())
            if self.second_layer_index is not None:
                loss = loss + (0.0 * self.second_lm_head.weight.sum())
            loss = loss + (0.0 * self.lm_head.weight.sum())

            # Optional: if all three were None, fall back to standard SFT loss (keeps training meaningful)
            if final_loss is None and first_loss is None and second_loss is None:
                fallback_loss = safe_ce_loss(final_logits, labels)
                if fallback_loss is None:
                    fallback_loss = final_logits.sum() * 0.0
                loss = fallback_loss
                if self.first_layer_index is not None:
                    loss = loss + (0.0 * self.first_lm_head.weight.sum())
                if self.second_layer_index is not None:
                    loss = loss + (0.0 * self.second_lm_head.weight.sum())
                loss = loss + (0.0 * self.lm_head.weight.sum())
                print(f">>> Fallback_loss: {fallback_loss}")

            if self.record_losses:
                # keep list lengths aligned with steps, store 0.0 for None (more stable for plotting)
                self.final_losses.append(float(final_loss_t.detach().item()))
                self.first_losses.append(float(first_loss_t.detach().item()))
                self.second_losses.append(float(second_loss_t.detach().item()))

            print(f"Loss: {loss}")

        if self.first_layer_index is not None and self.second_layer_index is not None:
            first_logits = self.first_lm_head(outputs.hidden_states[self.first_layer_index])
            second_logits = self.second_lm_head(outputs.hidden_states[self.second_layer_index])

        if use_first_head and self.first_layer_index is not None:
            logits = first_logits.float()
        elif use_second_head and self.second_layer_index is not None:
            logits = second_logits.float()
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

    def _logits_to_text(self, logits):
        predicted_ids = torch.argmax(logits, dim=-1)
        return self.tokenizer.decode(predicted_ids[0].tolist(), skip_special_tokens=False)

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
            use_first_head = kwargs.get("use_first_head", False)
            use_second_head = kwargs.get("use_second_head", False)

            if past_key_values is not None:
                if inputs_embeds is not None:
                    input_ids = input_ids[:, -cache_position.shape[0]:]
                elif input_ids.shape[1] != cache_position.shape[0]:
                    input_ids = input_ids[:, cache_position]

            if attention_mask is not None and position_ids is None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                if past_key_values:
                    position_ids = position_ids[:, -input_ids.shape[1]:]
                    position_ids = position_ids.clone(memory_format=torch.contiguous_format)

            if inputs_embeds is not None and cache_position[0] == 0:
                model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
            else:
                model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

            if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
                if model_inputs["inputs_embeds"] is not None:
                    batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
                    device = model_inputs["inputs_embeds"].device
                else:
                    batch_size, sequence_length = model_inputs["input_ids"].shape
                    device = model_inputs["input_ids"].device

                dtype = self.lm_head.weight.dtype
                min_dtype = torch.finfo(dtype).min

                attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
                    attention_mask,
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
                    "use_first_head": use_first_head,
                    "use_second_head": use_second_head,
                }
            )
            return model_inputs

    def plot_losses(self, fig_save_dir):
        if self.record_losses:
            with open(f"{fig_save_dir}/three_losses.jsonl", "w") as jsonl_file:
                for step, final_loss, second_loss, first_loss in zip(range(len(self.final_losses)), self.final_losses, self.second_losses, self.first_losses):
                    jsonl_file.write(json.dumps({"step": step, "first_losses": first_loss, "second_losses": second_loss, "final_losses": final_loss}) + "\n")
            plt.figure(figsize=(10, 5))

            plt.plot(self.final_losses, label="Final Loss", alpha=0.5, color='#FF0000')
            plt.plot(self.second_losses, label="Second Loss", alpha=0.5, color='#00FF00')
            plt.plot(self.first_losses, label="First Loss", alpha=0.5, color='#0000FF')

            final_losses_smooth = savgol_filter(self.final_losses, window_length=5, polyorder=2)
            second_losses_smooth = savgol_filter(self.second_losses, window_length=5, polyorder=2)
            first_losses_smooth = savgol_filter(self.first_losses, window_length=5, polyorder=2)
            plt.plot(final_losses_smooth, label="Final Loss (Smooth)", alpha=0.3, color='#FF0000')
            plt.plot(second_losses_smooth, label="Second Loss (Smooth)", alpha=0.3, color='#00FF00')
            plt.plot(first_losses_smooth, label="First Loss (Smooth)", alpha=0.3, color='#0000FF')

            plt.xlabel("Training Step")
            plt.ylabel("Loss")
            plt.title("Loss Curves")
            plt.legend()
            plt.savefig(f"{fig_save_dir}/intermediate_and_final_losses.png")
            plt.show()

    def chat(self,
          tokenizer,
          query: str,
          system_prompt: str = None,
          history: List[Tuple[str, str]] = None,
          max_length: int = None,
          max_new_tokens: int = 256,
          num_beams: int = 1,
          do_sample: bool = False,
          top_k: float = None,
          top_p: float = 1,
          temperature: float = 1,
          think: bool = False,
          logits_processor = None,
          dataset: str = None,
          **kwargs) -> str:
        input_text = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" \
                     + system_prompt \
                     + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" \
                     + query + "<|eot_id|>"
        if think:
            input_text += "<|start_header_id|>first_thought<|end_header_id|>\n\n"
            input_ids = tokenizer.encode(input_text, return_tensors='pt', add_special_tokens=False).to(self.device)
            # First Think
            first_thought_output = self.generate(
                use_first_head=True,
                input_ids=input_ids,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                logits_processor=logits_processor,
                eos_token_id=[128001,128009],
                **kwargs
            )
            label1 = tokenizer.decode(first_thought_output[0][len(input_ids[0]):], skip_special_tokens=False).split("<|eot_id|>")[0]

            if dataset == "ESC":
                subtask1_text = esc_subtask1_prompt.format(strategy_list=id2strategy)
                input_text += f"{label1}<|eot_id|><|start_header_id|>subtask_1<|end_header_id|>\n\n"
                input_text += f"{subtask1_text}<|eot_id|><|start_header_id|>second_thought<|end_header_id|>\n\n"
            else:  ## DBP cls
                try:
                    label_1 = int(label1)
                except ValueError:
                    label_1 = -2
                    return -2,-1,-1
                first_label = Label1.get(label_1,None)
                subtask1_text = dbp_subtask_prompt.format(label_list=Label2[first_label])
                input_text += f"{label1}<|eot_id|><|start_header_id|>subtask_1<|end_header_id|>\n\n"
                input_text += f"{subtask1_text}<|eot_id|><|start_header_id|>second_thought<|end_header_id|>\n\n"
            input_ids = tokenizer.encode(input_text, return_tensors='pt',add_special_tokens=False).to(self.device)

            # Second Think
            second_thought_output = self.generate(
                use_second_head=True,
                input_ids=input_ids,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                logits_processor=logits_processor,
                eos_token_id=[128001,128009],
                **kwargs
            )
            label2 = self.tokenizer.decode(second_thought_output[0][len(input_ids[0]):], skip_special_tokens=False).split("<|eot_id|>")[0]

            if dataset == "ESC":
                subtask2_text = esc_subtask2_prompt
                input_text += f"{label2}<|eot_id|><|start_header_id|>subtask_2<|end_header_id|>\n\n"
                input_text += f"{subtask2_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            else:
                try:
                    label_2 = int(label2)
                except ValueError:
                    label_2 = -1
                second_label = Label2[first_label].get(label_2, None)
                subtask2_text = dbp_subtask_prompt.format(label_list=Label3[second_label])
                input_text += f"{label2}<|eot_id|><|start_header_id|>subtask_2<|end_header_id|>\n\n"
                input_text += f"{subtask2_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

            input_ids = tokenizer.encode(input_text, return_tensors='pt',add_special_tokens=False).to(self.device)

            # Answer
            response_output = self.generate(
                input_ids=input_ids,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=do_sample,
                top_p=top_p,
                temperature=temperature,
                logits_processor=logits_processor,
                eos_token_id=[128001,128009],
                **kwargs
            )
            label3 = self.tokenizer.decode(response_output[0][len(input_ids[0]):], skip_special_tokens=True)
            return label1, label2, label3

        else:
            response_text = "HdLM must think!"
            return response_text
