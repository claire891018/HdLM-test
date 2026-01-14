# -*- coding: utf-8 -*-
"""
HdLM Depth6 - ENHANCED VERSION with Advanced Loss Functions


Improvements:
1. Adaptive weight learning (自適應權重)
2. Contrastive learning between layers (層間對比學習)
3. Hierarchical consistency constraints (階層一致性約束)
4. Uncertainty-aware weighting (不確定性感知)

Path: utils/LLaMA-Factory/src/llamafactory/model/hdlm_utils/hdlm_depth6_enhanced.py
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
    """
    if not subsequence:
        return []
    sub = torch.tensor(subsequence, device=sequence.device, dtype=sequence.dtype)
    L = len(subsequence)
    out = []
    for i in range(0, sequence.numel() - L + 1):
        if torch.equal(sequence[i : i + L], sub):
            out.append(i)
    return out


def _parse_id_list(text: str) -> str:
    """
    Robustly parse something like: "2,4" or " 2 , 4 " or "ID: 2,4"
    Return "2,4" or "-1" if none.
    """
    nums = re.findall(r"-?\d+", text)
    if not nums:
        return "-1"
    if "," in text:
        return ",".join(nums)
    return nums[0]


# -----------------------------
# Enhanced Loss Modules
# -----------------------------
class AdaptiveWeightLearner(nn.Module):
    """
    學習如何動態分配各層損失權重
    """
    def __init__(self, num_layers: int = 6):
        super().__init__()
        self.num_layers = num_layers
        self.fc1 = nn.Linear(num_layers, 32)
        self.fc2 = nn.Linear(32, num_layers)
        
    def forward(self, loss_values: torch.Tensor) -> torch.Tensor:
        """
        loss_values: [num_layers] - 各層的損失值（已 detach）
        return: [num_layers] - 歸一化後的權重
        """
        x = F.relu(self.fc1(loss_values))
        weights = self.fc2(x)
        return F.softmax(weights, dim=-1) * self.num_layers


class ContrastiveProjector(nn.Module):
    """
    將 hidden states 投影到對比學習空間
    """
    def __init__(self, hidden_dim: int, proj_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, proj_dim)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        hidden_states: [B, T, H] or [B, H]
        return: normalized projection
        """
        projected = self.proj(hidden_states)
        return F.normalize(projected, dim=-1)


# -----------------------------
# Enhanced Depth6 HdLM Model
# -----------------------------
class Depth6_HdLMModel_Enhanced(LlamaPreTrainedModel):
    """
    Enhanced Depth6 HdLM with advanced loss functions
    
    New Args:
        use_adaptive_weights: 啟用自適應權重學習
        use_contrastive_loss: 啟用層間對比學習
        use_hierarchy_constraint: 啟用階層一致性約束
        use_uncertainty_weighting: 啟用不確定性感知權重
        hierarchy_tree_path: CODICES 階層樹 JSON 路徑
        contrastive_temperature: 對比學習溫度參數
        lambda_contrastive: 對比學習損失權重
        lambda_hierarchy: 階層一致性損失權重
    """

    _tied_weights_keys = ["lm_head.weight"]

    def __init__(
        self,
        config,
        tokenizer_path: str,
        thought_layer_indices: Optional[List[int]] = None,
        thought_loss_weights: Optional[List[float]] = None,
        final_loss_weight: float = 1.0,
        record_losses: bool = True,
        has_subtask: bool = True,
        # ===== Enhanced Loss 參數 =====
        use_adaptive_weights: bool = True,
        use_contrastive_loss: bool = True,
        use_hierarchy_constraint: bool = False,
        use_uncertainty_weighting: bool = True,
        hierarchy_tree_path: Optional[str] = None,
        contrastive_temperature: float = 0.07,
        lambda_contrastive: float = 0.1,
        lambda_hierarchy: float = 0.2,
        training_steps_for_schedule: int = 10000,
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
            raise ValueError("thought_layer_indices must be length 5")

        self.thought_heads = nn.ModuleList()
        for _ in range(5):
            self.thought_heads.append(nn.Linear(config.hidden_size, config.vocab_size, bias=False))

        # loss weights (base)
        if thought_loss_weights is None:
            thought_loss_weights = [1.0] * 5
        if len(thought_loss_weights) != 5:
            raise ValueError("thought_loss_weights must be length 5")
        self.thought_loss_weights = thought_loss_weights
        self.final_loss_weight = final_loss_weight

        # recording
        self.record_losses = record_losses
        if self.record_losses:
            self.final_losses: List[float] = []
            self.thought_losses: List[List[float]] = [[] for _ in range(5)]

        # ===== Enhanced Loss Components =====
        self.use_adaptive_weights = use_adaptive_weights
        self.use_contrastive_loss = use_contrastive_loss
        self.use_hierarchy_constraint = use_hierarchy_constraint
        self.use_uncertainty_weighting = use_uncertainty_weighting
        
        self.lambda_contrastive = lambda_contrastive
        self.lambda_hierarchy = lambda_hierarchy
        self.contrastive_temperature = contrastive_temperature
        self.training_steps_for_schedule = training_steps_for_schedule

        # 1. Adaptive Weight Learner
        if self.use_adaptive_weights:
            self.adaptive_weight_learner = AdaptiveWeightLearner(num_layers=6)
            self.register_buffer("training_step", torch.tensor(0, dtype=torch.long))

        # 2. Contrastive Projectors
        if self.use_contrastive_loss:
            self.contrastive_projectors = nn.ModuleList([
                ContrastiveProjector(config.hidden_size, proj_dim=256) for _ in range(6)
            ])

        # 3. Hierarchy Tree
        if self.use_hierarchy_constraint:
            if hierarchy_tree_path is None:
                raise ValueError("hierarchy_tree_path must be provided when use_hierarchy_constraint=True")
            with open(hierarchy_tree_path, 'r', encoding='utf-8') as f:
                self.hierarchy_tree = json.load(f)
        else:
            self.hierarchy_tree = None

        # Header token ids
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
        if isinstance(self.eot_token_id, list) and len(self.eot_token_id) == 1:
            self.eot_token_id = self.eot_token_id[0]
        elif isinstance(self.eot_token_id, list) and len(self.eot_token_id) > 1:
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
        """Initialize thought heads from final head"""
        for i in range(5):
            self.thought_heads[i].weight.data = self.lm_head.weight.data.clone()

    # -----------------------------
    # Enhanced Loss Functions (FIXED)
    # -----------------------------
    def compute_contrastive_loss(
        self, 
        hidden_states_list: List[torch.Tensor], 
        masks_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        計算層間對比學習損失 - 修復版
        
        Fixed: 使用列表收集損失，避免 in-place 累加
        """
        batch_size = hidden_states_list[0].size(0)
        device = hidden_states_list[0].device
        
        # 為每層計算平均表示
        representations = []
        for layer_idx, (hs, mask) in enumerate(zip(hidden_states_list, masks_list)):
            mask_expanded = mask.unsqueeze(-1)
            masked_hs = hs * mask_expanded
            sum_hs = masked_hs.sum(dim=1)
            count = mask.sum(dim=1, keepdim=True).clamp(min=1)
            avg_hs = sum_hs / count
            
            projected = self.contrastive_projectors[layer_idx](avg_hs)
            representations.append(projected)
        
        representations = torch.stack(representations)  # [6, B, proj_dim]
        
        # 收集所有對比損失到列表
        loss_list = []
        
        for b in range(batch_size):
            sample_reps = representations[:, b, :]  # [6, proj_dim]
            
            for i in range(5):
                anchor = sample_reps[i]
                sim_to_all = torch.matmul(anchor.unsqueeze(0), sample_reps.t())
                sim_to_all = sim_to_all / self.contrastive_temperature
                
                target = torch.tensor([i + 1], device=device)
                loss_pair = F.cross_entropy(sim_to_all, target)
                loss_list.append(loss_pair)
        
        # 一次性計算平均
        if len(loss_list) > 0:
            return torch.stack(loss_list).mean()
        else:
            return torch.tensor(0.0, device=device, requires_grad=True)

    def compute_hierarchy_consistency_loss(
        self,
        thought_logits_list: List[Optional[torch.Tensor]],
        thought_masks: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        計算階層一致性損失 - 修復版
        
        Fixed: 使用列表收集違規損失，避免 in-place 累加
        """
        if self.hierarchy_tree is None:
            device = thought_masks[0].device
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        device = thought_masks[0].device
        batch_size = thought_masks[0].size(0)
        
        # 收集所有違規損失到列表
        violation_losses = []
        
        for b in range(batch_size):
            predictions = []
            
            for i in range(5):
                if thought_logits_list[i] is None:
                    continue
                    
                logits = thought_logits_list[i][b]
                mask = thought_masks[i][b]
                
                valid_logits = logits[mask > 0]
                if valid_logits.size(0) == 0:
                    continue
                
                avg_logits = valid_logits.mean(dim=0)
                predictions.append(avg_logits)
            
            if len(predictions) < 2:
                continue
            
            # 檢查相鄰層的預測是否符合階層樹
            for i in range(len(predictions) - 1):
                parent_logits = predictions[i]
                child_logits = predictions[i + 1]
                
                parent_probs = F.softmax(parent_logits, dim=0)
                child_probs = F.softmax(child_logits, dim=0)
                
                parent_id = int(torch.argmax(parent_probs).item())
                parent_key = str(parent_id)
                
                if parent_key in self.hierarchy_tree:
                    valid_children = self.hierarchy_tree[parent_key].get("children", [])
                    
                    for child_id in range(child_probs.size(0)):
                        if child_id not in valid_children:
                            violation_losses.append(child_probs[child_id])
        
        # 一次性計算平均
        if len(violation_losses) > 0:
            return torch.stack(violation_losses).mean()
        else:
            return torch.tensor(0.0, device=device, requires_grad=True)

    def compute_uncertainty_weights(
        self,
        thought_logits_list: List[Optional[torch.Tensor]],
        thought_masks: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        根據各層預測的不確定性動態調整權重
        """
        device = thought_masks[0].device
        entropies = []
        
        for i in range(5):
            if thought_logits_list[i] is None or self.thought_layer_indices[i] is None:
                entropies.append(torch.tensor(0.0, device=device))
                continue
            
            logits = thought_logits_list[i]
            mask = thought_masks[i]
            
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
            
            masked_entropy = entropy * mask
            valid_count = mask.sum().clamp(min=1)
            avg_entropy = masked_entropy.sum() / valid_count
            
            entropies.append(avg_entropy)
        
        entropies_tensor = torch.stack(entropies)
        uncertainty_weights = F.softmax(entropies_tensor / 0.1, dim=0)
        
        return uncertainty_weights * 5

    # -----------------------------
    # Forward with Enhanced Loss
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
        use_thought_head: int = 0,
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
            output_hidden_states=True,
            return_dict=return_dict,
        )

        final_hidden_states = outputs[0]
        final_logits = self.lm_head(final_hidden_states).float()

        thought_logits_list: List[Optional[torch.Tensor]] = [None] * 5

        loss = None
        final_loss = None
        thought_losses: List[Optional[torch.Tensor]] = [None] * 5

        if labels is not None:
            batch_size = labels.size(0)

            thought_masks = [torch.zeros_like(labels, dtype=torch.float32) for _ in range(5)]
            assistant_mask = torch.zeros_like(labels, dtype=torch.float32)

            for b in range(batch_size):
                seq = input_ids[b]

                thought_starts = [_find_subsequence_indices(seq, self.thought_token_ids[i]) for i in range(5)]
                subtask_starts = [_find_subsequence_indices(seq, self.subtask_token_ids[i]) for i in range(5)]
                assistant_starts = _find_subsequence_indices(seq, self.assistant_token_ids)

                if not assistant_starts:
                    continue

                for k, a_start in enumerate(assistant_starts):
                    a_content_start = a_start + len(self.assistant_token_ids)
                    tail = seq[a_content_start:]
                    eot_positions = (tail == self.eot_token_id).nonzero(as_tuple=False)
                    if eot_positions.numel() > 0:
                        a_end = a_content_start + int(eot_positions[0].item())
                    else:
                        a_end = seq.numel()
                    assistant_mask[b, a_content_start:a_end] = 1

                    for i in range(5):
                        if len(thought_starts[i]) <= k:
                            continue
                        t_start = thought_starts[i][k]
                        t_content_start = t_start + len(self.thought_token_ids[i])

                        if self.has_subtask and len(subtask_starts[i]) > k:
                            s_start = subtask_starts[i][k]
                            if s_start > t_content_start:
                                thought_masks[i][b, t_content_start:s_start] = 1
                        else:
                            if a_start > t_content_start:
                                thought_masks[i][b, t_content_start:a_start] = 1

            hidden_states_list = []
            
            for i in range(5):
                layer_idx = self.thought_layer_indices[i]
                if layer_idx is None:
                    hidden_states_list.append(outputs.hidden_states[-1])
                    continue

                hs = outputs.hidden_states[layer_idx]
                hidden_states_list.append(hs)
                
                thought_logits = self.thought_heads[i](hs)
                thought_logits_list[i] = thought_logits

                shift_logits = thought_logits[..., :-1, :].contiguous()
                masked_labels = torch.where(thought_masks[i] > 0, labels, torch.tensor(-100, device=labels.device))
                shift_labels = masked_labels[..., 1:].contiguous()

                thought_losses[i] = safe_ce_loss(
                    shift_logits.view(-1, self.vocab_size),
                    shift_labels.view(-1).to(shift_logits.device),
                )
            
            hidden_states_list.append(final_hidden_states)

            shift_final_logits = final_logits[..., :-1, :].contiguous()
            masked_assistant_labels = torch.where(assistant_mask > 0, labels, torch.tensor(-100, device=labels.device))
            shift_assistant_labels = masked_assistant_labels[..., 1:].contiguous()

            final_loss = safe_ce_loss(
                shift_final_logits.view(-1, self.vocab_size),
                shift_assistant_labels.view(-1).to(shift_final_logits.device),
            )

            loss_values = []
            for i in range(5):
                if thought_losses[i] is not None:
                    loss_values.append(thought_losses[i])
                else:
                    loss_values.append(torch.tensor(0.0, device=labels.device))
            loss_values.append(final_loss)
            loss_tensor = torch.stack(loss_values)

            base_weights = torch.tensor(
                self.thought_loss_weights + [self.final_loss_weight],
                device=labels.device,
                dtype=torch.float32
            )

            if self.use_adaptive_weights:
                adaptive_weights = self.adaptive_weight_learner(loss_tensor.detach())
                
                current_step = self.training_step.item()
                progress = min(1.0, current_step / float(self.training_steps_for_schedule))
                stage_bias = torch.tensor([4.0, 3.0, 2.0, 1.5, 1.0, 0.5], device=labels.device)
                stage_bias = stage_bias * (1 - progress) + torch.ones(6, device=labels.device) * progress
                
                final_weights = adaptive_weights * stage_bias * base_weights
                final_weights = final_weights / final_weights.sum() * 6
            else:
                final_weights = base_weights.clone()

            if self.use_uncertainty_weighting:
                uncertainty_weights = self.compute_uncertainty_weights(thought_logits_list, thought_masks)
                uncertainty_multiplier = torch.ones(6, device=labels.device)
                uncertainty_multiplier[:5] = 1 + uncertainty_weights
                final_weights = final_weights * uncertainty_multiplier

            main_loss = (loss_tensor * final_weights).sum()

            contrastive_loss = torch.tensor(0.0, device=labels.device, requires_grad=True)
            if self.use_contrastive_loss:
                masks_list = thought_masks + [assistant_mask]
                contrastive_loss = self.compute_contrastive_loss(hidden_states_list, masks_list)

            hierarchy_loss = torch.tensor(0.0, device=labels.device, requires_grad=True)
            if self.use_hierarchy_constraint:
                hierarchy_loss = self.compute_hierarchy_consistency_loss(thought_logits_list, thought_masks)

            loss = main_loss + self.lambda_contrastive * contrastive_loss + self.lambda_hierarchy * hierarchy_loss

            if self.record_losses:
                self.final_losses.append(float(final_loss.detach().cpu().item()))
                for i in range(5):
                    v = thought_losses[i]
                    self.thought_losses[i].append(float(v.detach().cpu().item()) if v is not None else 0.0)

            if self.use_adaptive_weights and self.training:
                new_step = self.training_step.item() + 1
                self.training_step.fill_(new_step)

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
    # prepare_inputs_for_generation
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
    # Chat Helper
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
        Depth6 inference template
        """
        if subtask_texts is None:
            subtask_texts = [""] * 5
        if len(subtask_texts) != 5:
            raise ValueError("subtask_texts must be length 5")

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

            input_text += f"{label}<|eot_id|><|start_header_id|>subtask_{i}<|end_header_id|>\n\n"
            input_text += f"{subtask_texts[i-1]}<|eot_id|>"

        # Final assistant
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


# Helper function for StaticCache (if needed)
def _prepare_4d_causal_attention_mask_with_cache_position(
    attention_mask,
    sequence_length,
    target_length,
    dtype,
    device,
    min_dtype,
    cache_position,
    batch_size,
):
    """
    Fallback implementation for StaticCache attention mask
    """
    if attention_mask is not None and attention_mask.dim() == 4:
        causal_mask = attention_mask
    else:
        causal_mask = torch.full(
            (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
        )
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()
            mask_length = attention_mask.shape[-1]
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask, min_dtype
            )
    return causal_mask