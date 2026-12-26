# Adapted from transformers v4.57.3
from typing import Callable, Optional, Union
from dataclasses import dataclass
import math
import torch
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from dysco.custom_mixin import CustomGenerationMixin
from dysco.flash_aggregation import selected_head_attention
from dysco.flash_intervention import get_biased_flash_attention, prepare_intervention_bias
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs, _flash_attention_forward
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import check_model_inputs
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config


@dataclass
class DySCOBaseModelOutputWithPast(BaseModelOutputWithPast):
    dysco_prefix_hidden_states: Optional[torch.Tensor] = None


@dataclass
class DySCOCausalLMOutputWithPast(CausalLMOutputWithPast):
    dysco_prefix_hidden_states: Optional[torch.Tensor] = None


@use_kernel_forward_from_hub("RMSNorm")
class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Qwen3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    attention_logits_intervention_vector: Optional[torch.Tensor] = None,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    # Apply intervention vector for rescaling attention
    if attention_logits_intervention_vector is not None:
        attn_weights = attn_weights + attention_logits_intervention_vector

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class RescaleQwen3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_logits_intervention_vector: Optional[torch.Tensor] = None,
        skip_update_past_key_value: bool = False,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qr_heads = kwargs.pop("qr_head_indices", None)
        flash_bias = kwargs.pop("flash_intervention_bias", None)
        recompute_qr = qr_heads is not None
        fused_intervention = flash_bias is not None
        if recompute_qr or fused_intervention:
            if (self.training or input_shape[1] != 1 or self.sliding_window is not None
                    or self.config._attn_implementation != "flash_attention_2"
                    or kwargs.get("attention_logits_temperature") is not None):
                raise ValueError("Qwen3 Flash DySCO requires single-token inference with full FlashAttention 2")
            if recompute_qr and (fused_intervention or attention_logits_intervention_vector is not None
                                 or not kwargs.get("output_attentions", False)):
                raise ValueError("Flash aggregation requires unbiased attention outputs")
            if fused_intervention and (skip_update_past_key_value or kwargs.get("output_attentions", False)):
                raise ValueError("Flash intervention requires cache commit and no attention outputs")

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            if recompute_qr and skip_update_past_key_value:
                if not isinstance(past_key_values, DynamicCache):
                    raise ValueError("Flash probes require DynamicCache")
                if past_key_values.get_seq_length(self.layer_idx):
                    cached = past_key_values.layers[self.layer_idx]
                    key_states = torch.cat((cached.keys, key_states), dim=-2)
                    value_states = torch.cat((cached.values, value_states), dim=-2)
            else:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        if recompute_qr or fused_intervention:
            query, key, value = (t.transpose(1, 2) for t in (query_states, key_states, value_states))
            attn_weights = {} if recompute_qr else None
            if recompute_qr and qr_heads:
                heads = tuple(qr_heads)
                if any(h < 0 or h >= self.config.num_attention_heads for h in heads):
                    raise ValueError("QRHead index outside the model")
                cache_key = (heads, query.device)
                if getattr(self, "_qr_index_cache", (None,))[0] != cache_key:
                    indices = torch.tensor(heads, device=query.device, dtype=torch.long)
                    self._qr_index_cache = (cache_key, indices, indices // self.num_key_value_groups)
                _, indices, kv_indices = self._qr_index_cache
                probabilities = selected_head_attention(query, key, indices, kv_indices,
                                                        attention_mask, scaling=self.scaling)
                attn_weights = {h: probabilities[:, i] for i, h in enumerate(heads)}
            if fused_intervention:
                attn_output = get_biased_flash_attention()(query, key, value, flash_bias,
                                                          softmax_scale=self.scaling, causal=True)
            else:
                attn_output = _flash_attention_forward(query, key, value, attention_mask,
                                                       query_length=1, is_causal=True,
                                                       softmax_scale=self.scaling, position_ids=None)
            return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), attn_weights

        attention_interface: Callable = eager_attention_forward
        # Fall back to eager attention when:
        # 1. Using intervention vector for rescaling
        # 2. Skip update past key value (speculative decoding)
        # 3. output_attentions=True (flash attention doesn't support returning attention weights)
        output_attentions = kwargs.get("output_attentions", False)
        if (self.config._attn_implementation != "eager" and
            attention_logits_intervention_vector is None and
            not skip_update_past_key_value and
            not output_attentions):
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attention_logits_temperature = kwargs.get("attention_logits_temperature", None)
        if attention_logits_temperature is not None:
            key_states = key_states / math.sqrt(attention_logits_temperature)
            query_states = query_states / math.sqrt(attention_logits_temperature)

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # diff with Llama
            attention_logits_intervention_vector=attention_logits_intervention_vector,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        # Rollback cache update if requested (for speculative decoding/rescaling)
        if skip_update_past_key_value and past_key_values is not None:
            # Remove the last token from the cache (undo the update)
            past_key_values.layers[self.layer_idx].keys = past_key_values.layers[self.layer_idx].keys[:, :, :-1]
            past_key_values.layers[self.layer_idx].values = past_key_values.layers[self.layer_idx].values[:, :, :-1]

        return attn_output, attn_weights


class RescaleQwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = RescaleQwen3Attention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        attention_logits_intervention_vector: Optional[torch.Tensor] = None,
        skip_update_past_key_value: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            attention_logits_intervention_vector=attention_logits_intervention_vector,
            skip_update_past_key_value=skip_update_past_key_value,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class Qwen3PreTrainedModel(PreTrainedModel):
    config: Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["RescaleQwen3DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": RescaleQwen3DecoderLayer,
        "attentions": RescaleQwen3Attention,
    }


class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Qwen3Config, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


@auto_docstring
class RescaleQwen3Model(Qwen3PreTrainedModel):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [RescaleQwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs()
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_logits_intervention_vector: Optional[torch.Tensor] = None,
        skip_update_past_key_value: bool = False,
        layer_early_stopping: Optional[int] = None,
        attention_logits_temperature: Optional[float] = None,
        aggregation_heads: Optional[dict] = None,
        intervention_backend: str = "flash",
        intervention_start_layer: int = 0,
        reuse_prefix_layers: int = 0,
        resume_hidden_states: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if type(intervention_start_layer) is not int or not 0 <= intervention_start_layer < len(self.layers):
            raise ValueError("intervention_start_layer is outside the model")
        if type(reuse_prefix_layers) is not int or not 0 <= reuse_prefix_layers < len(self.layers):
            raise ValueError("reuse_prefix_layers is outside the model")
        resume_layer = intervention_start_layer if resume_hidden_states is not None else 0
        if resume_hidden_states is not None:
            if (resume_layer == 0 or reuse_prefix_layers or skip_update_past_key_value
                    or aggregation_heads is not None or attention_logits_intervention_vector is None
                    or intervention_backend != "flash" or kwargs.get("output_attentions", False)
                    or not use_cache or not isinstance(past_key_values, DynamicCache)):
                raise ValueError("Resume requires a committed Flash intervention after prefix reuse")
            expected_shape = (input_ids.shape[0], input_ids.shape[1], self.config.hidden_size) if input_ids is not None else inputs_embeds.shape
            if resume_hidden_states.shape != expected_shape:
                raise ValueError("Reusable prefix state has an incompatible shape")
            inputs_embeds = resume_hidden_states
        elif inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if reuse_prefix_layers:
            if (not skip_update_past_key_value or aggregation_heads is None
                    or attention_logits_intervention_vector is not None or not use_cache
                    or not isinstance(past_key_values, DynamicCache)
                    or not kwargs.get("output_attentions", False)
                    or (layer_early_stopping is not None and reuse_prefix_layers > layer_early_stopping + 1)):
                raise ValueError("Prefix reuse requires a speculative Flash aggregation pass covering the prefix")
        if resume_layer:
            # Early layers already committed this token in the probe. Later
            # layers must still be at the old length, and will commit exactly once.
            old_length = past_key_values.get_seq_length(resume_layer)
            for index in range(len(self.layers)):
                expected = old_length + (1 if index < resume_layer else 0)
                if past_key_values.get_seq_length(index) != expected:
                    raise ValueError("Cache lengths do not match a single committed prefix token")

        if intervention_backend not in ("eager", "flash"):
            raise ValueError("intervention_backend must be 'eager' or 'flash'")
        fused_intervention = intervention_backend == "flash" and attention_logits_intervention_vector is not None
        flash_bias = None
        if aggregation_heads is not None or fused_intervention:
            if (self.config._attn_implementation != "flash_attention_2" or self.has_sliding_layers
                    or self.training or inputs_embeds.shape[1] != 1 or attention_logits_temperature is not None):
                raise ValueError("Qwen3 Flash DySCO requires single-token inference with full FlashAttention 2")
            if past_key_values is not None and not isinstance(past_key_values, DynamicCache):
                raise ValueError("Qwen3 Flash DySCO requires DynamicCache")
        if aggregation_heads is not None:
            if any(layer < 0 or layer >= len(self.layers) for layer in aggregation_heads):
                raise ValueError("QRHead layer index outside the model")
        if fused_intervention:
            if aggregation_heads is not None or skip_update_past_key_value or kwargs.get("output_attentions", False):
                raise ValueError("Flash intervention requires cache commit without aggregation or attention outputs")
            get_biased_flash_attention()
            key_length = (past_key_values.get_seq_length(resume_layer) if past_key_values is not None else 0) + 1
            flash_bias = prepare_intervention_bias(attention_logits_intervention_vector, attention_mask,
                                                   inputs_embeds.shape[0], key_length, inputs_embeds.device)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length(resume_layer) if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        decoding_up_to = self.config.num_hidden_layers if layer_early_stopping is None else layer_early_stopping + 1
        prefix_hidden_states = None
        for decoder_layer in self.layers[resume_layer: decoding_up_to]:
            layer_index = decoder_layer.self_attn.layer_idx
            intervene_here = layer_index >= intervention_start_layer
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                attention_logits_intervention_vector=attention_logits_intervention_vector if intervene_here else None,
                skip_update_past_key_value=skip_update_past_key_value and layer_index >= reuse_prefix_layers,
                position_embeddings=position_embeddings,
                attention_logits_temperature=attention_logits_temperature,
                **({"qr_head_indices": aggregation_heads.get(decoder_layer.self_attn.layer_idx, [])}
                   if aggregation_heads is not None else {}),
                **({"flash_intervention_bias": flash_bias} if fused_intervention and intervene_here else {}),
                **kwargs,
            )
            if reuse_prefix_layers and layer_index + 1 == reuse_prefix_layers:
                # Capture before final RMSNorm; this is precisely the input to
                # the first layer that will be recomputed with intervention.
                prefix_hidden_states = hidden_states

        hidden_states = self.norm(hidden_states)
        return DySCOBaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            dysco_prefix_hidden_states=prefix_hidden_states,
        )


@auto_docstring
class RescaleQwen3ForCausalLM(Qwen3PreTrainedModel, CustomGenerationMixin):
    _supports_flash_aggregation = True
    _supports_flash_intervention = True
    _supports_late_intervention = True
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = RescaleQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        compute_logits: Optional[bool] = True,
        compute_last_logits_only: Optional[bool] = False,
        attention_logits_intervention_vector: Optional[torch.Tensor] = None,
        skip_update_past_key_value: bool = False,
        layer_early_stopping: Optional[int] = None,
        attention_logits_temperature: Optional[float] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen3ForCausalLM

        >>> model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-8B")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            attention_logits_intervention_vector=attention_logits_intervention_vector,
            skip_update_past_key_value=skip_update_past_key_value,
            layer_early_stopping=layer_early_stopping,
            attention_logits_temperature=attention_logits_temperature,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state

        # Optionally skip logits computation for memory efficiency (e.g., during rescaling prefill)
        if not compute_logits:
            logits = None
        elif compute_last_logits_only:
            # Only compute logits for the last position to save memory
            logits = self.lm_head(hidden_states[:, -1:, :])
        else:
            # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return DySCOCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            dysco_prefix_hidden_states=outputs.dysco_prefix_hidden_states,
        )


class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForTokenClassification(GenericForTokenClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForQuestionAnswering(GenericForQuestionAnswering, Qwen3PreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


__all__ = [
    "Qwen3ForCausalLM",
    "Qwen3ForQuestionAnswering",
    "Qwen3PreTrainedModel",
    "Qwen3Model",
    "Qwen3ForSequenceClassification",
    "Qwen3ForTokenClassification",
]
