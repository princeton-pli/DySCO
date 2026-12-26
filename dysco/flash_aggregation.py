"""Selected QRHead probabilities alongside an ordinary FlashAttention forward."""

import math

import torch


def selected_head_attention(query, key, query_indices, kv_indices, attention_mask=None, scaling=None):
    """Return [batch, selected_heads, 1, keys] probabilities without expanding all GQA heads.

    Q/K are already RoPE-transformed, in FlashAttention's [batch, sequence,
    heads, dimension] layout. Single-token decoding attends to every cached
    position, so only an optional key-padding mask is needed. Match eager's
    matmul -> dtype-rounded division -> float32 softmax -> input dtype order.
    """
    if query.shape[1] != 1:
        raise ValueError("Flash QRHead recomputation supports single-token queries only")
    selected_query = query.transpose(1, 2).index_select(1, query_indices)
    selected_key = key.transpose(1, 2).index_select(1, kv_indices)
    scores = torch.matmul(selected_query, selected_key.transpose(2, 3))
    # Llama divides by sqrt(d); Qwen3 multiplies by its explicit scaling.
    scores = scores / math.sqrt(query.shape[-1]) if scaling is None else scores * scaling
    if attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError("Flash QRHead recomputation expects a 2D key-padding mask")
        scores = scores.masked_fill(
            attention_mask[:, None, None, :key.shape[1]] == 0,
            torch.finfo(scores.dtype).min,
        )
    return torch.softmax(scores, dim=-1, dtype=torch.float32).to(key.dtype)
