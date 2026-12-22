"""Inference-only, single-token FlashAttention with an additive per-key bias."""
import math

import torch
import biased_flash_attn_2_cuda as _cuda

__version__ = "2.8.3.post1"


def biased_flash_attn_func(q, k, v, key_bias, *, softmax_scale=None,
                          causal=True, num_splits=0):
    """Return softmax(QK^T * scale + key_bias) V without dense attention scores.

    Q: [B, 1, Hq, D], K/V: [B, K, Hkv, D], FP16 or BF16.
    key_bias: [B, K], FP32, broadcast across all query heads. Values must be
    finite or -inf; an entirely masked row produces zero output.
    Supports GQA and noncontiguous Q/K/V with contiguous last dimensions.
    num_splits=0 selects automatically, 1 forces ordinary forward, and
    2..128 forces split-K forward. There is no backward implementation.
    """
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, key_bias)):
        raise ValueError("biased-flash-attn is inference-only; use torch.no_grad()")
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    return _cuda.fwd(q, k, v, None, None, 0.0, softmax_scale, causal,
                     -1, -1, 0.0, False, None, key_bias, num_splits)[0]
