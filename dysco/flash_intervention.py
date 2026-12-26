"""Adapter for the separately installed biased-flash-attn inference kernel."""
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def get_biased_flash_attention():
    try:
        from biased_flash_attn import biased_flash_attn_func
    except ImportError as exc:
        raise ImportError(
            "Flash intervention requires the repo's biased-flash-attn package; "
            "see the installation instructions in README.md"
        ) from exc
    return biased_flash_attn_func


def prepare_intervention_bias(bias, attention_mask, batch_size, key_length, device):
    """Prepare one shared FP32 bias per model pass, preserving existing values."""
    if bias.shape != (batch_size, key_length) or bias.device != device:
        raise ValueError("Intervention bias must be [batch, key_length] on the model device")
    # Cast the existing log vector, rather than recomputing log(strength) with
    # different rounding. Every layer shares this allocation.
    result = bias.float().contiguous()
    if attention_mask is not None:
        if (attention_mask.ndim != 2 or attention_mask.shape[0] != batch_size
                or attention_mask.shape[1] < key_length or attention_mask.device != device):
            raise ValueError("Flash intervention requires a 2D padding mask covering the current keys")
        # Prompt replay keeps the generation mask longer than the active KV
        # prefix. Positions beyond the current keys must not enter attention.
        result = result.masked_fill(attention_mask[:, :key_length] == 0, float("-inf"))
    return result
