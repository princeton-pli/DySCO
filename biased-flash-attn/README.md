# Biased FlashAttention

An independently installable, inference-only fork of FlashAttention 2.8.3 for
DySCO's per-key logit intervention. Python module `biased_flash_attn`, compiled
extension `biased_flash_attn_2_cuda`, and C++ namespace `biased_flash` coexist
with unmodified `flash_attn`.

```python
from biased_flash_attn import biased_flash_attn_func
out = biased_flash_attn_func(q, k, v, key_bias)
```

Q has shape `[B, 1, Hq, D]`; K/V have shape `[B, K, Hkv, D]`. Q/K/V use FP16
or BF16 and GQA is supported. Bias is FP32 `[B, K]`, in natural-log units,
shared across heads. Inputs can have noncontiguous sequence/head strides;
their final dimension must be contiguous. Bias values must be finite or
negative infinity. Fully masked rows return zero. Head dimensions are
multiples of eight up to 256, as in upstream forward.

The public API supports single-token inference only. Backward, dropout,
ALiBi, local windows, softcap, packed sequences, and in-kernel KV updates
are not exposed. DySCO updates its existing DynamicCache before this call.
Padding can be represented by negative-infinity entries in the bias.
`num_splits=0` uses upstream's heuristic, `1` forces ordinary forward, and
`2..128` forces split-K for validation.

Both forward kernels load the per-key bias into each score tile before
streaming softmax. Since upstream stores unscaled QK scores, we add
`bias / softmax_scale`; the existing exponentiation then produces
`exp(QK * softmax_scale + bias)`. All softmax iterations check for fully
masked tiles. There is no dense attention matrix allocation.

## Source and build

`UPSTREAM.json` pins the original source distribution by SHA-256 and records
the original hashes of every vendored file. `upstream.patch` shows the
changes to upstream source. The FlashAttention CUDA source and required
CUTLASS/CuTe headers are vendored here; the package wrapper and build recipe
are maintained locally. Original source notices and licenses are retained.

To list modified upstream files, run `python biased-flash-attn/tools/upstream_diff.py`.
After editing the fork, regenerate its review patch with
`python biased-flash-attn/tools/upstream_diff.py --source /path/to/flash_attn-2.8.3 --write-patch`.
The tool verifies the original files against the pinned hashes before diffing.

Install CUDA-enabled PyTorch and a matching CUDA toolkit, then build from the
repository root with `python -m pip install --no-build-isolation ./biased-flash-attn`.
Install ordinary FlashAttention separately as described in the main README.
