# DySCO: Dynamic Attention-Scaling Decoding for Long-Context LMs

[DySCO Paper (ICLR 2027)](https://arxiv.org/abs/2602.22175)

[![Hugging Face](https://img.shields.io/badge/HuggingFace-Dataset-yellow.svg?logo=huggingface)](https://huggingface.co/datasets/PrincetonPLI/DySCO)

**DySCO** is a training-free decoding algorithm that improves long-context reasoning for off-the-shelf LMs. At each decoding step, DySCO uses retrieval heads ([QRHeads](https://github.com/princeton-pli/QRHead) specifically) to identify task-relevant tokens in the context and explicitly up-weights them, dynamically adjusting attention during generation to better utilize relevant context. 

<p align="center">
  <img width="80%" alt="DySCO overview" src="assets/dyscointro.png">
</p>


## Installation

The tested stack uses Python 3.11, CUDA-enabled PyTorch 2.6.0, Transformers
4.57.3, and FlashAttention 2.8.3. Install PyTorch and a matching CUDA toolkit
with `nvcc`, then run these commands from the repository root.

```bash
python -m pip install "transformers==4.57.3" accelerate numpy pyyaml tqdm einops packaging ninja psutil setuptools wheel
python -m pip install --no-build-isolation "flash-attn==2.8.3"
python -m pip install --no-build-isolation ./biased-flash-attn
```

DySCO uses FlashAttention 2 for prompt prefill and retrieval-head aggregation.
During decoding, the bundled biased FlashAttention kernel applies the per-key
logit adjustment. Use a dense Qwen3 or Llama model with
`attn_implementation="flash_attention_2"`, FP16 or BF16, and batch size one.
The CUDA extension targets NVIDIA GPUs with compute capability 8.0 or newer.
On a cluster, build on a compute node with the CUDA toolkit loaded. For an
offline build, set `TORCH_CUDA_ARCH_LIST` for the target GPU.

## Quick check

Place the Qwen3-8B checkpoint at `models/Qwen3-8B` and run the 100-example
Path Walking check for vanilla and DySCO.

```bash
mkdir -p models
ln -s /path/to/Qwen3-8B models/Qwen3-8B
sh scripts/setup/prepare_data.sh longproc
bash scripts/experiments/run_longproc.sh
```

On the default 100 Path Walking 16K examples, Qwen3-8B achieves around 20%
exact-route accuracy with vanilla decoding and around 35% with full DySCO.

For a shorter check, use `TEST_SIZE=10 bash scripts/experiments/run_longproc.sh`.

## Single-prompt usage

`python dysco_inference_example.py` loads a Path Walking example with the
Qwen3-8B config and runs Flash DySCO. For late intervention, set
`intervention_start_layer=12` or `18` when constructing `RescaleConfig`.
The equivalent CLI option is `--dysco_intervention_start_layer`. Full
intervention is the default. The regular `run_eval.py` driver uses
`--decoding_method flash` for vanilla generation and `--decoding_method dysco`
for DySCO.

For a single prompt, load the checkpoint and tokenizer as in the example.
Pass the model-specific config to `rescale_generate` to select the depth.

```python
import ast
import torch
import yaml
from transformers import AutoTokenizer
from dysco.custom_mixin import RescaleConfig
from dysco.custom_modeling_qwen3 import RescaleQwen3ForCausalLM

checkpoint = "models/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = RescaleQwen3ForCausalLM.from_pretrained(
    checkpoint, attn_implementation="flash_attention_2",
    device_map="auto", torch_dtype=torch.bfloat16,
).eval()

with open("dysco_cfgs/qwen3_8b.yaml") as f:
    cfg = yaml.safe_load(f)
config = RescaleConfig(
    selected_heads=ast.literal_eval(cfg["selected_heads"]),
    top_k=cfg["top_k"], top_p=cfg["top_p"],
    strength=cfg["strength"], decay_factor=cfg["decay_factor"],
    template_sequences=[torch.tensor(seq) for seq in cfg["template_sequences"]],
    intervention_start_layer=12,
)
ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Your prompt here"}],
    tokenize=True, add_generation_prompt=True,
    return_tensors="pt", enable_thinking=False,
).to(model.device)
generated, _ = model.rescale_generate(
    ids, rescale_config=config, max_new_tokens=128, do_sample=False,
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True))
```

## MRCR and LongBench v2 (128K)

Place the checkpoints used below under `models/`.

```bash
sh scripts/setup/prepare_data.sh 128k

bash scripts/experiments/run_mrcr_lbv.sh mrcr vanilla qwen3-8b
bash scripts/experiments/run_mrcr_lbv.sh mrcr dysco qwen3-8b

bash scripts/experiments/run_mrcr_lbv.sh longbenchv2 vanilla llama3.1-8b
bash scripts/experiments/run_mrcr_lbv.sh longbenchv2 dysco llama3.1-8b
```

## Citation

Please cite our paper and the backbone QRHead if you find DySCO useful:

```bibtex
@inproceedings{ye2027dysco,
    title={{DySCO}: Dynamic Attention-Scaling Decoding for Long-Context {LMs}},
    author={Xi Ye and Wuwei Zhang and Fangcong Yin and Howard Yen and Danqi Chen},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2027},
}

@inproceedings{zhang25qrhead,
    title={Query-Focused Retrieval Heads Improve Long-Context Reasoning and Re-ranking},
    author={Wuwei Zhang and Fangcong Yin and Howard Yen and Danqi Chen and Xi Ye},
    booktitle={Proceedings of EMNLP},
    year={2025}
}
```
