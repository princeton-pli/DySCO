#!/usr/bin/env bash
# Run from any directory. CUDA_VISIBLE_DEVICES controls which GPUs are used.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "Usage: $0 {mrcr|longbenchv2} [vanilla|dysco|full|late12|late18] [qwen3-8b|qwen3-4b|llama3.1-8b]" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
benchmark=$1
method=${2:-full}
family=${3:-qwen3-8b}
case "$benchmark" in
    mrcr) datasets=(mrcr_2needle_128k mrcr_4needle_128k mrcr_8needle_128k) ;;
    longbenchv2) datasets=(longbenchv2_128k) ;;
    *) echo "Unknown benchmark: $benchmark" >&2; exit 2 ;;
esac
case "$family" in
    qwen3-8b|qwen3-4b)
        if [[ $family == qwen3-8b ]]; then
            model=${MODEL_PATH:-models/Qwen3-8B}
            config=dysco_cfgs/qwen3_8b.yaml
        else
            model=${MODEL_PATH:-models/Qwen3-4B}
            config=dysco_cfgs/qwen3_4b.yaml
        fi
        model_args=(--think --strip_thinking --qwen_yarn_128k)
        if [[ $benchmark == mrcr ]]; then cap=4096; else cap=10240; fi
        ;;
    llama3.1-8b)
        model=${MODEL_PATH:-models/Llama-3.1-8B-Instruct}
        config=dysco_cfgs/llama3_8b.yaml
        model_args=()
        cap=1024
        if [[ $benchmark == longbenchv2 ]]; then datasets=(longbenchv2_cot_128k); fi
        ;;
    *) echo "Unknown model family: $family" >&2; exit 2 ;;
esac
case "$method" in
    vanilla) method_args=(--decoding_method flash) ;;
    dysco|full|late12|late18)
        start=0
        if [[ $method == late* ]]; then start=${method#late}; fi
        method_args=(--decoding_method dysco --dysco_cfgs_path "$config"
                     --dysco_intervention_start_layer "$start") ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
gpu_count=$(python -c 'import torch; print(torch.cuda.device_count())')
if ((gpu_count == 0)); then
    echo "The 128K benchmarks require a visible CUDA GPU." >&2
    exit 1
elif ((gpu_count > 1)); then
    model_args+=(--shard_layers)
fi

for dataset in "${datasets[@]}"; do
    python run_eval.py --model "$model" --dataset "$dataset" \
        --max_model_len 131072 --max_tokens "$cap" --test_size "${TEST_SIZE:-100}" --seed 42 \
        --generation_seed "${GENERATION_SEED:-23}" --output_dir "${OUTPUT_DIR:-results}" \
        "${model_args[@]}" "${method_args[@]}"
done
