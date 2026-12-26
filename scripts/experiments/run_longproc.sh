#!/usr/bin/env bash
# Run the Qwen3-8B Path Walking 16K comparison.
set -euo pipefail
cd "$(dirname "$0")/../.."

case "${1:-both}" in
    both) methods=(vanilla dysco) ;;
    vanilla|dysco) methods=("$1") ;;
    *) echo "Usage: $0 [vanilla|dysco|both]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo "Usage: $0 [vanilla|dysco|both]" >&2
    exit 2
fi

model=${MODEL_PATH:-models/Qwen3-8B}
for method in "${methods[@]}"; do
    if [[ $method == vanilla ]]; then
        method_args=(--decoding_method flash)
    else
        method_args=(--decoding_method dysco --dysco_cfgs_path dysco_cfgs/qwen3_8b.yaml
                     --dysco_top_p 0 --dysco_top_k 1024 --dysco_strength 2.5)
    fi
    python run_eval.py --model "$model" --filter_tokenizer "$model" --dataset path_walking_16k \
        --max_tokens 128 --max_model_len 131072 --test_size "${TEST_SIZE:-100}" \
        --output_dir "${OUTPUT_DIR:-results}" "${method_args[@]}"
done
