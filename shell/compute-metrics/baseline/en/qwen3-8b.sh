# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B/base-en-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language en > parsing-out/baseline/en/base-en-Qwen3-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B/test \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B/base-en-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language en > parsing-out/baseline/en/base-en-Qwen3-8B-test-v13.txt