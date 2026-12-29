# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language hi > parsing-out/baseline/hi/base-hi-Qwen3-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language hi > parsing-out/baseline/hi/base-hi-Qwen3-8B-test-v13.txt
