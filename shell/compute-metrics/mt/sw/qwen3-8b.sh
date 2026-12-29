# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/reasoning-eval/v5 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/mt-sw-qwen3-8b.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language sw

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/mt-sw-qwen3-8b-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language sw
