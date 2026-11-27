# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B-v13.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ms > ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Qwen3-8B-v13.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Qwen3-8B-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ms > ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Qwen3-8B-test-v13.txt