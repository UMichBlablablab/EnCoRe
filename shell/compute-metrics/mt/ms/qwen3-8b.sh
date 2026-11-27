# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/eval-v5 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-v5.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ms > ${CSR_ROOT}/parsing-out/mt/ms/mt-ms-Qwen3-8B-v5.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/ms/mt-ms-Qwen3-8B-v5.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ms > ${CSR_ROOT}/parsing-out/mt/ms/mt-ms-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/ms/mt-ms-Qwen3-8B-test-v13.txt