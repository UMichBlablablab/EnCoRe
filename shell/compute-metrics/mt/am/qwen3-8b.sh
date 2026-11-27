# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language am > ${CSR_ROOT}/parsing-out/mt/am/mt-am-Qwen3-8B.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/am/mt-am-Qwen3-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language am > ${CSR_ROOT}/parsing-out/mt/am/mt-am-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/am/mt-am-Qwen3-8B-test-v13.txt