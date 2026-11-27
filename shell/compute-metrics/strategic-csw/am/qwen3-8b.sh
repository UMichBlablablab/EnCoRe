# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/reasoning-eval/v6 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/strategic-csw-am-Qwen3-8B-v6.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language am > ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-Qwen3-8B-v6.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-Qwen3-8B-v6.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/strategic-csw-am-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language am > ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-Qwen3-8B-test-v13.txt