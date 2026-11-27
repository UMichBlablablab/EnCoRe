# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-v10.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language sw > ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language sw > ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-test-v13.txt