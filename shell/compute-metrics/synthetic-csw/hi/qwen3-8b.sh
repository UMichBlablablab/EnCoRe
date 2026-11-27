# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-v10.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language hi > ${CSR_ROOT}/parsing-out/synthetic-csw/hi/synthetic-csw-hi-Qwen3-8B-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/hi/synthetic-csw-hi-Qwen3-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language hi > ${CSR_ROOT}/parsing-out/synthetic-csw/hi/synthetic-csw-hi-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/hi/synthetic-csw-hi-Qwen3-8B-test-v13.txt