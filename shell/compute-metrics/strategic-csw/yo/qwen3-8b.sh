# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/strategic-csw-yo-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language yo > ${CSR_ROOT}/parsing-out/strategic-csw/yo/strategic-csw-yo-Qwen3-8B.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/yo/strategic-csw-yo-Qwen3-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/strategic-csw-yo-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language yo > ${CSR_ROOT}/parsing-out/strategic-csw/yo/strategic-csw-yo-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/yo/strategic-csw-yo-Qwen3-8B-test-v13.txt