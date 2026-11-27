# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language hi > ${CSR_ROOT}/parsing-out/parallel-prompts/hi/qwen3-8b.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/hi/qwen3-8b.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language hi > ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-Qwen3-8B-test-v13.txt