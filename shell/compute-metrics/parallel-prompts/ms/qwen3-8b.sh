# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/eval-v4 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-v4.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ms > ${CSR_ROOT}/parsing-out/parallel-prompts/ms/qwen3-8b-v4.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/ms/qwen3-8b-v4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ms > ${CSR_ROOT}/parsing-out/parallel-prompts/ms/qwen3-8b-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/ms/qwen3-8b-test-v13.txt