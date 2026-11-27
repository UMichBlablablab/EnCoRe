# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-results.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ig > ${CSR_ROOT}/parsing-out/parallel-prompts/ig/qwen3-8b.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/ig/qwen3-8b.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-results-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ig > ${CSR_ROOT}/parsing-out/parallel-prompts/ig/pp-ig-Qwen3-8B-results-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/ig/pp-ig-Qwen3-8B-results-test-v13.txt