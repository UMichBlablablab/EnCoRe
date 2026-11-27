# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/pp-am-Qwen3-8B-results.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language am > parsing-out/parallel-prompts/am/qwen3-8b.txt

# tail -n 10 parsing-out/parallel-prompts/am/qwen3-8b.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/pp-am-Qwen3-8B-results-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language am > parsing-out/parallel-prompts/am/pp-am-Qwen3-8B-results-test-v13.txt

tail -n 10 parsing-out/parallel-prompts/am/pp-am-Qwen3-8B-results-test-v13.txt