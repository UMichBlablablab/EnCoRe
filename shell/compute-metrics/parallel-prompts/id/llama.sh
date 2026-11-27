# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-pp-id-reasoning-eval-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language id > ${CSR_ROOT}/parsing-out/parallel-prompts/id/pp-id-llama-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/id/pp-id-llama-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-pp-id-reasoning-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language id > ${CSR_ROOT}/parsing-out/parallel-prompts/id/llama-pp-id-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/id/llama-pp-id-reasoning-test-v13.txt