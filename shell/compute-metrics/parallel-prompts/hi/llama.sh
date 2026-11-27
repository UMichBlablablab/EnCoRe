# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-deepseek-llama-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language hi > ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-deepseek-llama-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-deepseek-llama-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-deepseek-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language hi > ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-deepseek-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-deepseek-llama-test-v13.txt