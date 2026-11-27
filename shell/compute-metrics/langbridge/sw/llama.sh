# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-sw-llama-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language sw > ${CSR_ROOT}/parsing-out/langbridge/sw/langbridge-sw-llama-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/sw/langbridge-sw-llama-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-sw-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language sw > ${CSR_ROOT}/parsing-out/langbridge/sw/langbridge-sw-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/sw/langbridge-sw-llama-test-v13.txt