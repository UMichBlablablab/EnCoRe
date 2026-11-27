# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ms-Llama-8B-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language ms > ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Llama-8B-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Llama-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ms-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ms > ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Llama-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Llama-8B-test-v13.txt