# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-id-DeepSeek-R1-Distill-Llama-8B-v13.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language id > parsing-out/langbridge/id/langbridge-id-DeepSeek-R1-Distill-Llama-8B-v13.txt

# tail -n 10 parsing-out/langbridge/id/langbridge-id-DeepSeek-R1-Distill-Llama-8B-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language id > parsing-out/langbridge/id/langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13.txt

tail -n 10 parsing-out/langbridge/id/langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13.txt