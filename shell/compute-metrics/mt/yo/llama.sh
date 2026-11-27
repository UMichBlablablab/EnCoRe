# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-llama-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language yo > ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-llama-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-llama-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language yo > ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-llama-test-v13.txt