# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-deepseek-llama8b-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language hi > ${CSR_ROOT}/parsing-out/mt/hi/mt-hi-deepseek-llama8b-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/hi/mt-hi-deepseek-llama8b-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-deepseek-llama8b-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language hi > ${CSR_ROOT}/parsing-out/mt/hi/mt-hi-deepseek-llama8b-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/hi/mt-hi-deepseek-llama8b-test-v13.txt