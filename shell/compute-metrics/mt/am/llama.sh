# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-am-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language am > ${CSR_ROOT}/parsing-out/mt/am/mt-am-DeepSeek-R1-Distill-Llama-8B-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/am/mt-am-DeepSeek-R1-Distill-Llama-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language am > ${CSR_ROOT}/parsing-out/mt/am/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/am/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13.txt