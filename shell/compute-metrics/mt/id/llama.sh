# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-llama-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language id > ${CSR_ROOT}/parsing-out/mt/id/mt-id-llama-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/id/mt-id-llama-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-llama-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language id > ${CSR_ROOT}/parsing-out/mt/id/mt-id-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/id/mt-id-llama-test-v13.txt