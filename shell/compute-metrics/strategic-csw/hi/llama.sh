# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-hi-llama-v9.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language hi > ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-llama-v9.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-llama-v9.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13\
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-hi-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language hi > ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-llama-test-v13.txt