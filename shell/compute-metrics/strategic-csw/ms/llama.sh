# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ms-llama-v9.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language ms > ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-llama-v9.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-llama-v9.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ms-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ms > ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-llama-test-v13.txt