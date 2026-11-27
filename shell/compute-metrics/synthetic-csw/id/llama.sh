# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language id > ${CSR_ROOT}/parsing-out/synthetic-csw/id/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/id/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language id > ${CSR_ROOT}/parsing-out/synthetic-csw/id/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/id/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13.txt