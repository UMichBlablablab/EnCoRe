python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ms > ${CSR_ROOT}/parsing-out/synthetic-csw/ms/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/ms/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.txt
