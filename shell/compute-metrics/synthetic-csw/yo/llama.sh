python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-yo-Llama-8B-v10.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language yo > ${CSR_ROOT}/parsing-out/synthetic-csw/yo/synthetic-csw-yo-Llama-8B-v10.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/yo/synthetic-csw-yo-Llama-8B-v10.txt