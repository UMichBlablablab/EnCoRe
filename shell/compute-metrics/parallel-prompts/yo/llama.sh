# 

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/parallel-prompts-yo-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language yo > ${CSR_ROOT}/parsing-out/parallel-prompts/yo/parallel-prompts-yo-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/yo/parallel-prompts-yo-llama-test-v13.txt