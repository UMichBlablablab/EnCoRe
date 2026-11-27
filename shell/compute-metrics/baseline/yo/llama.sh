# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-yo-llama-v9.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language yo > parsing-out/baseline/yo/base-yo-llama-v9.txt

# tail -n 10 parsing-out/baseline/yo/base-yo-llama-v9.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-yo-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language yo > parsing-out/baseline/yo/base-yo-llama-test-v13.txt

tail -n 10 parsing-out/baseline/yo/base-yo-llama-test-v13.txt