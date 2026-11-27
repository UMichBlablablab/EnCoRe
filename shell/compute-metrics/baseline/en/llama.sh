# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-en-llama.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language en > parsing-out/baseline/en/base-en-llama.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/test \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-en-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language en > parsing-out/baseline/en/base-en-llama-test-v13.txt