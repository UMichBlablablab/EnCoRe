# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-sw-llama-v9.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language sw > parsing-out/baseline/sw/base-sw-llama-v9.txt

# tail -n 10 parsing-out/baseline/sw/base-sw-llama-v9.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-sw-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language sw > parsing-out/baseline/sw/base-sw-llama-test-v13.txt

tail -n 10 parsing-out/baseline/sw/base-sw-llama-test-v13.txt