# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ig-llama-v9.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language ig > parsing-out/baseline/ig/base-ig-llama-v9.txt

# tail -n 10 parsing-out/baseline/ig/base-ig-llama-v9.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ig-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ig > parsing-out/baseline/ig/base-ig-llama-test-v13.txt

tail -n 10 parsing-out/baseline/ig/base-ig-llama-test-v13.txt