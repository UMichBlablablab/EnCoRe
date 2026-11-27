python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/test/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-en-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language eng_latn > parsing-out/baseline/en/base-en-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel.txt

tail -n 10 parsing-out/baseline/en/base-en-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel.txt
