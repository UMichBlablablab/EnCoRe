python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/test/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ms-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language zsm_latn > parsing-out/baseline/ms/base-ms-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/baseline/ms/base-ms-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel-translated-instructions.txt
