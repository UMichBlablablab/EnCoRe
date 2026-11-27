python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ind_latn > parsing-out/mt/id/mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/mt/id/mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt
