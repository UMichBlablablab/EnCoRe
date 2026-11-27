python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language swh_latn > parsing-out/native-langbridge/sw/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/native-langbridge/sw/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt
