python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language hin_deva > parsing-out/native-langbridge/hi/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/native-langbridge/hi/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt
