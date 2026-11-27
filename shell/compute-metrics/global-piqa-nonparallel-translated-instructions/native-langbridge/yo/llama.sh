python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language yor_latn > parsing-out/native-langbridge/yo/native-bridge-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/native-langbridge/yo/native-bridge-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.txt
