python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-8B/reasoning-eval/v10/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-8B/native-bridge-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language yor_latn > parsing-out/native-langbridge/yo/native-bridge-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel.txt

tail -n 10 parsing-out/native-langbridge/yo/native-bridge-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel.txt
