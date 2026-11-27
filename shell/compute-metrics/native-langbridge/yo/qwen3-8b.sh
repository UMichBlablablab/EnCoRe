python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-8B/reasoning-eval/v10 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-8B/reasoning-eval/native-bridge-yo-Qwen3-8B-v10.jsonl \
    --model Qwen/Qwen3-8B \
    --language yo > parsing-out/native-langbridge/yo/native-bridge-yo-Qwen3-8B-v10.txt