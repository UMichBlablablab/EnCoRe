# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-eval/native-bridge-hi-Qwen3-8B-v10.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language hi > parsing-out/native-langbridge/hi/native-bridge-hi-Qwen3-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-test/native-bridge-hi-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language hi > parsing-out/native-langbridge/hi/native-bridge-hi-Qwen3-8B-test-v13.txt
