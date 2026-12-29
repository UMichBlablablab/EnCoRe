# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/native-bridge-id-Qwen3-8B-v10.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language id > parsing-out/native-langbridge/id/native-bridge-id-Qwen3-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/native-bridge-id-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language id > parsing-out/native-langbridge/id/native-bridge-id-Qwen3-8B-test-v13.txt
