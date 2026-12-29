# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-eval/native-bridge-ms-Qwen3-8B-v10.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ms > parsing-out/native-langbridge/ms/native-bridge-ms-Qwen3-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-test/native-bridge-ms-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ms > parsing-out/native-langbridge/ms/native-bridge-ms-Qwen3-8B-test-v13.txt
