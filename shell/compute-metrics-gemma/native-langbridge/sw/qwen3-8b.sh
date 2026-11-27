python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/reasoning-test/v14 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/native-bridge-sw-Qwen3-8B-gemma-test-v14.jsonl \
    --model Qwen/Qwen3-8B \
    --language sw > parsing-out/native-langbridge/sw/native-bridge-sw-Qwen3-8B-gemma-test-v14.txt

tail -n 10 parsing-out/native-langbridge/sw/native-bridge-sw-Qwen3-8B-gemma-test-v14.txt
