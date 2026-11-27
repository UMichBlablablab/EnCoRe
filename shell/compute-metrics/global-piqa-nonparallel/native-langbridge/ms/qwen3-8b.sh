python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/native-bridge-ms-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language zsm_latn > parsing-out/native-langbridge/ms/native-bridge-ms-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/native-langbridge/ms/native-bridge-ms-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
