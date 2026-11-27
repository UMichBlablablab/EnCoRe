python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/langbridge-id-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language ind_latn > parsing-out/langbridge/id/langbridge-id-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/langbridge/id/langbridge-id-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
