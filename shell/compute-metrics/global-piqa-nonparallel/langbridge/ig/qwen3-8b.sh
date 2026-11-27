python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/langbridge-ig-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language ibo_latn > parsing-out/langbridge/ig/langbridge-ig-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/langbridge/ig/langbridge-ig-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
