python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language zsm_latn > parsing-out/mt/ms/mt-ms-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/mt/ms/mt-ms-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
