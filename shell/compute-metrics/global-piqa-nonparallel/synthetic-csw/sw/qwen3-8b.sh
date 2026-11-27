python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language swh_latn > parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
