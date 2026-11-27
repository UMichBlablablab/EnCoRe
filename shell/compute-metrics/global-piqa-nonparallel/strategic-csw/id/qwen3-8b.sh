python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/strategic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language ind_latn > parsing-out/strategic-csw/id/strategic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/strategic-csw/id/strategic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
