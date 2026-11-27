python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/reasoning-test/v14/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl \
    --model Qwen/Qwen3-8B \
    --language swh_latn > parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/synthetic-csw/sw/synthetic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.txt
