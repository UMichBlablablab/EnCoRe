python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language hin_deva > parsing-out/strategic-csw/hi/strategic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/strategic-csw/hi/strategic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
