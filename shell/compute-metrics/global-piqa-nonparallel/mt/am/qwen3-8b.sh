python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language amh_ethi > parsing-out/mt/am/mt-am-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/mt/am/mt-am-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
