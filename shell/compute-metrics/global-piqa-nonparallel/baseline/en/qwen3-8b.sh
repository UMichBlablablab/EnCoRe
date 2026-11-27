python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B/test/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B/base-en-Qwen3-8B-test-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language eng_latn > parsing-out/baseline/en/base-en-Qwen3-8B-test-global-piqa-nonparallel.txt

tail -n 10 parsing-out/baseline/en/base-en-Qwen3-8B-test-global-piqa-nonparallel.txt
