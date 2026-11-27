python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language swh_latn > parsing-out/baseline/sw/base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/baseline/sw/base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
