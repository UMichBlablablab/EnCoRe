python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/test/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B-test-global-piqa-nonparallel-translated-instructions.jsonl \
    --model Qwen/Qwen3-8B \
    --language zsm_latn > parsing-out/baseline/ms/base-ms-Qwen3-8B-test-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/baseline/ms/base-ms-Qwen3-8B-test-global-piqa-nonparallel-translated-instructions.txt
