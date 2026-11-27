python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/base-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model Qwen/Qwen3-8B \
    --language yor_latn > parsing-out/baseline/yo/base-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/baseline/yo/base-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt
