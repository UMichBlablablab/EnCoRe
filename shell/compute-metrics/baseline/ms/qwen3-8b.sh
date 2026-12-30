# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/eval-out \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ms > parsing-out/baseline/ms/base-ms-Qwen3-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/test \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B-test.jsonl \
    --model Qwen/Qwen3-8B \
    --language ms > parsing-out/baseline/ms/base-ms-Qwen3-8B-test.txt
