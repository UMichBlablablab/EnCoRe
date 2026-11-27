# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language am > parsing-out/baseline/am/base-am-Qwen3-8B.txt

# tail -n 10 parsing-out/baseline/am/base-am-Qwen3-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language am > parsing-out/baseline/am/base-am-Qwen3-8B-test-v13.txt

tail -n 10 parsing-out/baseline/am/base-am-Qwen3-8B-test-v13.txt