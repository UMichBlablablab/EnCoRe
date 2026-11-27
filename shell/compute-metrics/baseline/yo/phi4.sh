# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-microsoft-Phi-4-reasoning.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language yo > parsing-out/baseline/yo/base-yo-microsoft-Phi-4-reasoning.txt

# tail -n 10 parsing-out/baseline/yo/base-yo-microsoft-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language yo > parsing-out/baseline/yo/base-yo-microsoft-Phi-4-reasoning-test-v13.txt

tail -n 10 parsing-out/baseline/yo/base-yo-microsoft-Phi-4-reasoning-test-v13.txt