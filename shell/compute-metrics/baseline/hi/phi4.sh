# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/base-hi-microsoft-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language hi > parsing-out/baseline/hi/base-hi-microsoft-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/base-hi-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hi > parsing-out/baseline/hi/base-hi-microsoft-Phi-4-reasoning-test-v13.txt
