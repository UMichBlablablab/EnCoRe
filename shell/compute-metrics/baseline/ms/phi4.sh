# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ms > parsing-out/baseline/ms/base-ms-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/test \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ms > parsing-out/baseline/ms/base-ms-Phi-4-reasoning-test-v13.txt
