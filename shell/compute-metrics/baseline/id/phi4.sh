# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-phi4.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language id > parsing-out/baseline/id/base-id-phi4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-phi4-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language id > parsing-out/baseline/id/base-id-phi4-test-v13.txt
