# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language sw > parsing-out/baseline/sw/base-sw-Phi-4-reasoning.txt

# tail -n 10 parsing-out/baseline/sw/base-sw-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language sw > parsing-out/baseline/sw/base-sw-Phi-4-reasoning-test-v13.txt

tail -n 10 parsing-out/baseline/sw/base-sw-Phi-4-reasoning-test-v13.txt