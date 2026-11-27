# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ig > parsing-out/baseline/ig/base-ig-Phi-4-reasoning.txt

# tail -n 10 parsing-out/baseline/ig/base-ig-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ig > parsing-out/baseline/ig/base-ig-Phi-4-reasoning-test-v13.txt

tail -n 10 parsing-out/baseline/ig/base-ig-Phi-4-reasoning-test-v13.txt