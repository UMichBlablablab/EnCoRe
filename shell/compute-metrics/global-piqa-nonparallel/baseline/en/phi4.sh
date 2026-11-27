python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/microsoft/Phi-4-reasoning/test/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/microsoft/Phi-4-reasoning/base-en-Phi-4-reasoning-test-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language eng_latn > parsing-out/baseline/en/base-en-Phi-4-reasoning-test-global-piqa-nonparallel.txt

tail -n 10 parsing-out/baseline/en/base-en-Phi-4-reasoning-test-global-piqa-nonparallel.txt
