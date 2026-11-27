python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/test/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning-test-global-piqa-nonparallel-translated-instructions.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language zsm_latn > parsing-out/baseline/ms/base-ms-Phi-4-reasoning-test-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/baseline/ms/base-ms-Phi-4-reasoning-test-global-piqa-nonparallel-translated-instructions.txt
