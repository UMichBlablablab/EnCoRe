python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/synthetic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language zsm_latn > parsing-out/synthetic-csw/ms/synthetic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/synthetic-csw/ms/synthetic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt
