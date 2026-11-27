python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language zsm_latn > parsing-out/langbridge/ms/langbridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/langbridge/ms/langbridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt
