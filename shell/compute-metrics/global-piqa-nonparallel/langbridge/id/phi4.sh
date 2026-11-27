python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ind_latn > parsing-out/langbridge/id/langbridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/langbridge/id/langbridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt
