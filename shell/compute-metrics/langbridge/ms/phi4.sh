# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi4-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ms > ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Phi4-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Phi4-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi4-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ms > ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Phi4-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/langbridge/ms/langbridge-ms-Phi4-test-v13.txt