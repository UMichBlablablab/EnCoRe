# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-v13.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language id > parsing-out/langbridge/id/langbridge-id-Phi-4-reasoning-v13.txt

# tail -n 10 parsing-out/langbridge/id/langbridge-id-Phi-4-reasoning-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language id > parsing-out/langbridge/id/langbridge-id-Phi-4-reasoning-test-v13.txt

tail -n 10 parsing-out/langbridge/id/langbridge-id-Phi-4-reasoning-test-v13.txt