# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ig > parsing-out/langbridge/ig/langbridge-ig-Phi-4-reasoning-v10.txt

# tail -n 10 parsing-out/langbridge/ig/langbridge-ig-Phi-4-reasoning-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ig > parsing-out/langbridge/ig/langbridge-ig-Phi-4-reasoning-test-v13.txt

tail -n 10 parsing-out/langbridge/ig/langbridge-ig-Phi-4-reasoning-test-v13.txt