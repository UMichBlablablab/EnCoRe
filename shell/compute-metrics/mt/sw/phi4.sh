# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/mt-sw-microsoft-phi4-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language sw > ${CSR_ROOT}/parsing-out/mt/sw/mt-sw-microsoft-phi4-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/sw/mt-sw-microsoft-phi4-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/mt-sw-microsoft-phi4-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language sw > ${CSR_ROOT}/parsing-out/mt/sw/mt-sw-microsoft-phi4-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/sw/mt-sw-microsoft-phi4-test-v13.txt