# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language yo > ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-Phi-4.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-Phi-4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yo > ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-Phi-4-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/yo/mt-yo-Phi-4-test-v13.txt