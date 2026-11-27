# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/phi-4-mt-hi-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language hi > ${CSR_ROOT}/parsing-out/mt/hi/phi-4-mt-hi-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/hi/phi-4-mt-hi-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/phi-4-mt-hi-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hi > ${CSR_ROOT}/parsing-out/mt/hi/phi-4-mt-hi-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/hi/phi-4-mt-hi-test-v13.txt