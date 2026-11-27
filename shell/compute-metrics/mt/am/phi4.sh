# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/mt-am-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language am > ${CSR_ROOT}/parsing-out/mt/am/mt-am-Phi-4-reasoning.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/am/mt-am-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/mt-am-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language am > ${CSR_ROOT}/parsing-out/mt/am/mt-am-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/am/mt-am-Phi-4-reasoning-test-v13.txt