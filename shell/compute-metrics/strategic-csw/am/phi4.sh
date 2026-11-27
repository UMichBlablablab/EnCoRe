# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/reasoning-eval/v6 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/strategic-csw-am-microsoft-Phi-4-reasoning-v6.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language am > ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-microsoft-Phi-4-reasoning-v6.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-microsoft-Phi-4-reasoning-v6.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/strategic-csw-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language am > ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-microsoft-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/am/strategic-csw-am-microsoft-Phi-4-reasoning-test-v13.txt