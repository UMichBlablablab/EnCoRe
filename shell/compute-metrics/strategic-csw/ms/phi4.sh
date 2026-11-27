# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ms > ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-microsoft-Phi-4-reasoning.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-microsoft-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ms > ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ms/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.txt