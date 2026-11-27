# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/reasoning-eval/v9 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/strategic-csw-hi-microsoft-Phi-4-reasoning-v9.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language hi > ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-microsoft-Phi-4-reasoning-v9.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-microsoft-Phi-4-reasoning-v9.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/strategic-csw-hi-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hi > ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-microsoft-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/hi/strategic-csw-hi-microsoft-Phi-4-reasoning-test-v13.txt