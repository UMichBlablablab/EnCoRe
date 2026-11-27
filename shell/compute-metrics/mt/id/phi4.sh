# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/phi-4-mt-id-reasoning-eval.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language id > ${CSR_ROOT}/parsing-out/mt/id/mt-id-microsoft-phi4.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/mt/id/mt-id-microsoft-phi4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/phi-4-mt-id-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language id > ${CSR_ROOT}/parsing-out/mt/id/phi-4-mt-id-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/mt/id/phi-4-mt-id-reasoning-test-v13.txt