# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language sw > ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Phi-4-reasoning-v10.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Phi-4-reasoning-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language sw > ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/sw/synthetic-csw-sw-Phi-4-reasoning-test-v13.txt