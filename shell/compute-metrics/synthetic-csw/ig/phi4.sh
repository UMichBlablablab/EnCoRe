# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-v13.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ig > ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Phi-4-reasoning-v13.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Phi-4-reasoning-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ig > ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Phi-4-reasoning-test-v13.txt