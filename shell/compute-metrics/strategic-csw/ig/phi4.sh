# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-microsoft-Phi-4-reasoning-v13.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ig > ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-microsoft-Phi-4-reasoning-v13.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-microsoft-Phi-4-reasoning-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ig > ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.txt