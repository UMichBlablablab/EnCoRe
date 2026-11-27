python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/synthetic-csw-yo-Phi-4-reasoning-v10.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yo > ${CSR_ROOT}/parsing-out/synthetic-csw/yo/synthetic-csw-yo-Phi-4-reasoning-v10.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/yo/synthetic-csw-yo-Phi-4-reasoning-v10.txt