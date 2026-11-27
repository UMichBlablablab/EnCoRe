# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language yo > ${CSR_ROOT}/parsing-out/parallel-prompts/yo/phi4.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/yo/phi4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yo > ${CSR_ROOT}/parsing-out/parallel-prompts/yo/pp-yo-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/yo/pp-yo-Phi-4-reasoning-test-v13.txt