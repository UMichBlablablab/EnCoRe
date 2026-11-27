# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language sw > ${CSR_ROOT}/parsing-out/parallel-prompts/sw/phi4.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/sw/phi4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language sw > ${CSR_ROOT}/parsing-out/parallel-prompts/sw/pp-sw-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/sw/pp-sw-Phi-4-reasoning-test-v13.txt