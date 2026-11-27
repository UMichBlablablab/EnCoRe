# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/pp-hi-microsoft-Phi-4-reasoning.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language hi > ${CSR_ROOT}/parsing-out/parallel-prompts/hi/phi4.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/hi/phi4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/pp-hi-microsoft-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hi > ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-microsoft-Phi-4-reasoning-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/parallel-prompts/hi/pp-hi-microsoft-Phi-4-reasoning-test-v13.txt