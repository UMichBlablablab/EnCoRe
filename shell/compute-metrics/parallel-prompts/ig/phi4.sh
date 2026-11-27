# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/reasoning-eval \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/pp-ig-phi4-results.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ig > parsing-out/parallel-prompts/ig/phi4.txt

# tail -n 10 parsing-out/parallel-prompts/ig/phi4.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/pp-ig-phi4-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ig > parsing-out/parallel-prompts/ig/pp-ig-phi4-test-v13.txt

tail -n 10 parsing-out/parallel-prompts/ig/pp-ig-phi4-test-v13.txt