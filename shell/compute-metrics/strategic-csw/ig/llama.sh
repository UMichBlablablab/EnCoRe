# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ig-deepseek-llama-v13.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language ig > ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-deepseek-llama-v13.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-deepseek-llama-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ig-deepseek-llama-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ig > ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-deepseek-llama-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/strategic-csw/ig/strategic-csw-ig-deepseek-llama-test-v13.txt