# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-v13.jsonl \
#     --model Qwen/Qwen3-8B \
#     --language ig > ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Qwen3-8B-v13.txt

# tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Qwen3-8B-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-test-v13.jsonl \
    --model Qwen/Qwen3-8B \
    --language ig > ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Qwen3-8B-test-v13.txt

tail -n 10 ${CSR_ROOT}/parsing-out/synthetic-csw/ig/synthetic-csw-ig-Qwen3-8B-test-v13.txt