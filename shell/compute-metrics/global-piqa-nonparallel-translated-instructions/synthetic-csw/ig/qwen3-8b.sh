python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model Qwen/Qwen3-8B \
    --language ibo_latn > parsing-out/synthetic-csw/ig/synthetic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/synthetic-csw/ig/synthetic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt
