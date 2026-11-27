python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/Qwen/Qwen3-8B/reasoning-eval/v10/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/Qwen/Qwen3-8B/synthetic-csw-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language yor_latn > parsing-out/synthetic-csw/yo/synthetic-csw-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel.txt

tail -n 10 parsing-out/synthetic-csw/yo/synthetic-csw-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel.txt
