python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/pp-yo-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    --model Qwen/Qwen3-8B \
    --language yor_latn > parsing-out/parallel-prompts/yo/pp-yo-Qwen3-8B-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/parallel-prompts/yo/pp-yo-Qwen3-8B-test-v13-global-piqa-nonparallel.txt
