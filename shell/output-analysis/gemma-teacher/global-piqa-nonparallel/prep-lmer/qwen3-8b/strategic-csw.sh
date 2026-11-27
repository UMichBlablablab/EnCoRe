python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/strategic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel.jsonl \
    postprocessed-results-gemma/global-piqa-nonparallel/strategic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning (Gemma demonstrations)" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 59.13 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl
