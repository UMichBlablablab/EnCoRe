python utils/chunk_jsonl.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-with-meta-filtered-v9-bad-translations.jsonl \
    --output_prefix ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2am-retranslated-answers-src \
    --chunk_size 1000

python utils/chunk_jsonl.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-am-mt-cot-with-meta-filtered-v9-bad.jsonl \
    --output_prefix ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2am-retranslated-cot-src \
    --chunk_size 1000
