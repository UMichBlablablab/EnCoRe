# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl

# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ig-verified-all.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta.jsonl

python scripts/assemble_improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl > \
    parsing-out/ig-improved-mt-cot-compilation-log-v13.txt

python scripts/assemble_improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl > \
    parsing-out/ig-improved-mt-answers-compilation-log-v13.txt

python scripts/add_metadata2improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ig-verified-all.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-v13.jsonl

python scripts/add_metadata2improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-v13.jsonl
