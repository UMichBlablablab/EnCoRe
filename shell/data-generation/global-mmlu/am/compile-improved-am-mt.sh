# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-mt-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-mt-outputs-compiled.jsonl

# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509/improved-mt-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509/improved-mt-outputs-compiled.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-mt-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-am-mt-cot-with-meta.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509/improved-mt-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509/improved-am-mt-answers-with-meta.jsonl

# Total entries processed: 324192
# Rejected improvements: 28498
# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl

# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta.jsonl

python scripts/assemble_improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl \
    > parsing-out/am-improved-mt-cot-compilation-log-v13.txt

python scripts/assemble_improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl \
    > parsing-out/am-improved-mt-ans-compilation-log-v13.txt

python scripts/add_metadata2improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-v13.jsonl

python scripts/add_metadata2improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-outputs-compiled-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-v13.jsonl
