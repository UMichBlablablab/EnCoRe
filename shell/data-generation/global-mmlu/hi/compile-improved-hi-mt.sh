
# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled.jsonl

# python scripts/assemble_improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers-postcleaned-2026-03-04.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta.jsonl

# python scripts/add_metadata2improved_mt.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-rr-hi-mt-cot-with-meta.jsonl

python scripts/assemble_improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-v13.jsonl > \
    parsing-out/hi-improved-mt-ans-compilation-log-v13.txt

python scripts/assemble_improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-v13.jsonl > \
    parsing-out/hi-improved-mt-cot-compilation-log-v13.txt

python scripts/add_metadata2improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers-postcleaned-2026-03-04.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl

python scripts/add_metadata2improved_mt.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl

