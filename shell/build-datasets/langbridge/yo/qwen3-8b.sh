export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-mt-answers-with-meta-filtered-stitched-v10.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v10 \
#     --reasoning_language en \
#     --tgt_language yo \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v10/train \
#     --model Qwen/Qwen3-8B \
#     figures/langbridge/yo/qwen3-8b-v10.png

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-with-meta-filtered-stitched-v11.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v11 \
#     --reasoning_language en \
#     --tgt_language yo \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v11/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v11/train \
#     --model Qwen/Qwen3-8B \
#     figures/langbridge/yo/qwen3-8b-v11.png

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v13 \
    --reasoning_language en \
    --tgt_language yo \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --max_output_tokens 8093 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/v13/train \
    --model Qwen/Qwen3-8B \
    figures/langbridge/yo/qwen3-8b-v13.png