export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-stitched.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/v10 \
#     --reasoning_language en \
#     --tgt_language id \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --exclude data/reasoning-eval/id data/reasoning-test/id \
#     --max_output_tokens 4096 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/v10/train \
#     --model Qwen/Qwen3-8B \
#     figures/langbridge/id/qwen3-8b-v10.png

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/v13 \
    --reasoning_language en \
    --tgt_language id \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --exclude data/reasoning-eval/id data/reasoning-test/id \
    --max_output_tokens 5389 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/v13/train \
    --model Qwen/Qwen3-8B \
    figures/langbridge/id/qwen3-8b-v13.png