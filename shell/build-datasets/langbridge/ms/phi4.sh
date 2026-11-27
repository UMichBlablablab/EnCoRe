export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ms-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-stitched.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/v10 \
#     --reasoning_language en \
#     --tgt_language ms \
#     --model microsoft/Phi-4-reasoning \
#     --token_budget 1000000 \
#     --exclude data/reasoning-eval/ms data/reasoning-test/ms \
#     --max_output_tokens 4096 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/v10/train \
#     --model microsoft/Phi-4-reasoning \
#     figures/langbridge/ms/phi4-v10.png

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ms-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/v13 \
    --reasoning_language en \
    --tgt_language ms \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --exclude data/reasoning-eval/ms data/reasoning-test/ms \
    --max_output_tokens 4983 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/v13/train \
    --model microsoft/Phi-4-reasoning \
    figures/langbridge/ms/phi4-v13.png