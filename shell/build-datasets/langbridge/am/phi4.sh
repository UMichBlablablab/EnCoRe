export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-v10-stitched.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v10 \
#     --reasoning_language en \
#     --tgt_language am \
#     --model microsoft/Phi-4-reasoning \
#     --token_budget 1000000 \
#     --exclude data/reasoning-eval/am data/reasoning-test/am \
#     --max_output_tokens 4096 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v10/train \
#     --model microsoft/Phi-4-reasoning \
#     figures/langbridge/am/phi4-v10.png

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v11-stitched.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v11 \
#     --reasoning_language en \
#     --tgt_language am \
#     --model microsoft/Phi-4-reasoning \
#     --token_budget 1000000 \
#     --exclude data/reasoning-eval/am data/reasoning-test/am \
#     --max_output_tokens 16000 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v11/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v11/train \
#     --model microsoft/Phi-4-reasoning \
#     figures/langbridge/am/phi4-v11.png

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-stitched-v13.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v13 \
    --reasoning_language en \
    --tgt_language am \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --exclude data/reasoning-eval/am data/reasoning-test/am \
    --max_output_tokens 15999 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/v13/train \
    --model microsoft/Phi-4-reasoning \
    figures/langbridge/am/phi4-v13.png