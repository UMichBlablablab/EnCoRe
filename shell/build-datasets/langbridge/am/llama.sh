export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-stitched-v13.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13 \
    --reasoning_language en \
    --tgt_language am \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --exclude data/reasoning-eval/am data/reasoning-test/am \
    --max_output_tokens 14658 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/langbridge/am/llama-v13.png
