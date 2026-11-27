# Gemma-4 Swahili variant of langbridge/sw/phi4.sh (v14 data; see README, "Swahili MT post-processing").
if [ -e "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/microsoft/Phi-4-reasoning/v14" ]; then echo "Refusing to overwrite existing ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/microsoft/Phi-4-reasoning/v14" >&2; exit 1; fi
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v14.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/microsoft/Phi-4-reasoning/v14 \
    --reasoning_language en \
    --tgt_language sw \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw \
    --max_output_tokens 4832 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/microsoft/Phi-4-reasoning/v14/train \
    1

python scripts/visualize_tokens.py \
    --model microsoft/Phi-4-reasoning \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/microsoft/Phi-4-reasoning/v14/train \
    figures/langbridge/sw/phi4-gemma-v14.png
