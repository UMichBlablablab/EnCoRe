export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/build_language_parallel_prompts.py \
    --language am \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning \
    --exclude data/reasoning-eval/am data/reasoning-test/am \
    --max_out_tokens 4096

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/train \
  --model microsoft/Phi-4-reasoning \
  figures/parallel-prompts/am/phi4.png
