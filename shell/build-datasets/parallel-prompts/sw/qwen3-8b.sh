export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

python scripts/build_language_parallel_prompts.py \
    --language sw \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B \
      --exclude data/reasoning-eval/sw data/reasoning-test/sw \
      --max_out_tokens 4096

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/train 1
