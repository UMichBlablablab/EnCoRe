export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/build_language_parallel_prompts.py \
    --language ms \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/v4 \
      --exclude data/reasoning-eval/ms data/reasoning-test/ms

python scripts/show_dataset.py ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/v4/train 1
