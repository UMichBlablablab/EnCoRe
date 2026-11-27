export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

python scripts/build_language_parallel_prompts.py \
    --language ms \
    --model mistralai/Ministral-3-14B-Reasoning-2512 \
    --token_budget 1000000 \
    --max_out_tokens 4096 \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/mistralai/Ministral-3-14B-Reasoning-2512 \
      --exclude data/reasoning-eval/ms data/reasoning-test/ms

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/mistralai/Ministral-3-14B-Reasoning-2512/train \
    1