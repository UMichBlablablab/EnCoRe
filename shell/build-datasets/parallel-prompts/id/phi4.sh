export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

python scripts/build_language_parallel_prompts.py \
    --language id \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning \
        --exclude data/reasoning-eval/id data/reasoning-test/id \
        --max_out_tokens 4096

  python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/train \
    1
