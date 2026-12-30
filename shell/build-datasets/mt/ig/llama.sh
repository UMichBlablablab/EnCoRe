export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/curate_mt.py \
  --src ibo \
  --tgt eng \
  --tokens 1000000 \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9 \
  --n 100000 \
  --max_out_tokens 4096

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/mt/ig/deepseek-ai-DeepSeek-R1-Distill-Llama-8B-v9.png
