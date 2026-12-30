export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/curate_mt.py \
  --src yor \
  --tgt eng \
  --tokens 1000000 \
  --model Qwen/Qwen3-8B \
  --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/v6 \
  --n 100000 \
  --max_out_tokens 4096

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/v6/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/v6/train \
  --model Qwen/Qwen3-8B \
  figures/mt/yo/qwen3-8b.png
