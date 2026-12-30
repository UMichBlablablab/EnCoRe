export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/curate_mt.py \
  --src hin \
  --tgt eng \
  --tokens 1000000 \
  --model microsoft/Phi-4-reasoning \
  --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/v10 \
  --n 100000 \
  --max_out_tokens 4096

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/v10/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/v10/train \
  --model microsoft/Phi-4-reasoning \
  figures/mt/hi/phi4-v10.png
