export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

python scripts/curate_mt.py \
  --src ind \
  --tgt eng \
  --tokens 1000000 \
  --model microsoft/Phi-4-reasoning \
  --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning \
  --n 100000 \
  --max_out_tokens 4096

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/train 1
