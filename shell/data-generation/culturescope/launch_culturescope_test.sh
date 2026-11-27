#!/bin/bash
#SBATCH --job-name=cs      # Job name
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:1            

start_time=$(date +%s)
python prompt_hard_negative_mcq.py --output_dir ${CSR_WORK}/reasoning-behavior/culture_scope/Magistral-Small-2506/test --model_dir mistralai/Magistral-Small-2506 --num_samples 50 --gpus 1 --exclude culture_scope_dev_ids.txt
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"