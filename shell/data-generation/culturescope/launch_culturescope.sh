#!/bin/bash                                                                                                                        
#SBATCH --job-name=culturescope          # Job name                                                                               
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00                   # Max wall time (10 minutes)  <-- UPDATE THIS 

## Pick how many GPUs you need. 
#SBATCH --gres=gpu:A100:2                                                               
                                                                                                                                   
# Update below
date       
python prompt_hard_negative_mcq.py --output_dir ${CSR_WORK}/reasoning-behavior/culture_scope/Magistral-Small-2506 --model_dir mistralai/Magistral-Small-2506 --num_samples 50 --gpus 2 --mem_util 0.2 --debug
date