#!/bin/bash                                                                                                                        
#SBATCH --job-name=culturescope
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A100:2
                                                                                                                                   
date       
python prompt_hard_negative_mcq.py --output_dir ${CSR_WORK}/reasoning-behavior/culture_scope/Magistral-Small-2506 --model_dir mistralai/Magistral-Small-2506 --num_samples 50 --gpus 2 --mem_util 0.2 --debug
date
