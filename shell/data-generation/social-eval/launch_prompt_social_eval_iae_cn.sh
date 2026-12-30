#!/bin/bash                                                                                                                        
#SBATCH --job-name=social_eval
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A100:1
                                                                                                                                   
python run_iae.py --model Kwai-Klear/Klear-Reasoner-8B-SFT --data_path data/interpersonal_abilities_data.json --lang cn --output ${CSR_WORK}/reasoning-behavior/social_eval/Klear-Reasoner-8B-SFT/iae_results_cn.json --gpus 1
