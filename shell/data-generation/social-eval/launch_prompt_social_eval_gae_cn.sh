#!/bin/bash                                                                                                                        
#SBATCH --job-name=gae_cn
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A6000:2
                                                                                                                                   
date 
python run_gae.py --model Kwai-Klear/Klear-Reasoner-8B --data_path data/worldtree_data.json --lang cn --output ${CSR_WORK}/reasoning-behavior/social_eval/Klear-Reasoner-8B/gae_results_cn.json --gpus 2 --num_samples 50
date
