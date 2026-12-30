#!/bin/bash                                                                                                                        
#SBATCH --job-name=cultural-bench
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A6000:2
                                                                                                                                   
python prompt_cultural_bench.py --output_dir ${CSR_WORK}/reasoning-behavior/cultural_bench/Klear-Reasoner-8B/hard --model_dir Kwai-Klear/Klear-Reasoner-8B --num_samples 50 --gpus 2
