#!/bin/bash                                                                                                                        
#SBATCH --job-name=cultural-bench          # Job name                                                                               
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00                   # Max wall time (10 minutes)  <-- UPDATE THIS 

#SBATCH --gres=gpu:A6000:2               # EXAMPLE 2: Request 2 A6000 GPU                                                                  
                                                                                                                                   
# Update below                                                                                                            
python prompt_cultural_bench.py --output_dir ${CSR_WORK}/reasoning-behavior/cultural_bench/Klear-Reasoner-8B/hard --model_dir Kwai-Klear/Klear-Reasoner-8B --num_samples 50 --gpus 2