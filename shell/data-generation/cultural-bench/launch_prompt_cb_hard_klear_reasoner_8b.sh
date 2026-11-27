#!/bin/bash
#SBATCH --job-name=cb-hard-rl         # Job name
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:1             # EXAMPLE 2: Request 2 A6000 GPU

# Update below
start_time=$(date +%s)
python prompt_cultural_bench.py --output_dir ${CSR_WORK}/reasoning-behavior/cultural_bench/Klear-Reasoner-8B/test/hard --model_dir Kwai-Klear/Klear-Reasoner-8B --num_samples 50 --gpus 1 --exclude Klear-Reasoner-8B-cultural-bench-hard-dev-ids.txt
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"