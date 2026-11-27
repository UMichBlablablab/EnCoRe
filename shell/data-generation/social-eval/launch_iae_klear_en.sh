#!/bin/bash
#SBATCH --job-name=iae-en      # Job name
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:1          

start_time=$(date +%s)
python run_iae.py --model Kwai-Klear/Klear-Reasoner-8B --data_path data/interpersonal_abilities_data.json --lang en --output data/social_eval/Klear-Reasoner-8B/iae_results_en_test.json --gpus 1 --exclude social_eval_iae_dev_ids.txt --num_samples 50 --mem_util 0.75
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"