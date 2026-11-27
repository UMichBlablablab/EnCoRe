#!/bin/bash
#SBATCH --job-name=iae-cn-sft      # Job name
#SBATCH --output=slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:1           

start_time=$(date +%s)
python run_iae.py --model Kwai-Klear/Klear-Reasoner-8B-SFT --data_path data/interpersonal_abilities_data.json --lang cn --output social_eval/Klear-Reasoner-8B/iae_results_cn_test.json --gpus 2 --exclude social_eval_iae_dev_ids.txt --num_samples 50
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"