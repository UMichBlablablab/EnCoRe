#!/bin/bash
#SBATCH --job-name=ministral        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}
export VLLM_WORKER_MULTIPROC_METHOD=spawn

start_time=$(date +%s)

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
nvidia-smi
python -c "import torch; print('cuda_available=', torch.cuda.is_available(), 'device_count=', torch.cuda.device_count())"

# https://huggingface.co/google/gemma-3-12b-it/discussions/25#:~:text=Based%20on%20official%20recommendations%20from,Top_P:%200.95
python scripts/evaluate_reasoning.py \
    --model_path mistralai/Ministral-3-14B-Reasoning-2512 \
    --data_path data/reasoning-eval/en \
    --temperature 0.7 \
    --top_p 0.95 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/en/mistralai/Ministral-3-14B-Reasoning-2512 \
    --vllm

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))