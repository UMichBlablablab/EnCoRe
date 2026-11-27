#!/bin/bash
#SBATCH --job-name=lid        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:4

start_time=$(date +%s)

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# echo "LID on outputs from model fine-tuned for English-language reasoning"
# python scripts/lid.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --generator Qwen/Qwen3-8B \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/output-lids \
#     --max_tokens 4096 \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0.0 \
#     --language ms \
#     --lids ms en

echo "Postprocessing LID on outputs from model fine-tuned for English-language reasoning"
python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/output-lids \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/output-lids.jsonl \
  --language ms

echo "Counting CSW frequency output of model fine-tuned to translate reasoning prompts into English"
python scripts/count_csw.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/output-lids.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"