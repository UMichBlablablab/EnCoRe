#!/bin/bash
#SBATCH --job-name=phi4-lid        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:4

start_time=$(date +%s)

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/lid.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/phi-4-pp-ms-reasoning-eval.jsonl \
#   --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#   --generator microsoft/Phi-4-reasoning \
#   --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20 \
#   --max_tokens 4096 \
#   --temperature 0.7 \
#   --top_p 0.8 \
#   --top_k 20 \
#   --min_p 0.0 \
#   --language ms \
#   --lids ms en \
#   --task lid

# python scripts/postprocess_lid.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/lid-outputs.jsonl \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/lid-outputs-post.jsonl 

# python scripts/count_csw.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/lid-outputs-post.jsonl \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/csw-samples.jsonl
  
python scripts/gather_csw.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/csw-samples.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/phi-4-pp-ms-reasoning-eval.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/csw-outputs.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"