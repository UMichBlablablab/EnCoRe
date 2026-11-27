#!/bin/bash
#SBATCH --job-name=ar-bn-de-es-fr-hi-lid      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=4:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:1

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/concat_input_jsonl.py \
#   shell/taxonomy-fluency/ar-bn-de-es-fr-hi.txt \
#   --output shell/taxonomy-fluency/ar-bn-de-es-fr-hi.jsonl

python scripts/lid.py \
  shell/taxonomy-fluency/ar-bn-de-es-fr-hi.jsonl \
  --max_tokens 4096 \
  --model Qwen/Qwen3.5-27B \
  --output_dir ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi \
  --temperature 0.7 \
  --top_p 0.8 \
  --top_k 20 \
  --min_p 0 \
  --presence_penalty 1.5 \
  --repetition_penalty 1.0 \
  --task lid

python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/lid-outputs.jsonl \
  ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/lid-outputs-postprocessed.jsonl

python scripts/count_csw.py \
  ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/lid-outputs-postprocessed.jsonl \
  ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/csw-ids.jsonl

python scripts/gather_csw.py \
  ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/csw-ids.jsonl \
  shell/taxonomy-fluency/ar-bn-de-es-fr-hi.jsonl \
  ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/csw-examples.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))