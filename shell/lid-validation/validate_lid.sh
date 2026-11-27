#!/bin/bash
#SBATCH --job-name=validate-lid        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=06:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:2

start_time=$(date +%s)

export VLLM_CACHE_ROOT=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

source "${CONDA_SH}"
conda activate qwen35

# python scripts/lid.py \
#     data/instance-level-lid-validation.jsonl \
#     --exclude data/reasoning-test/ms data/reasoning-eval/ms data/reasoning-test/ig data/reasoning-eval/ig data/reasoning-test/sw data/reasoning-eval/sw data/reasoning-test/id data/reasoning-eval/id data/reasoning-test/hi data/reasoning-eval/hi \
#     --max_tokens 4096 \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --output_dir data/lid-validation \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0 \
#     --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
#     --task lid

# python scripts/lid.py \
#     data/lid-validation/yo-am-lid-validation-set.jsonl \
#     --exclude data/reasoning-test/yo data/reasoning-eval/yo data/reasoning-test/am data/reasoning-eval/am \
#     --max_tokens 4096 \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --output_dir data/lid-validation/yo-am \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0 \
#     --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
#     --task lid

# cat data/lid-validation/yo-am/lid-outputs.jsonl \
#     data/lid-validation/lid-outputs.jsonl \
#     > data/lid-validation/combined-lid-outputs.jsonl

# python utils/csv2jsonl.py \
#     "data/lid-validation/CSW Reasoning Experiments - instance-level LID validation.csv" \
#     "data/lid-validation/CSW-Reasoning-Experiments-instance-level-LID-validation.jsonl"

# python scripts/validate_lid.py

python scripts/lid.py \
    data/lid-validation/CSW-Reasoning-Experiments-instance-level-LID-validation.jsonl \
    --exclude data/reasoning-test/yo data/reasoning-eval/yo data/reasoning-eval/am data/reasoning-test/am data/reasoning-test/ms data/reasoning-eval/ms data/reasoning-test/ig data/reasoning-eval/ig data/reasoning-test/sw data/reasoning-eval/sw data/reasoning-test/id data/reasoning-eval/id data/reasoning-test/hi data/reasoning-eval/hi \
    --max_tokens 4096 \
    --model Qwen/Qwen3.5-27B \
    --output_dir data/lid-validation/Qwen3.5-27B \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
    --task lid
    
python scripts/postprocess_lid.py \
  data/lid-validation/Qwen3.5-27B/lid-outputs.jsonl \
  data/lid-validation/Qwen3.5-27B/lid-outputs-post.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"