#!/bin/bash
#SBATCH --job-name=qwen-lid-id        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:2

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# Baseline
python scripts/lid.py \
    postprocessed-results-test/base-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/lids/2026-03-24 \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

# English-language reasoning
python scripts/lid.py \
    postprocessed-results-test/langbridge-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/lids \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

# Machine translation
python scripts/lid.py \
    postprocessed-results-test/mt-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/lids \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

# Native-language reasoning
python scripts/lid.py \
    postprocessed-results-test/native-bridge-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/lids \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

# Prompt translation
python scripts/lid.py \
    postprocessed-results-test/pp-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/lids/2026-03-24 \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

# Strategically code-switched reasoning
python scripts/lid.py \
    postprocessed-results-test/strategic-csw-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/lids \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

# Synthetically code-switched reasoning
python scripts/lid.py \
    postprocessed-results-test/synthetic-csw-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/lids \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"