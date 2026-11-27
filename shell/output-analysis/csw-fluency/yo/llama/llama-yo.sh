#!/bin/bash
#SBATCH --job-name=llama-fl-yo       # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:1

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/concat_input_jsonl.py \
#     shell/output-analysis/csw-fluency/yo/llama/llama-yo.txt \
#     --output shell/output-analysis/csw-fluency/yo/llama/llama-yo.jsonl

python scripts/lid.py \
    shell/output-analysis/csw-fluency/yo/llama/llama-yo.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --output_dir shell/output-analysis/csw-fluency/yo/llama \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task fluency

cat shell/output-analysis/csw-fluency/yo/llama/fluency-outputs.jsonl \
    | grep csw-outputs-post-base-yo-llama-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-base.jsonl

cat shell/output-analysis/csw-fluency/yo/llama/fluency-outputs.jsonl \
    | grep csw-outputs-post-langbridge-yo-llama-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-langbridge.jsonl

cat shell/output-analysis/csw-fluency/yo/llama/fluency-outputs.jsonl \
    | grep csw-outputs-post-mt-yo-llama-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-mt.jsonl
    
cat shell/output-analysis/csw-fluency/yo/llama/fluency-outputs.jsonl \
    | grep csw-outputs-post-pp-yo-llama-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-pp.jsonl

cat shell/output-analysis/csw-fluency/yo/llama/fluency-outputs.jsonl \
    | grep csw-outputs-post-strategic-yo-llama-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-strategic.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"