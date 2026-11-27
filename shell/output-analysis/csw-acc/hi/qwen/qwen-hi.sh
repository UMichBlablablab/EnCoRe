#!/bin/bash
#SBATCH --job-name=qwen-acc-hi        # Job name                                                                               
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
#     shell/output-analysis/csw-acc/hi/qwen/qwen-hi.txt \
#     --output shell/output-analysis/csw-acc/hi/qwen/qwen-hi.jsonl

python scripts/lid.py \
    shell/output-analysis/csw-acc/hi/qwen/qwen-hi.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/csw-acc/hi/qwen \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task accuracy

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-base-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-base.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-base.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-langbridge-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-langbridge.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-langbridge.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-mt-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-mt.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-mt.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-native-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-native.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-native.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-pp-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-pp.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-pp.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-strategic-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-strategic-csw.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-strategic-csw.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl

cat shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs.jsonl \
    | grep csw-outputs-post-synthetic-hi-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-synthetic-csw.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/hi/qwen/accuracy-outputs-synthetic-csw.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"