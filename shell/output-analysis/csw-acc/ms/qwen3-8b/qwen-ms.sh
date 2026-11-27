#!/bin/bash
#SBATCH --job-name=qwen-acc-ms        # Job name                                                                               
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
#     shell/output-analysis/csw-acc/ms/qwen3-8b/qwen-ms.txt \
#     --output shell/output-analysis/csw-acc/ms/qwen3-8b/qwen-ms.jsonl

python scripts/lid.py \
    shell/output-analysis/csw-acc/ms/qwen3-8b/qwen-ms.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/csw-acc/ms/qwen3-8b \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task accuracy

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-base-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-base.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-base.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-langbridge-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-langbridge.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-langbridge.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-mt-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-mt.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-mt.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-native-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-native.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-native.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-pp-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-pp.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-pp.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-strategic-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-strategic-csw.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-strategic-csw.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl

cat shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs.jsonl \
    | grep csw-outputs-post-synthetic-ms-qwen-test-v13.jsonl \
    > shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-synthetic.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/ms/qwen3-8b/accuracy-outputs-synthetic.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"