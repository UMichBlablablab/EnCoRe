#!/bin/bash
#SBATCH --job-name=phi-lid-yo        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/yo/phi/phi-yo.txt \
#     --output shell/output-analysis/instance-lid/yo/phi/phi-yo.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/yo/phi/phi-yo.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/yo/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-processed.jsonl

cat shell/output-analysis/instance-lid/yo/phi/lid-outputs-processed.jsonl | \
    grep base-yo-microsoft-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-base-yo-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-base-yo-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-base-yo-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/csw-outputs-post-base-yo-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/csw-outputs-post-base-yo-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/phi/lid-outputs-processed.jsonl | \
    grep langbridge-yo-Phi4-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-langbridge-yo-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-langbridge-yo-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-langbridge-yo-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/langbridge-yo-Phi4-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-yo-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/langbridge-yo-Phi4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-yo-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/phi/lid-outputs-processed.jsonl | \
    grep mt-yo-Phi-4-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-mt-yo-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-mt-yo-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-mt-yo-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/csw-outputs-post-mt-yo-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/csw-outputs-post-mt-yo-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/phi/lid-outputs-processed.jsonl | \
    grep pp-yo-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-pp-yo-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-pp-yo-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-pp-yo-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/csw-outputs-post-pp-yo-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/csw-outputs-post-pp-yo-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/phi/lid-outputs-processed.jsonl | \
    grep strategic-csw-yo-microsoft-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-strategic-yo-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-strategic-yo-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/phi/lid-outputs-post-strategic-yo-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/strategic-csw-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-yo-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/strategic-csw-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-yo-phi-test-v13-updated.jsonl


end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"