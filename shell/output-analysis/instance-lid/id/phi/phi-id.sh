#!/bin/bash
#SBATCH --job-name=phi-lid-id        # Job name                                                                               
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

python scripts/concat_input_jsonl.py \
    shell/output-analysis/instance-lid/id/phi/phi-id.txt \
    --output shell/output-analysis/instance-lid/id/phi/phi-id.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/id/phi/phi-id.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator microsoft/Phi-4-reasoning \
    --output_dir shell/output-analysis/instance-lid/id/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
  shell/output-analysis/instance-lid/id/phi/lid-outputs.jsonl \
  shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "synthetic-csw-id-Phi-4-reasoning-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-synthetic-id-phi-test-v13.jsonl


python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-synthetic-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-synthetic-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/synthetic-csw-id-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/synthetic-csw-id-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-id-phi-test-v13-updated.jsonl

python utils/match_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/synthetic-csw-id-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-id-phi-test-v13.jsonl \
    --f1 id \
    --f2 id \
    --missing ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/non-csw-outputs-post-synthetic-id-phi-test-v13.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "base-id-phi4-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-base-id-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-base-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-base-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-phi4-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/csw-outputs-post-base-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-phi4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/csw-outputs-post-base-id-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "langbridge-id-Phi-4-reasoning-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-langbridge-id-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-langbridge-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-langbridge-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-id-phi-test-v13-updated.jsonl

python utils/match_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-id-phi-test-v13.jsonl \
    --f1 id \
    --f2 id \
    --missing ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/non-csw-outputs-post-langbridge-id-phi-test-v13.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "phi-4-mt-id-reasoning-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-mt-id-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-mt-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-mt-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/phi-4-mt-id-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/csw-outputs-post-mt-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/phi-4-mt-id-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/csw-outputs-post-mt-id-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "native-bridge-id-Phi-4-reasoning-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-native-id-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-native-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-native-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/native-bridge-id-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/csw-outputs-post-native-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/native-bridge-id-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/csw-outputs-post-native-id-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "phi-4-pp-id-reasoning-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-pp-id-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-pp-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-pp-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/phi-4-pp-id-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/csw-outputs-post-pp-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/phi-4-pp-id-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/csw-outputs-post-pp-id-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/phi/lid-outputs-post.jsonl | \
    grep "strategic-csw-id-microsoft-Phi-4-reasoning-test-v13.jsonl" \
    > shell/output-analysis/instance-lid/id/phi/lid-outputs-post-strategic-id-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/phi/lid-outputs-post-strategic-id-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/phi/lid-outputs-post-strategic-id-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/strategic-csw-id-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-id-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/strategic-csw-id-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-id-phi-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"