#!/bin/bash
#SBATCH --job-name=phi-lid-am        # Job name                                                                               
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

# python scripts/concat_input_jsonl.py shell/output-analysis/instance-lid/am/phi/phi-all.txt \
#     --output shell/output-analysis/instance-lid/am/phi/phi-am.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/am/phi/phi-am.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/am/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs.jsonl \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl

cat shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl | grep -n "college_medicine/test/142"

head -464 shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-base-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-base-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/am/phi/lid-outputs-post-base-am-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/base-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/csw-outputs-post-base-am-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/base-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/csw-outputs-post-base-am-phi-test-v13-updated.jsonl

sed -n '465,923p' shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-langbridge-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-langbridge-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/am/phi/lid-outputs-post-langbridge-am-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/langbridge-am-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-am-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/langbridge-am-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-am-phi-test-v13-updated.jsonl

sed -n '924,1394p' shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-mt-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-mt-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/mt-am-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/csw-outputs-post-mt-am-phi-test-v13-updated.jsonl

sed -n '1395,1857p' shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-native-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-native-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/native-bridge-am-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/csw-outputs-post-native-am-phi-test-v13-updated.jsonl

sed -n '1858,2323p' shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-pp-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-pp-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/am/phi/lid-outputs-post-pp-am-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/pp-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/csw-outputs-post-pp-am-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/pp-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/csw-outputs-post-pp-am-phi-test-v13-updated.jsonl

sed -n '2324,2784p' shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-strategic-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-strategic-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/strategic-csw-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-am-phi-test-v13-updated.jsonl

sed -n '2785,3250p' shell/output-analysis/instance-lid/am/phi/lid-outputs-post.jsonl \
    > shell/output-analysis/instance-lid/am/phi/lid-outputs-post-synthetic-am-phi-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/phi/lid-outputs-post-synthetic-am-phi-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/am/phi/lid-outputs-post-synthetic-am-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/synthetic-csw-am-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-am-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/synthetic-csw-am-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-am-phi-test-v13-updated.jsonl

python scripts/concat_input_jsonl.py \
    shell/output-analysis/csw-acc/am/phi/phi-am.txt \
    --output shell/output-analysis/csw-acc/am/phi/phi-am.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"