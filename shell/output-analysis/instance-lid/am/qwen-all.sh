#!/bin/bash
#SBATCH --job-name=qwen-lid-am        # Job name                                                                               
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

python scripts/lid.py \
    shell/output-analysis/instance-lid/am/qwen-am.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/am/ \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/am/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl

cat shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl | \
    grep -n  "college_medicine/test/142"

sed -n '1,495p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-base-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-base-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-base-am-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/csw-outputs-post-base-am-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/csw-outputs-post-base-am-qwen-test-v13-updated.jsonl

python utils/match_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/csw-outputs-post-base-am-qwen-test-v13-updated.jsonl \
    --f1 id \
    --f2 id \
    --missing ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/non-csw-outputs-post-base-am-qwen-test-v13-updated.jsonl

sed -n '496,989p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-langbridge-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-langbridge-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-langbridge-am-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/langbridge-am-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/csw-outputs-post-langbridge-am-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/langbridge-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/csw-outputs-post-langbridge-am-qwen-test-v13-updated.jsonl

sed -n '990,1482p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-mt-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-mt-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/csw-outputs-post-mt-am-qwen-test-v13-updated.jsonl

sed -n '1483,1975p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-native-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-native-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/native-langbridge-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/csw-outputs-post-native-am-qwen-test-v13-updated.jsonl

sed -n '1976,2470p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-pp-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-pp-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/pp-am-Qwen3-8B-results-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/csw-outputs-post-pp-am-qwen-test-v13-updated.jsonl

sed -n '2471,2967p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-strategic-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-strategic-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/strategic-csw-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/csw-outputs-post-strategic-am-qwen-test-v13-updated.jsonl

sed -n '2968,3460p' shell/output-analysis/instance-lid/am/lid-outputs-gathered.jsonl \
    > shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-synthetic-am-qwen-test-v13.jsonl

python scripts/count_csw.py \
  shell/output-analysis/instance-lid/am/qwen/lid-outputs-post-synthetic-am-qwen-test-v13.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/synthetic-csw-am-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/csw-outputs-post-synthetic-am-qwen-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"