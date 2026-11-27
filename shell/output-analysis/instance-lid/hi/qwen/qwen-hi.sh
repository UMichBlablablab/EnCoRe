#!/bin/bash
#SBATCH --job-name=qwen-lid-hi        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/hi/qwen/qwen-hi.txt \
#     --output shell/output-analysis/instance-lid/hi/qwen/qwen-hi.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/hi/qwen/qwen-hi.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/hi/qwen \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep base-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-base-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-base-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-base-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/csw-outputs-post-base-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/csw-outputs-post-base-hi-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep langbridge-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-langbridge-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-langbridge-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-langbridge-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/langbridge-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/csw-outputs-post-langbridge-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/langbridge-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/csw-outputs-post-langbridge-hi-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep mt-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-mt-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-mt-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-mt-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/mt-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/csw-outputs-post-mt-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/mt-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/csw-outputs-post-mt-hi-qwen-test-v13-updated.jsonl

python utils/match_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/mt-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/csw-outputs-post-mt-hi-qwen-test-v13-updated.jsonl \
    --f1 id \
    --f2 id \
    --missing ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/non-csw-outputs-post-mt-hi-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-native-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-native-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-native-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-test/native-bridge-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/csw-outputs-post-native-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-test/native-bridge-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/csw-outputs-post-native-hi-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep pp-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-pp-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-pp-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-pp-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/csw-outputs-post-pp-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/csw-outputs-post-pp-hi-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-strategic-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-strategic-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-strategic-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/csw-outputs-post-strategic-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/csw-outputs-post-strategic-hi-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/qwen/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-hi-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-synthetic-hi-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-synthetic-hi-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/qwen/lid-outputs-post-synthetic-hi-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/csw-outputs-post-synthetic-hi-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/csw-outputs-post-synthetic-hi-qwen-test-v13-updated.jsonl


end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"