#!/bin/bash
#SBATCH --job-name=qwen-lid-sw        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/sw/qwen/qwen-sw.txt \
#     --output shell/output-analysis/instance-lid/sw/qwen/qwen-sw.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/sw/qwen/qwen-sw.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/sw/qwen \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep base-sw-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-base-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-base-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-base-sw-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/base-sw-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/csw-outputs-post-base-sw-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/base-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/csw-outputs-post-base-sw-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep langbridge-sw-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-langbridge-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-langbridge-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-langbridge-sw-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/langbridge-sw-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/csw-outputs-post-langbridge-sw-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/langbridge-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/csw-outputs-post-langbridge-sw-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep mt-sw-qwen3-8b-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-mt-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-mt-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/mt-sw-qwen3-8b-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/csw-outputs-post-mt-sw-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-sw-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-native-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-native-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-native-sw-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/reasoning-eval/native-bridge-sw-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/csw-outputs-post-native-sw-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/reasoning-eval/native-bridge-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/csw-outputs-post-native-sw-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep pp-sw-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-pp-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-pp-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/pp-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/csw-outputs-post-pp-sw-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-sw-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-strategic-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-strategic-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-strategic-sw-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/strategic-csw-sw-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/csw-outputs-post-strategic-sw-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/strategic-csw-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/csw-outputs-post-strategic-sw-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/qwen/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-sw-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-synthetic-sw-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-synthetic-sw-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/qwen/lid-outputs-post-synthetic-sw-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/csw-outputs-post-synthetic-sw-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/csw-outputs-post-synthetic-sw-qwen-test-v13-updated.jsonl

python utils/match_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/csw-outputs-post-synthetic-sw-qwen-test-v13-updated.jsonl \
    --f1 id \
    --f2 id \
    --missing ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/non-csw-outputs-post-synthetic-sw-qwen-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"