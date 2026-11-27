#!/bin/bash
#SBATCH --job-name=qwen-lid-ms        # Job name                                                                               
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

# python scripts/concat_input_jsonl.py shell/output-analysis/instance-lid/ms/qwen/qwen-ms.txt \
#     --output shell/output-analysis/instance-lid/ms/qwen/qwen-ms.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/ms/qwen/qwen-ms.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/ms/qwen/ \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep base-ms-Qwen3-8B-test.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-base-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-base-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-base-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B-test.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-outputs-post-base-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B-test.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-outputs-post-base-ms-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep langbridge-ms-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-langbridge-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-langbridge-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-langbridge-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/csw-outputs-post-langbridge-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/csw-outputs-post-langbridge-ms-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep mt-ms-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-mt-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-mt-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-mt-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/csw-outputs-post-mt-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/csw-outputs-post-mt-ms-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-ms-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-native-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-native-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-native-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-test/native-bridge-ms-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/csw-outputs-post-native-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-test/native-bridge-ms-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/csw-outputs-post-native-ms-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep pp-ms-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-pp-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-pp-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-pp-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/csw-outputs-post-pp-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/csw-outputs-post-pp-ms-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-ms-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-strategic-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-strategic-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-strategic-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/strategic-csw-ms-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/csw-outputs-post-strategic-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/strategic-csw-ms-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/csw-outputs-post-strategic-ms-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/qwen/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-ms-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-synthetic-ms-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-synthetic-ms-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/qwen/lid-outputs-post-synthetic-ms-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/synthetic-csw-ms-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/csw-outputs-post-synthetic-ms-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/synthetic-csw-ms-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/csw-outputs-post-synthetic-ms-qwen-test-v13-updated.jsonl


end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"