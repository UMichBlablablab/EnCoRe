#!/bin/bash
#SBATCH --job-name=qwen-lid-id        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/id/qwen/qwen-id.txt \
#     --output shell/output-analysis/instance-lid/id/qwen/qwen-id.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/id/qwen/qwen-id.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/id/qwen \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep base-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-base-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-base-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-base-id-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/base-id-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/csw-outputs-post-base-id-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/base-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/csw-outputs-post-base-id-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep langbridge-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-langbridge-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-langbridge-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/langbridge-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/csw-outputs-post-langbridge-id-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep mt-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-mt-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-mt-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/mt-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/csw-outputs-post-mt-id-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-native-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-native-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-native-id-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/native-bridge-id-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/csw-outputs-post-native-id-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/native-bridge-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/csw-outputs-post-native-id-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep pp-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-pp-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-pp-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-pp-id-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/pp-id-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/csw-outputs-post-pp-id-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/pp-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/csw-outputs-post-pp-id-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-strategic-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-strategic-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-strategic-id-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/strategic-csw-id-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/csw-outputs-post-strategic-id-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/strategic-csw-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/csw-outputs-post-strategic-id-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/id/qwen/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-id-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-synthetic-id-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-synthetic-id-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/id/qwen/lid-outputs-post-synthetic-id-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/synthetic-csw-id-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/csw-outputs-post-synthetic-id-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/synthetic-csw-id-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/csw-outputs-post-synthetic-id-qwen-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"