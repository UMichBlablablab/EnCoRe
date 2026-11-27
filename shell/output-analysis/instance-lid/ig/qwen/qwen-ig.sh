#!/bin/bash
#SBATCH --job-name=qwen-lid-ig        # Job name                                                                               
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

# python scripts/concat_input_jsonl.py shell/output-analysis/instance-lid/ig/qwen/qwen-ig.txt \
#     --output shell/output-analysis/instance-lid/ig/qwen/qwen-ig.jsonl

# misnnamed file, should be qwen-ig.jsonl instead of qwen-am.jsonl > retroactively corrected
python scripts/lid.py \
    shell/output-analysis/instance-lid/ig/qwen/qwen-ig.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/ig/qwen/ \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep base-ig-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-base-ig-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-base-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-base-ig-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/base-ig-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/csw-outputs-post-base-ig-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/base-ig-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/csw-outputs-post-base-ig-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep langbridge-ig-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-langbridge-ig-qwen-test-v13.jsonl
    
python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-langbridge-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/langbridge-ig-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/csw-outputs-post-langbridge-ig-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep mt-ig-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-mt-ig-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-mt-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/mt-ig-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/csw-outputs-post-mt-ig-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep native-bridge-ig-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-native-ig-qwen-test-v13.jsonl
    
python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-native-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-native-ig-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/reasoning-eval/native-bridge-ig-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/csw-outputs-post-native-ig-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/reasoning-eval/native-bridge-ig-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/csw-outputs-post-native-ig-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep pp-ig-Qwen3-8B-results-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-pp-ig-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-pp-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-pp-ig-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-results-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/csw-outputs-post-pp-ig-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-results-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/csw-outputs-post-pp-ig-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep strategic-csw-ig-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-strategic-ig-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-strategic-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-strategic-ig-qwen-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/strategic-csw-ig-Qwen3-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/csw-outputs-post-strategic-ig-qwen-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/strategic-csw-ig-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/csw-outputs-post-strategic-ig-qwen-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/qwen/lid-outputs-processed.jsonl | \
    grep synthetic-csw-ig-Qwen3-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-synthetic-ig-qwen-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/qwen/lid-outputs-post-synthetic-ig-qwen-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/csw-outputs-post-synthetic-ig-qwen-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"