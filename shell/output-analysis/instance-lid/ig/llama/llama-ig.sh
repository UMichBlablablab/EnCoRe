#!/bin/bash
#SBATCH --job-name=llama--ig        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/ig/llama/llama-ig.txt \
#     --output shell/output-analysis/instance-lid/ig/llama/llama-ig.jsonl

# --generator corrected 2026-09-25 from Qwen/Qwen3-8B (a copy-paste mislabel): this job
# labels DeepSeek-R1-Distill-Llama-8B generations. lid.py only uses --generator to find the
# </think> token, which all three models share, so outputs already written are unaffected.
# See README.md, "Instance-level LID provenance notes".
python scripts/lid.py \
    shell/output-analysis/instance-lid/ig/llama/llama-ig.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --output_dir shell/output-analysis/instance-lid/ig/llama \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep base-ig-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-base-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-base-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-base-ig-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ig-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-ig-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-ig-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep langbridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-langbridge-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-langbridge-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-langbridge-ig-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-ig-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-ig-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-mt-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-mt-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-mt-ig-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-ig-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-ig-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-native-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-native-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-native-ig-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep pp-ig-deepseek-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-pp-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-pp-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-pp-ig-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ig-deepseek-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-ig-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ig-deepseek-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-ig-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep strategic-csw-ig-deepseek-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-strategic-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-strategic-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ig-deepseek-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-strategic-ig-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/llama/lid-outputs-processed.jsonl | \
    grep synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-synthetic-ig-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/llama/lid-outputs-post-synthetic-ig-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-synthetic-ig-llama-test-v13-updated.jsonl


end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"