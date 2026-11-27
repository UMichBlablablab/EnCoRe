#!/bin/bash
#SBATCH --job-name=llama-lid-hi        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/hi/llama/llama-hi.txt \
#     --output shell/output-analysis/instance-lid/hi/llama/llama-hi.jsonl

# accidentally included ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B-test-v13.jsonl
# need to patch in llama-hi-strategic.sh
# --generator corrected 2026-09-25 from Qwen/Qwen3-8B (a copy-paste mislabel): this job
# labels DeepSeek-R1-Distill-Llama-8B generations. lid.py only uses --generator to find the
# </think> token, which all three models share, so outputs already written are unaffected.
# See README.md, "Instance-level LID provenance notes".
python scripts/lid.py \
    shell/output-analysis/instance-lid/hi/llama/llama-hi.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --output_dir shell/output-analysis/instance-lid/hi/llama \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl | \
    grep base-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-base-hi-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-base-hi-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-base-hi-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-hi-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-hi-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl | \
    grep langbridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-langbridge-hi-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-langbridge-hi-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-hi-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl | \
    grep mt-hi-deepseek-llama8b-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-mt-hi-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-mt-hi-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-mt-hi-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-deepseek-llama8b-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-hi-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-deepseek-llama8b-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-hi-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-native-hi-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-native-hi-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-native-hi-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-native-hi-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-native-hi-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl | \
    grep pp-hi-deepseek-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-pp-hi-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-pp-hi-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-pp-hi-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-deepseek-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-hi-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-deepseek-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-hi-llama-test-v13-updated.jsonl

# todo: strategic llama hi csw lid

cat shell/output-analysis/instance-lid/hi/llama/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-synthetic-hi-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-synthetic-hi-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/hi/llama/lid-outputs-post-synthetic-hi-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-synthetic-hi-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-synthetic-hi-llama-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"