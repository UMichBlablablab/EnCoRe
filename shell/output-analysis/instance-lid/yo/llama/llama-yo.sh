#!/bin/bash
#SBATCH --job-name=llama-lid-yo        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/yo/llama/llama-yo.txt \
#     --output shell/output-analysis/instance-lid/yo/llama/llama-yo.jsonl

# --generator corrected 2026-09-25 from Qwen/Qwen3-8B (a copy-paste mislabel): this job
# labels DeepSeek-R1-Distill-Llama-8B generations. lid.py only uses --generator to find the
# </think> token, which all three models share, so outputs already written are unaffected.
# See README.md, "Instance-level LID provenance notes".
python scripts/lid.py \
    shell/output-analysis/instance-lid/yo/llama/llama-yo.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --output_dir shell/output-analysis/instance-lid/yo/llama \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/yo/llama/lid-outputs-postprocessed.jsonl | \
    grep base-yo-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-base-yo-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-base-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-base-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-yo-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-yo-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/llama/lid-outputs-postprocessed.jsonl | \
    grep langbridge-yo-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-langbridge-yo-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-langbridge-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-langbridge-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-yo-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-yo-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-yo-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-yo-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/llama/lid-outputs-postprocessed.jsonl | \
    grep mt-yo-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-mt-yo-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-mt-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-mt-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-yo-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-yo-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/llama/lid-outputs-postprocessed.jsonl | \
    grep parallel-prompts-yo-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-pp-yo-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-pp-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-pp-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/parallel-prompts-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-yo-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/parallel-prompts-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-yo-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/yo/llama/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-yo-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-strategic-yo-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-strategic-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/yo/llama/lid-outputs-post-strategic-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-yo-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-strategic-yo-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-yo-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-strategic-yo-llama-test-v13-updated.jsonl


end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"