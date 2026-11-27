#!/bin/bash
#SBATCH --job-name=llama-lid-ms        # Job name                                                                               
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

# python scripts/concat_input_jsonl.py shell/output-analysis/instance-lid/ms/llama/llama-ms.txt \
#     --output shell/output-analysis/instance-lid/ms/llama/llama-ms.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/ms/llama/llama-ms.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --output_dir shell/output-analysis/instance-lid/ms/llama/ \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep base-ms-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-base-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-base-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-base-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-base-ms-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep langbridge-ms-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-langbridge-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-langbridge-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-langbridge-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ms-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ms-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-langbridge-ms-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep llama-mt-ms-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-mt-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-mt-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-mt-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-mt-ms-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-mt-ms-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-mt-ms-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-native-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-native-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-native-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-native-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-native-ms-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-pp-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-pp-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-pp-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-pp-ms-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-ms-llama-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-strategic-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-strategic-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-strategic-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-strategic-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-strategic-ms-llama-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/llama/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-synthetic-ms-llama-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-synthetic-ms-llama-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/llama/lid-outputs-post-synthetic-ms-llama-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-synthetic-ms-llama-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-post-synthetic-ms-llama-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"