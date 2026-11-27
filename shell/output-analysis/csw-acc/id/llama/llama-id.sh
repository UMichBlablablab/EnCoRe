#!/bin/bash
#SBATCH --job-name=llama-acc-id        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/concat_input_jsonl.py \
#     shell/output-analysis/csw-acc/id/llama/llama-id.txt \
#     --output shell/output-analysis/csw-acc/id/llama/llama-id.jsonl

python scripts/lid.py \
    shell/output-analysis/csw-acc/id/llama/llama-id.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --output_dir shell/output-analysis/csw-acc/id/llama \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task accuracy

cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-base-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-base.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-base.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl

cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-langbridge-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-langbridge.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-langbridge.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl

cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-mt-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-mt.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-mt.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl

cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-native-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-native-bridge.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-native-bridge.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-bridge-csw-ids.jsonl

cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-pp-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-pp.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-pp.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl

cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-strategic-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-strategic.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-strategic.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl


cat shell/output-analysis/csw-acc/id/llama/accuracy-outputs.jsonl \
    | grep csw-outputs-post-synthetic-id-llama-test-v13.jsonl \
    > shell/output-analysis/csw-acc/id/llama/accuracy-outputs-synthetic.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids.jsonl \
    shell/output-analysis/csw-acc/id/llama/accuracy-outputs-synthetic.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl


end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"