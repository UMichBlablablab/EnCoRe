#!/bin/bash
#SBATCH --job-name=phi-acc-yo        # Job name                                                                               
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
#     shell/output-analysis/csw-acc/yo/phi/phi-yo.txt \
#     --output shell/output-analysis/csw-acc/yo/phi/phi-yo.jsonl

python scripts/lid.py \
    shell/output-analysis/csw-acc/yo/phi/phi-yo.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator microsoft/Phi-4-reasoning \
    --output_dir shell/output-analysis/csw-acc/yo/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task accuracy

cat shell/output-analysis/csw-acc/yo/phi/accuracy-outputs.jsonl \
    | grep csw-outputs-post-base-yo-phi-test-v13.jsonl \
    > shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-base.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-base.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl

cat shell/output-analysis/csw-acc/yo/phi/accuracy-outputs.jsonl \
    | grep csw-outputs-post-langbridge-yo-phi-test-v13.jsonl \
    > shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-langbridge.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-langbridge.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl

cat shell/output-analysis/csw-acc/yo/phi/accuracy-outputs.jsonl \
    | grep csw-outputs-post-mt-yo-phi-test-v13.jsonl \
    > shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-mt.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-mt.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl

cat shell/output-analysis/csw-acc/yo/phi/accuracy-outputs.jsonl \
    | grep csw-outputs-post-pp-yo-phi-test-v13.jsonl \
    > shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-pp.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-pp.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl

cat shell/output-analysis/csw-acc/yo/phi/accuracy-outputs.jsonl \
    | grep csw-outputs-post-strategic-yo-phi-test-v13.jsonl \
    > shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-strategic-csw.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    shell/output-analysis/csw-acc/yo/phi/accuracy-outputs-strategic-csw.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"