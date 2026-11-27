#!/bin/bash
#SBATCH --job-name=phi-lid-ms        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/ms/phi/phi-ms.txt \
#     --output shell/output-analysis/instance-lid/ms/phi/phi-ms.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/ms/phi/phi-ms.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator microsoft/Phi-4-reasoning \
    --output_dir shell/output-analysis/instance-lid/ms/phi/ \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep base-ms-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-base-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-base-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-base-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/csw-outputs-post-base-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/csw-outputs-post-base-ms-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep langbridge-ms-Phi4-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-langbridge-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-langbridge-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-langbridge-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi4-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-ms-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep phi-4-mt-ms-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-mt-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-mt-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-mt-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/phi-4-mt-ms-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/csw-outputs-post-mt-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/phi-4-mt-ms-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/csw-outputs-post-mt-ms-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-ms-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-native-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-native-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-native-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/csw-outputs-post-native-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/csw-outputs-post-native-ms-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep phi-4-pp-ms-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-pp-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-pp-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-pp-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/phi-4-pp-ms-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/csw-outputs-post-pp-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/phi-4-pp-ms-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/csw-outputs-post-pp-ms-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-strategic-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-strategic-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-strategic-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-ms-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ms/phi/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-ms-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-synthetic-ms-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-synthetic-ms-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ms/phi/lid-outputs-post-synthetic-ms-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/synthetic-csw-ms-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-ms-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/synthetic-csw-ms-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-ms-phi-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"