#!/bin/bash
#SBATCH --job-name=phi-acc-sw        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/sw/phi/phi-sw.txt \
#     --output shell/output-analysis/instance-lid/sw/phi/phi-sw.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/sw/phi/phi-sw.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/sw/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep base-sw-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-base-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-base-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-base-sw-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/csw-outputs-post-base-sw-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/csw-outputs-post-base-sw-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep langbridge-sw-Phi4-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-langbridge-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-langbridge-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-langbridge-sw-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/langbridge-sw-Phi4-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-sw-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/langbridge-sw-Phi4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-sw-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep mt-sw-microsoft-phi4-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-mt-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-mt-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/mt-sw-microsoft-phi4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/csw-outputs-post-mt-sw-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep native-bridge-sw-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-native-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-native-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-native-sw-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/native-bridge-sw-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/csw-outputs-post-native-sw-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/native-bridge-sw-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/csw-outputs-post-native-sw-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep pp-sw-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-pp-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-pp-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-pp-sw-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/csw-outputs-post-pp-sw-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/csw-outputs-post-pp-sw-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep strategic-csw-sw-microsoft-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-strategic-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-strategic-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-strategic-sw-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/strategic-csw-sw-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-sw-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/strategic-csw-sw-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-sw-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/sw/phi/lid-outputs-postprocessed.jsonl | \
    grep synthetic-csw-sw-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-synthetic-sw-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-synthetic-sw-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/sw/phi/lid-outputs-post-synthetic-sw-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-sw-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-sw-phi-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"