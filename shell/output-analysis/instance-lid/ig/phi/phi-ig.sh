#!/bin/bash
#SBATCH --job-name=phi-lid-ig        # Job name                                                                               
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
#     shell/output-analysis/instance-lid/ig/phi/phi-ig.txt \
#     --output shell/output-analysis/instance-lid/ig/phi/phi-ig.jsonl

python scripts/lid.py \
    shell/output-analysis/instance-lid/ig/phi/phi-ig.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator Qwen/Qwen3-8B \
    --output_dir shell/output-analysis/instance-lid/ig/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task lid

python scripts/postprocess_lid.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs.jsonl \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep base-ig-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-base-ig-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-base-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-base-ig-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/csw-outputs-post-base-ig-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/csw-outputs-post-base-ig-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep langbridge-ig-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-langbridge-ig-phi-test-v13.jsonl
    
python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-langbridge-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-langbridge-ig-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-ig-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/csw-outputs-post-langbridge-ig-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep mt-ig-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-mt-ig-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-mt-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-mt-ig-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/mt-ig-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/csw-outputs-post-mt-ig-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/mt-ig-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/csw-outputs-post-mt-ig-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep native-bridge-ig-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-native-ig-phi-test-v13.jsonl
    
python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-native-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-native-ig-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/native-bridge-ig-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/csw-outputs-post-native-ig-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/native-bridge-ig-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/csw-outputs-post-native-ig-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep pp-ig-phi4-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-pp-ig-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-pp-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/pp-ig-phi4-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/csw-outputs-post-pp-ig-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-strategic-ig-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-strategic-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

# python scripts/gather_csw.py \
#     shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-strategic-ig-phi-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-ig-phi-test-v13.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/csw-outputs-post-strategic-ig-phi-test-v13-updated.jsonl

cat shell/output-analysis/instance-lid/ig/phi/lid-outputs-processed.jsonl | \
    grep synthetic-csw-ig-Phi-4-reasoning-test-v13.jsonl > \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-synthetic-ig-phi-test-v13.jsonl

python scripts/count_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-synthetic-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/csw-ids.jsonl

python scripts/gather_csw.py \
    shell/output-analysis/instance-lid/ig/phi/lid-outputs-post-synthetic-ig-phi-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-test-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/csw-outputs-post-synthetic-ig-phi-test-v13-updated.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"