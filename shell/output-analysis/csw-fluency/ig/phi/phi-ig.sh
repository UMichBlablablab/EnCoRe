#!/bin/bash
#SBATCH --job-name=phi-fl-ig       # Job name                                                                               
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
#     shell/output-analysis/csw-fluency/ig/phi/phi-ig.txt \
#     --output shell/output-analysis/csw-fluency/ig/phi/phi-ig.jsonl

python scripts/lid.py \
    shell/output-analysis/csw-fluency/ig/phi/phi-ig.jsonl \
    --model Qwen/Qwen3.5-27B \
    --generator microsoft/Phi-4-reasoning \
    --output_dir shell/output-analysis/csw-fluency/ig/phi \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task fluency

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-base-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-base.jsonl

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-langbridge-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-langbridge.jsonl

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-mt-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-mt.jsonl

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-native-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-native.jsonl

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-pp-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-pp.jsonl

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-strategic-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-strategic-csw.jsonl

cat shell/output-analysis/csw-fluency/ig/phi/fluency-outputs.jsonl \
    | grep csw-outputs-post-synthetic-ig-phi-test-v13-updated.jsonl \
    > shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-synthetic.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"