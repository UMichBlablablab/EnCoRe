#!/bin/bash
#SBATCH --job-name=lid        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:4

# echo "LID on model fine-tuned on synthetic CSW data"
# python scripts/lid.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/synthetic-csw-ms-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --generator Qwen/Qwen3-8B \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/output-lids \
#     --max_tokens 4096 \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0.0 \
#     --language ms \
#     --lids ms en

# echo "Postprocessing LID results"
# python scripts/postprocess_lid.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/output-lids \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/output-lids.jsonl \
#   --language ms

# echo "Counting CSW frequency in model outputs of model fine-tuned on synthetic CSW data"
# python scripts/count_csw.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/output-lids.jsonl

# echo "LID on base model outputs"
# python scripts/lid.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --generator Qwen/Qwen3-8B \
#     --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/output-lids \
#     --max_tokens 4096 \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0.0 \
#     --language ms \
#     --lids ms en

# echo "Postprocessing base model output LID results"
# python scripts/postprocess_lid.py \
#   ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/output-lids \
#   ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/output-lids.jsonl \
#   --language ms

# echo "Counting CSW frequency in base model outputs"
# python scripts/count_csw.py \
#   ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/output-lids.jsonl

# echo "LID on native-language reasoning fine-tuned model outputs"
# python scripts/lid.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/eval/native-bridge-ms-Qwen3-8B.jsonl \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --generator Qwen/Qwen3-8B \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/output-lids \
#     --max_tokens 4096 \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0.0 \
#     --language ms \
#     --lids ms en

# echo "Postprocessing native-language-reasoning fine-tuned model output LID results"
# python scripts/postprocess_lid.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/output-lids \
#   ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/output-lids.jsonl \
#   --language ms

# echo "Counting CSW frequency in native-language reasoning fine-tuned model outputs"
# python scripts/count_csw.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/output-lids.jsonl

echo "LID on outputs from model fine-tuned to translate reasoning prompts into English"
python scripts/lid.py \
     ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-v4.jsonl \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/output-lids \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --language ms \
    --lids ms en

echo "Postprocessing lid for output of model fine-tuned to translate reasoning prompts into English"
python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/output-lids \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/output-lids.jsonl \
  --language ms

echo "Counting CSW frequency output of model fine-tuned to translate reasoning prompts into English"
python scripts/count_csw.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/output-lids.jsonl
