
echo "Converting Global MMLU outputs to parquet format"

python scripts/ingest_data.py \
  --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am.parquet \
    --dataset global_mmlu \
      --stratum_size 14000 \
        --gmmlu_path ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/GlobalMMLU/am \
          --language am

python scripts/prep_classification_data.py \
  --input_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am.parquet \
    --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am.jsonl \
      --exclude data/reasoning-eval/am data/reasoning-test/am \
        --language am \
          --datasets "Global MMLU" \
          --stratum_size -1

echo "Annotating examples for correctness"

python scripts/annotate_accuracy.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am-verified.jsonl \
  --language am