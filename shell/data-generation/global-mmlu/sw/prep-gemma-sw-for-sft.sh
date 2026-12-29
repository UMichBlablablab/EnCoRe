python scripts/ingest_data.py \
  --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw.parquet \
    --dataset global_mmlu \
      --stratum_size 14000 \
        --gmmlu_path ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/GlobalMMLU/sw \
          --language sw

python scripts/prep_classification_data.py \
  --input_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw.parquet \
    --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw.jsonl \
      --exclude data/reasoning-eval/sw data/reasoning-test/sw \
        --language sw \
          --datasets "Global MMLU" \
          --stratum_size -1

python scripts/annotate_accuracy.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw-verified.jsonl \
  --language sw
