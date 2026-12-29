python scripts/ingest_data.py \
  --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en.parquet \
    --dataset global_mmlu \
      --stratum_size 14000 \
        --gmmlu_path ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/GlobalMMLU/en \
          --language en

python scripts/prep_classification_data.py \
  --input_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en.parquet \
    --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en.jsonl \
      --exclude data/reasoning-eval/en data/reasoning-test/en \
        --language en \
          --datasets "Global MMLU" \
          --stratum_size -1

python scripts/annotate_accuracy.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified.jsonl \
  --language en

python scripts/prep4translation.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split.jsonl \
    --target answer

python utils/chunk_jsonl.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split.jsonl \
    --output_prefix ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial \
    --chunk_size 1000
