python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language yor_latn > parsing-out/synthetic-csw/yo/synthetic-csw-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/synthetic-csw/yo/synthetic-csw-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.txt
