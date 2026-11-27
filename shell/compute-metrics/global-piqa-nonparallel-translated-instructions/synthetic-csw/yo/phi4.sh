python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/reasoning-eval/v10/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/synthetic-csw-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yor_latn > parsing-out/synthetic-csw/yo/synthetic-csw-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/synthetic-csw/yo/synthetic-csw-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-translated-instructions.txt
