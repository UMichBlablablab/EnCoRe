python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ibo_latn > parsing-out/synthetic-csw/ig/synthetic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/synthetic-csw/ig/synthetic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt
