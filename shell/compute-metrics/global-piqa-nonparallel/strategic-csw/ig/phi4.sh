python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ibo_latn > parsing-out/strategic-csw/ig/strategic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/strategic-csw/ig/strategic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt
