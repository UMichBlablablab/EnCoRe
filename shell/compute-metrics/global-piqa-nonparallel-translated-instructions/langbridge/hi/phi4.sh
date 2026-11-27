python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/langbridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hin_deva > parsing-out/langbridge/hi/langbridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/langbridge/hi/langbridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt
