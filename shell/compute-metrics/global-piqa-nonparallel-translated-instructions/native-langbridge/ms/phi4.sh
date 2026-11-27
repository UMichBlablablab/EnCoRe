python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language zsm_latn > parsing-out/native-langbridge/ms/native-bridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/native-langbridge/ms/native-bridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt
