# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language ms > parsing-out/native-langbridge/ms/native-bridge-ms-Phi-4-reasoning-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language ms > parsing-out/native-langbridge/ms/native-bridge-ms-Phi-4-reasoning-test-v13.txt
