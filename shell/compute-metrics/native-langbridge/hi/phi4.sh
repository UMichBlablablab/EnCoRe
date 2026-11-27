# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/native-bridge-hi-Phi-4-reasoning-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language hi > parsing-out/native-langbridge/hi/native-bridge-hi-Phi-4-reasoning-v10.txt

# tail -10 parsing-out/native-langbridge/hi/native-bridge-hi-Phi-4-reasoning-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/native-bridge-hi-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hi > parsing-out/native-langbridge/hi/native-bridge-hi-Phi-4-reasoning-test-v13.txt

tail -10 parsing-out/native-langbridge/hi/native-bridge-hi-Phi-4-reasoning-test-v13.txt