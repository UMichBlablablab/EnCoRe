# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/reasoning-eval/v10 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/native-bridge-am-Phi-4-reasoning-v10.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --language am > parsing-out/native-langbridge/am/native-bridge-am-Phi-4-reasoning.txt

# tail -n 10 parsing-out/native-langbridge/am/native-bridge-am-Phi-4-reasoning.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/native-bridge-am-Phi-4-reasoning-test-v13.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language am > parsing-out/native-langbridge/am/native-bridge-am-Phi-4-reasoning-test-v13.txt

tail -n 10 parsing-out/native-langbridge/am/native-bridge-am-Phi-4-reasoning-test-v13.txt