python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/reasoning-eval/v10  \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/native-bridge-yo-Phi-4-reasoning-v10.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yo > parsing-out/native-langbridge/yo/native-bridge-yo-Phi-4-reasoning-v10.txt