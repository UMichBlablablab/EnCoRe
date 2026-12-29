# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10  \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language sw > parsing-out/native-langbridge/sw/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13  \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language sw > parsing-out/native-langbridge/sw/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13.txt
