# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v10  \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language hi > parsing-out/native-langbridge/hi/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-v10.txt

# tail -10 parsing-out/native-langbridge/hi/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-v10.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13  \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language hi > parsing-out/native-langbridge/hi/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.txt

tail -10 parsing-out/native-langbridge/hi/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.txt