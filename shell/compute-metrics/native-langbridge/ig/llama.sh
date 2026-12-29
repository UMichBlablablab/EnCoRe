# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v13 \
#     --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-v13.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language ig > parsing-out/native-langbridge/ig/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-v13.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ig > parsing-out/native-langbridge/ig/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.txt
