# python scripts/compute_metrics.py \
#     --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --output ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-am-DeepSeek-R1-Distill-Llama-8B.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --language am > parsing-out/baseline/am/base-am-DeepSeek-R1-Distill-Llama-8B.txt

# tail -n 10 parsing-out/baseline/am/base-am-DeepSeek-R1-Distill-Llama-8B.txt

python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language am > parsing-out/baseline/am/base-am-DeepSeek-R1-Distill-Llama-8B-test-v13.txt

tail -n 10 parsing-out/baseline/am/base-am-DeepSeek-R1-Distill-Llama-8B-test-v13.txt