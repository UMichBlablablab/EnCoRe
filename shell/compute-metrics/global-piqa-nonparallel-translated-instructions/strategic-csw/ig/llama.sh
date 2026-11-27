python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --language ibo_latn > parsing-out/strategic-csw/ig/strategic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/strategic-csw/ig/strategic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.txt
