python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/pp-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language hin_deva > parsing-out/parallel-prompts/hi/pp-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/parallel-prompts/hi/pp-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt
