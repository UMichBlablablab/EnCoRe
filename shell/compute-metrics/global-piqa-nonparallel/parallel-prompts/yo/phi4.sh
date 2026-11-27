python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/reasoning-test/v13/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yor_latn > parsing-out/parallel-prompts/yo/pp-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt

tail -n 10 parsing-out/parallel-prompts/yo/pp-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel.txt
