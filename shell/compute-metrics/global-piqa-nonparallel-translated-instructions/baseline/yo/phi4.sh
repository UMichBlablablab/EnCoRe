python scripts/compute_metrics.py \
    --generations ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --output ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    --model microsoft/Phi-4-reasoning \
    --language yor_latn > parsing-out/baseline/yo/base-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt

tail -n 10 parsing-out/baseline/yo/base-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.txt
