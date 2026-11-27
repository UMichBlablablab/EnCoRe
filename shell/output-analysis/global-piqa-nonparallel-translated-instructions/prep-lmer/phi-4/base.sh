export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## Base
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning-test-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-ms-Phi-4-reasoning-test-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/base-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/base-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/base-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
