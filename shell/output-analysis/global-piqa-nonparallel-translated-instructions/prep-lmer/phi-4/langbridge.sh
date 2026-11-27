export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## English-language reasoning
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 461 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/langbridge-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 567 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/langbridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 303 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 525 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 488 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/langbridge-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --mt_used \
    --train_exs 490 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/langbridge-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/langbridge-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 253 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
