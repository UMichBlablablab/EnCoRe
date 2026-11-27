export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## General MT
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/mt-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 66.3 \
    --train_exs 4187 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/mt-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 59.13 \
    --train_exs 4197 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/mt-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 68.88 \
    --train_exs 4069 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/mt-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 56.79 \
    --train_exs 4211 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/mt-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 40.56 \
    --train_exs 4186 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 22.65 \
    --train_exs 4199 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/mt-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/mt-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel.jsonl \
    --mt 38.31 \
    --train_exs 4180 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel.jsonl
