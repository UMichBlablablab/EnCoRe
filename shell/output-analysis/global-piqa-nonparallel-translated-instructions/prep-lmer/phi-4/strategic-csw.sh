export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## Strategic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 408 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/strategic-csw-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 284 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/strategic-csw-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 477 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/strategic-csw-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 256 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 328 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/strategic-csw-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 196 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/strategic-csw-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 166 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
