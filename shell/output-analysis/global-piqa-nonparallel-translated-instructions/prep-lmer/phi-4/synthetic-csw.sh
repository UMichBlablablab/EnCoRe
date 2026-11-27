export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## Synthetic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/synthetic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 463 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 592 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/synthetic-csw-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 265 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 500 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/synthetic-csw-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 510 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/synthetic-csw-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 174 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/synthetic-csw-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --mt_used \
    --train_exs 406 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
