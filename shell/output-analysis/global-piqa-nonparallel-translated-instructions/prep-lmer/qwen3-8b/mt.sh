export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Qwen 3 8B
## General MT
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 53226 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/mt-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 54076 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/mt-id-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-id-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 38383 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/mt-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language hi \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 56785 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/mt-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 52017 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/mt-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 54552 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-am-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 51541 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
