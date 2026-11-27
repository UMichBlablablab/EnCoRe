export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Qwen 3 8B
## Synthetic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/synthetic-csw-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 451 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 565 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language hi \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 310 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 505 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/synthetic-csw-am-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-am-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 296 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/synthetic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 460 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/Qwen/Qwen3-8B/synthetic-csw-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-yo-Qwen3-8B-eval-v10-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --mt_used \
    --train_exs 420 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
