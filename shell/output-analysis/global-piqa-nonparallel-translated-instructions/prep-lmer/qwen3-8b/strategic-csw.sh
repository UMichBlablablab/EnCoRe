export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Qwen 3 8B
## Strategic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/strategic-csw-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 451 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/strategic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 277 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/strategic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-id-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 414 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language hi \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 299 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/strategic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 335 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/strategic-csw-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 258 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/strategic-csw-am-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/strategic-csw-am-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 200 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
