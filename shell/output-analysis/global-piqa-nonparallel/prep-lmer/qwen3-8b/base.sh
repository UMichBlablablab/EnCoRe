export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Qwen 3 8B
## Base
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B-test-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-ms-Qwen3-8B-test-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 66.3 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 59.13 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/base-id-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-id-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 68.88 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language hi \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 56.79 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/base-ig-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 40.56 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-am-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 38.31 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/base-yo-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/base-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 22.65 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl
