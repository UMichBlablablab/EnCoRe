export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Qwen 3 8B
## Base
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B.jsonl \
#     postprocessed-results/base-ms-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language ms \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/output-lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B-test.jsonl \
    postprocessed-results-test/base-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/base-sw-Qwen3-8B.jsonl \
#     postprocessed-results/base-sw-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language sw \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/base-sw-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/base-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/base-id-Qwen3-8B.jsonl \
#     postprocessed-results/base-id-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language id \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/lids/2026-02-20/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/base-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/base-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B.jsonl \
#     postprocessed-results/base-hi-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language hi \
#     --supported \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/base-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/base-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language hi \
    --supported \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/base-ig-Qwen3-8B.jsonl \
#     postprocessed-results/base-ig-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/base-ig-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/base-ig-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B.jsonl \
#     postprocessed-results/base-am-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/base-am-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/base-am-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/base-yo-Qwen3-8B.jsonl \
#     postprocessed-results/base-yo-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Base reasoning model" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/base-yo-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/base-yo-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Base reasoning model" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/Qwen/Qwen3-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/qwen/fluency-outputs-base.jsonl