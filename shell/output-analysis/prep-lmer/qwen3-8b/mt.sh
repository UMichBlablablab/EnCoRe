## General MT
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-v5.jsonl \
#     postprocessed-results/mt-ms-Qwen3-8B-v5-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language ms \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/output-lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 53226

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/mt-ms-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/mt-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 53226 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/mt-sw-qwen3-8b.jsonl \
#     postprocessed-results/mt-sw-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language sw \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 54076

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/mt-sw-qwen3-8b-test-v13.jsonl \
    postprocessed-results-test/mt-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 54076 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-mt.jsonl
 
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/mt-id-Qwen3-8B.jsonl \
#     postprocessed-results/mt-id-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language id \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/output-lids/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 38383

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/mt-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/mt-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 38383 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/mt-hi-Qwen3-8B-v5.jsonl \
#     postprocessed-results/mt-hi-Qwen3-8B-v5-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language hi \
#     --supported \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 56785

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/mt-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/mt-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language hi \
    --supported \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 56785 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/mt-ig-Qwen3-8B.jsonl \
#     postprocessed-results/mt-ig-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 52017

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/mt-ig-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/mt-ig-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 52017 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/mt-yo-Qwen3-8B.jsonl \
#     postprocessed-results/mt-yo-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 54552

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/mt-yo-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/mt-yo-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 54552 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/qwen/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B.jsonl \
#     postprocessed-results/mt-am-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 51541

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/mt-am-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/mt-am-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform machine translation" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 51541 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/Qwen/Qwen3-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-mt.jsonl