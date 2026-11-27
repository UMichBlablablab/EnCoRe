export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}


## English-language reasoning
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-ms-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language ms \
#     --supported \
#     --mt 66.3 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 518

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/langbridge-ms-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language ms \
    --supported \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 447 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-langbridge.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/langbridge-sw-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-sw-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language sw \
#     --supported \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 464

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/langbridge-sw-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language sw \
    --supported \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 511 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/langbridge-id-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-id-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language id \
#     --supported \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 527

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/langbridge-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language id \
    --supported \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 468 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/langbridge-hi-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-hi-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language hi \
#     --supported \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 388

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/langbridge-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language hi \
    --supported \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 342 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/langbridge-ig-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-ig-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 427

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/langbridge-ig-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-ig-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 486 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-langbridge.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/langbridge-am-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-am-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 527

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/langbridge-am-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-am-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/word-lid-v13.jsonl \
    --mt_used \
    --train_exs 367 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/langbridge-yo-Qwen3-8B-v10.jsonl \
#     postprocessed-results/langbridge-yo-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 425

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/langbridge-yo-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-yo-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune for reasoning in English" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 512 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/qwen/fluency-outputs-langbridge.jsonl