export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Translate reasoning prompts
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-v4.jsonl \
#     postprocessed-results/pp-ms-Qwen3-8B-v4-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language ms \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/output-lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 5773

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/pp-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 5773 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/pp-sw-Qwen3-8B.jsonl \
#     postprocessed-results/pp-sw-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language sw \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 5744

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/pp-sw-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/pp-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 5744 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/pp-id-Qwen3-8B.jsonl \
#     postprocessed-results/pp-id-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language id \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/lids/2026-02-20/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 5746

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/pp-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/pp-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 5746 \
    --accuracy_ratings shell/output-analysis/csw-acc/id/qwen/pp/accuracy-outputs.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-pp.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B.jsonl \
#     postprocessed-results/pp-hi-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language hi \
#     --supported \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 5748

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/pp-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language hi \
    --supported \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 5748 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-results.jsonl \
#     postprocessed-results/pp-ig-Qwen3-8B-results-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 5735

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-results-test-v13.jsonl \
    postprocessed-results-test/pp-ig-Qwen3-8B-results-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 5735 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/pp-yo-Qwen3-8B.jsonl \
#     postprocessed-results/pp-yo-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 5746

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/pp-yo-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/pp-yo-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 5746 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/qwen/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/pp-am-Qwen3-8B-results.jsonl \
#     postprocessed-results/pp-am-Qwen3-8B-results-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 5735

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/pp-am-Qwen3-8B-results-test-v13.jsonl \
    postprocessed-results-test/pp-am-Qwen3-8B-results-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 5735 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-pp.jsonl