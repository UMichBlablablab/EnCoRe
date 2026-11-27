## Strategic CSW
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/strategic-csw-ms-Qwen3-8B-v6.jsonl \
#     postprocessed-results/strategic-csw-ms-Qwen3-8B-post-v6.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language ms \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/output-lids-2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 443

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/strategic-csw-ms-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 451 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-strategic-csw.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/strategic-csw-sw-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 277 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/strategic-csw-id-Qwen3-8B.jsonl \
#     postprocessed-results/strategic-csw-id-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language id \
#     --supported \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/output-lids/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 470

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/strategic-csw-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/word-lid-v13.jsonl \
    --mt 68.88 \
    --train_exs 414 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B.jsonl \
#     postprocessed-results/strategic-csw-hi-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language hi \
#     --supported \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 364

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/strategic-csw-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language hi \
    --supported \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 299 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/strategic-csw-ig-Qwen3-8B.jsonl \
#     postprocessed-results/strategic-csw-ig-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 464

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/strategic-csw-ig-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-ig-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 335 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/strategic-csw-yo-Qwen3-8B.jsonl \
#     postprocessed-results/strategic-csw-yo-Qwen3-8B-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 413
    
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/strategic-csw-yo-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-yo-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 258 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/qwen/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/strategic-csw-am-Qwen3-8B-v6.jsonl \
#     postprocessed-results/strategic-csw-am-Qwen3-8B-v6-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/word-lid.jsonl \
#     --train_exs 381

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/strategic-csw-am-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-am-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/word-lid-v13.jsonl \
    --train_exs 200 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-strategic-csw.jsonl