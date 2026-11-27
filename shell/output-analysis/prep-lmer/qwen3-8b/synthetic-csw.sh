
## Synthetic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/synthetic-csw-ms-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ms \
    --supported \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --train_exs 451 \
    --mt_used \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-synthetic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-sw-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language sw \
#     --supported \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 444

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language sw \
    --supported \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 565 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-synthetic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-hi-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language hi \
#     --supported \
#     --mt 56.79 \
#     --word_lid  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 363

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/synthetic-csw-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language hi \
    --supported \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 310 \
    --accuracy_ratings  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-ig-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 409

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/synthetic-csw-ig-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-ig-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 505 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-synthetic.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/synthetic-csw-am-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-am-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 296 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-synthetic.jsonl
 
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/synthetic-csw-id-Qwen3-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-id-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language id \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 495 \
#     --supported

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/synthetic-csw-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 460 \
    --supported \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/Qwen/Qwen3-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-synthetic.jsonl