## Synthetic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/synthetic-csw-ms-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-ms-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ms \
    --mt 66.3 \
    --mt_used \
    --word_lid  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 463 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/synthetic-csw-sw-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language sw \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 451

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/synthetic-csw-sw-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-sw-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language sw \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 592 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/synthetic-csw-hi-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/synthetic-csw-hi-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 361

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/synthetic-csw-hi-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-hi-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 265 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/microsoft/Phi-4-reasoning/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/synthetic-csw-ig-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 402

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/synthetic-csw-ig-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-ig-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 500 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/microsoft/Phi-4-reasoning/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/synthetic-csw-id-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/synthetic-csw-id-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language id \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 510

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/synthetic-csw-id-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-id-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 510 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings  shell/output-analysis/csw-fluency/id/phi/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/synthetic-csw-am-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/synthetic-csw-am-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 333

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/synthetic-csw-am-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-am-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 174 \
    --accuracy_ratings  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/microsoft/Phi-4-reasoning/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings  shell/output-analysis/csw-fluency/am/phi/fluency-outputs-synthetic.jsonl