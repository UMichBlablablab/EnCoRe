export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## English-language reasoning
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi4-v10.jsonl \
#     postprocessed-results/langbridge-ms-Phi4-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune for reasoning in English" \
#     --language ms \
#     --mt 66.3 \
#     --word_lid  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 523

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/langbridge-ms-Phi4-test-v13.jsonl \
    postprocessed-results-test/langbridge-ms-Phi4-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language ms \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 461 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-langbridge.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/langbridge-sw-Phi4-test-v13.jsonl \
    postprocessed-results-test/langbridge-sw-Phi4-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language sw \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 567 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings  shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/langbridge-hi-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/langbridge-hi-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune for reasoning in English" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 382

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/langbridge-hi-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/langbridge-hi-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 303 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-langbridge.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/langbridge-id-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/langbridge-id-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/word-lid-v13.jsonl \
    --mt_used \
    --train_exs 525 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/phi/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/langbridge-ig-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune for reasoning in English" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 425

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/langbridge-ig-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/langbridge-ig-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 488 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-langbridge.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/langbridge-yo-Phi4-v10.jsonl \
#     postprocessed-results/langbridge-yo-Phi4-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune for reasoning in English" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 418

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/langbridge-yo-Phi4-test-v13.jsonl \
    postprocessed-results-test/langbridge-yo-Phi4-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 490 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/phi/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/langbridge-am-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/langbridge-am-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune for reasoning in English" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 340

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/langbridge-am-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/langbridge-am-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune for reasoning in English" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 253 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/microsoft/Phi-4-reasoning/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/phi/fluency-outputs-langbridge.jsonl