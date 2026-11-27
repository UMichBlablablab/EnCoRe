## General MT
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## General MT
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/phi-4-mt-ms-reasoning-eval.jsonl \
#     postprocessed-results/phi-4-mt-ms-reasoning-eval-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 4187

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/phi-4-mt-ms-reasoning-test-v13.jsonl \
    postprocessed-results-test/phi-4-mt-ms-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 4187 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/phi-4-mt-sw-reasoning-eval.jsonl \
#     postprocessed-results/phi-4-mt-sw-reasoning-eval-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 4197

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/mt-sw-microsoft-phi4-test-v13.jsonl \
    postprocessed-results-test/phi-4-mt-sw-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 4197 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/phi-4-mt-id-reasoning-eval.jsonl \
#     postprocessed-results/phi-4-mt-id-reasoning-eval-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/output-lids/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 4069

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/phi-4-mt-id-reasoning-test-v13.jsonl \
    postprocessed-results-test/phi-4-mt-id-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 4069 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/phi/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/phi-4-mt-hi-reasoning-eval.jsonl \
#     postprocessed-results/phi-4-mt-hi-reasoning-eval-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 4211

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/phi-4-mt-hi-test-v13.jsonl \
    postprocessed-results-test/phi-4-mt-hi-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 4211 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/mt-ig-Phi-4-reasoning.jsonl \
#     postprocessed-results/mt-ig-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 4186

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/mt-ig-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/mt-ig-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 4186 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4.jsonl \
#     postprocessed-results/mt-yo-Phi-4-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 4199

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/mt-yo-Phi-4-test-v13.jsonl \
    postprocessed-results-test/mt-yo-Phi-4-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 4199 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/phi/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/mt-am-Phi-4-reasoning.jsonl \
#     postprocessed-results/mt-am-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform machine translation" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 4180

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/mt-am-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/mt-am-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform machine translation" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 4180 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/microsoft/Phi-4-reasoning/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/phi/fluency-outputs-mt.jsonl