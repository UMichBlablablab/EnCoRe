## Strategic CSW
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Strategic CSW
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/strategic-csw-ms-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 447

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-ms-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 408 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/strategic-csw-sw-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/strategic-csw-sw-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 428

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/strategic-csw-sw-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-sw-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 284 \
    --accuracy_ratings  ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-strategic-csw.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/strategic-csw-id-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/strategic-csw-id-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language id \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 477

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/strategic-csw-id-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-id-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/word-lid-v13.jsonl \
    --train_exs 477 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/phi/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/strategic-csw-hi-microsoft-Phi-4-reasoning-v9.jsonl \
#     postprocessed-results/strategic-csw-hi-microsoft-Phi-4-reasoning-v9-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 361

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/strategic-csw-hi-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-hi-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 256 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/strategic-csw-ig-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 461

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-ig-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 328 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-strategic-csw.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/strategic-csw-yo-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/strategic-csw-yo-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 410

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/strategic-csw-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-yo-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 196 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/phi/fluency-outputs-strategic.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/strategic-csw-am-microsoft-Phi-4-reasoning-v6.jsonl \
#     postprocessed-results/strategic-csw-am-microsoft-Phi-4-reasoning-v6-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 347

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/strategic-csw-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-am-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 166 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/microsoft/Phi-4-reasoning/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/phi/fluency-outputs-strategic-csw.jsonl