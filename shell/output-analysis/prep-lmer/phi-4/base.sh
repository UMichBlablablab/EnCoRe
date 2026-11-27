export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## Base
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning.jsonl \
#     postprocessed-results/base-ms-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/base-ms-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/base-ms-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning.jsonl \
#     postprocessed-results/base-sw-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/base-sw-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/base-sw-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/output-lids/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-phi4.jsonl \
#     postprocessed-results/base-id-phi4-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/base-id-phi4-test-v13.jsonl \
    postprocessed-results-test/base-id-phi4-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/phi/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/base-hi-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/base-hi-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/base-hi-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/base-hi-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning.jsonl \
#     postprocessed-results/base-ig-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/base-ig-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/base-ig-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings  ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/base-yo-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 0


python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/base-yo-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/base-yo-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/phi/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/base-am-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/base-am-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Base reasoning model" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/base-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/base-am-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Base reasoning model" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/microsoft/Phi-4-reasoning/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/phi/fluency-outputs-base.jsonl