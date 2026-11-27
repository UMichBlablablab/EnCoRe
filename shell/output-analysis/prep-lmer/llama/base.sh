#!/bin/bash
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# DeepSeek R1 Distill Llama 8B
## Base
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ms-llama.jsonl \
#     postprocessed-results/base-ms-llama-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ms-llama-test-v13.jsonl \
    postprocessed-results-test/base-ms-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-sw-llama-v9.jsonl \
#     postprocessed-results/base-sw-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-sw-llama-test-v13.jsonl \
    postprocessed-results-test/base-sw-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-id-DeepSeek-R1-Distill-Llama-8B.jsonl \
#     postprocessed-results/base-id-DeepSeek-R1-Distill-Llama-8B-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-id-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/base-id-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-hi-DeepSeek-R1-Distill-Llama-8B.jsonl \
#     postprocessed-results/base-hi-DeepSeek-R1-Distill-Llama-8B-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language hi \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 56.79 \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/base-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 56.79 \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ig-llama-v9.jsonl \
#     postprocessed-results/base-ig-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-ig-llama-test-v13.jsonl \
    postprocessed-results-test/base-ig-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-yo-llama-v9.jsonl \
#     postprocessed-results/base-yo-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-yo-llama-test-v13.jsonl \
    postprocessed-results-test/base-yo-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-base.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-am-DeepSeek-R1-Distill-Llama-8B.jsonl \
#     postprocessed-results/base-am-DeepSeek-R1-Distill-Llama-8B-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Base reasoning model" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 0

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/base-am-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Base reasoning model" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 0 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/baseline_eval/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-base-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-base.jsonl