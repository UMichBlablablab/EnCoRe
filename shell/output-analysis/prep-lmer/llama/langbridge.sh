export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## English-language reasoning
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ms-Llama-8B-v10.jsonl \
#     postprocessed-results/langbridge-ms-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language ms \
#     --mt 66.3 \
#     --word_lid  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 523

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ms-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-ms-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language ms \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 430 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-sw-llama-v10.jsonl \
#     postprocessed-results/langbridge-sw-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language sw \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 464

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-sw-llama-test-v13.jsonl \
    postprocessed-results-test/langbridge-sw-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language sw \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 511 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-langbridge.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-v13.jsonl \
    --mt_used \
    --train_exs 497 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-hi-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/langbridge-hi-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 466

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 490 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ig-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/langbridge-ig-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 428

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 495 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-yo-Llama-8B-v10.jsonl \
#     postprocessed-results/langbridge-yo-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 427

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-yo-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-yo-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 517 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-langbridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-am-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/langbridge-am-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune for reasoning in English" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 340

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/langbridge-am-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune for reasoning in English" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-v13.jsonl \
    --mt_used \
    --train_exs 253 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-langbridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-langbridge.jsonl