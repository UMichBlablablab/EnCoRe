## General MT
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## General MT
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-mt-ms-reasoning-eval-v10.jsonl \
#     postprocessed-results/llama-mt-ms-reasoning-eval-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 56730

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-mt-ms-reasoning-test-v13.jsonl \
    postprocessed-results-test/llama-mt-ms-reasoning-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 56730 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-sw-deepseek-llama8b-v10.jsonl \
#     postprocessed-results/mt-sw-deepseek-llama8b-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 57888

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-sw-deepseek-llama8b-test-v13.jsonl \
    postprocessed-results-test/mt-sw-deepseek-llama8b-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 57888 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-llama-v10.jsonl \
#     postprocessed-results/mt-id-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 40467

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-llama-test-v13.jsonl \
    postprocessed-results-test/mt-id-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 40467 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-deepseek-llama8b-v10.jsonl \
#     postprocessed-results/mt-hi-deepseek-llama8b-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language hi \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 56.79 \
#     --train_exs 60776

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-deepseek-llama8b-test-v13.jsonl \
    postprocessed-results-test/mt-hi-deepseek-llama8b-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 56.79 \
    --train_exs 60776 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-mt.jsonl  

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-ig-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/mt-ig-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 55456

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 55456 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-llama-v10.jsonl \
#     postprocessed-results/mt-yo-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 58414

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-llama-test-v13.jsonl \
    postprocessed-results-test/mt-yo-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 58414 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-mt.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-am-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/mt-am-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform machine translation" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 54825

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 54825 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-mt.jsonl