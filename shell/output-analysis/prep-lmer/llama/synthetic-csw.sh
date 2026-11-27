## Synthetic CSW

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 410 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-sw-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-sw-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 59.13 \
#     --mt_used True \
#     --train_exs 455

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-sw-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 575 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language hi \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 56.79 \
#     --mt_used \
#     --train_exs 433

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 481 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language ig \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 40.56 \
#     --mt_used True \
#     --train_exs 409

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 510 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 68.88 \
#     --mt_used True \
#     --train_exs 492

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 487 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-synthetic.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/synthetic-csw-am-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 171 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-synthetic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-synthetic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-yo-Llama-8B-v10.jsonl \
#     postprocessed-results/synthetic-csw-yo-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform synthetically code-switched reasoning" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 406