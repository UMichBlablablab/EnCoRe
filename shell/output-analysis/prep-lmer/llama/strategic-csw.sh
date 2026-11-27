## Strategic CSW
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Strategic CSW
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ms-llama-v9.jsonl \
#     postprocessed-results/strategic-csw-ms-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 448

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ms-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-ms-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 375 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-strategic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-sw-llama-v9.jsonl \
#     postprocessed-results/strategic-csw-sw-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 427

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-sw-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-sw-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 284 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-strategic.jsonl
    
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-hi-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-hi-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 436 \
    --accuracy_ratings shell/output-analysis/csw-acc/hi/llama/strategic/accuracy-outputs.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-strategic.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-id-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-id-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-v13.jsonl \
    --train_exs 460 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-strategic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ig-deepseek-llama-v10.jsonl \
#     postprocessed-results/strategic-csw-ig-deepseek-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 465

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-ig-deepseek-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-ig-deepseek-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 216 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-strategic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-yo-llama-v9.jsonl \
#     postprocessed-results/strategic-csw-yo-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 419
    
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-yo-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-yo-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 286 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-strategic.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-am-llama-v9.jsonl \
#     postprocessed-results/strategic-csw-am-llama-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform strategically code-switched reasoning" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 348

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-am-llama-test-v13.jsonl \
    postprocessed-results-test/strategic-csw-am-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform strategically code-switched reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-v13.jsonl \
    --train_exs 166 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-strategic-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-strategic.jsonl