
## Native-language reasoning
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Native-language reasoning
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ms \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 397 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-native-bridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language sw \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 443

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language sw \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 558 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-native-bridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 426

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 463 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-native-bridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language ig \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 40.56 \
#     --mt_used True \
#     --train_exs 395

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-v13.jsonl \
#     postprocessed-results/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-v13-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language ig \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-v13.jsonl \
#     --mt 40.56 \
#     --mt_used \
#     --train_exs 447

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 447 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-native-bridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language id \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt_used \
#     --train_exs 491

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 476 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-bridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-native-bridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-am-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/native-bridge-am-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language am \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 38.31 \
#     --mt_used \
#     --train_exs 326

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-am-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-am-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 139 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-native-bridge.jsonl
