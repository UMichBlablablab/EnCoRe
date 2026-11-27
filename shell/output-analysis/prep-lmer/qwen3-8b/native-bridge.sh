
## Native-language reasoning
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-eval/native-bridge-ms-Qwen3-8B-v10.jsonl \
#     postprocessed-results/native-bridge-ms-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language ms \
#     --mt 66.3 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/word-lid.jsonl \
#     --supported \
#     --mt_used True \
#     --train_exs 458

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/reasoning-test/native-bridge-ms-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-ms-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ms \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --supported \
    --mt_used \
    --train_exs 441 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/qwen3-8b/fluency-outputs-native.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/reasoning-eval/native-bridge-sw-Qwen3-8B-v10.jsonl \
#     postprocessed-results/native-bridge-sw-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language sw \
#     --supported \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 439

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/reasoning-eval/native-bridge-sw-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-sw-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language sw \
    --supported \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 552 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-8B/accuracy-outputs-native-bridge-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/qwen/fluency-outputs-native-bridge.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-eval/native-bridge-hi-Qwen3-8B-v10.jsonl \
#     postprocessed-results/native-bridge-hi-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 358 \
#     --supported

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/reasoning-test/native-bridge-hi-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-hi-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 289 \
    --supported \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/qwen/fluency-outputs-native.jsonl
 
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/reasoning-eval/native-bridge-ig-Qwen3-8B-v10.jsonl \
#     postprocessed-results/native-bridge-ig-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 394

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/reasoning-eval/native-bridge-ig-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-ig-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 446 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/qwen/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/native-langbridge-am-Qwen3-8B-v10.jsonl \
#     postprocessed-results/native-bridge-am-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 248

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/native-langbridge-am-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-am-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 236 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/qwen/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/native-bridge-id-Qwen3-8B-v10.jsonl \
#     postprocessed-results/native-bridge-id-Qwen3-8B-v10-post.jsonl \
#     --model Qwen/Qwen3-8B \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language id \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 486 \
#     --supported

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/reasoning-eval/native-bridge-id-Qwen3-8B-test-v13.jsonl \
    postprocessed-results-test/native-bridge-id-Qwen3-8B-test-v13-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 438 \
    --supported \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/qwen/fluency-outputs-native.jsonl