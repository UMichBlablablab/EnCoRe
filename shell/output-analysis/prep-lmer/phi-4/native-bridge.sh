
## Native-language reasoning
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Native-language reasoning
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-ms-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language ms \
#     --mt 66.3 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 462

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/native-bridge-ms-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ms \
    --mt 66.3 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 457 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/native-bridge-sw-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-sw-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language sw \
#     --mt 59.13 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 443

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/native-bridge-sw-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/native-bridge-sw-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language sw \
    --mt 59.13 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 570 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/native-bridge-hi-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-hi-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 355

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/native-bridge-hi-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/native-bridge-hi-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 243 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/native-bridge-ig-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-ig-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 392

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/native-bridge-ig-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/native-bridge-ig-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 429 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/native-bridge-yo-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-yo-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used \
#     --train_exs 390
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/native-bridge-id-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-id-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language id \
#     --mt 68.88 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 486

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/native-bridge-id-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/native-bridge-id-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language id \
    --mt 68.88 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 491 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/phi/fluency-outputs-native.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/native-bridge-am-Phi-4-reasoning-v10.jsonl \
#     postprocessed-results/native-bridge-am-Phi-4-reasoning-v10-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to perform native-language reasoning" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --mt_used True \
#     --train_exs 129

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/native-bridge-am-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/native-bridge-am-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt_used \
    --train_exs 132 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/accuracy-outputs-native-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/phi/fluency-outputs-native.jsonl