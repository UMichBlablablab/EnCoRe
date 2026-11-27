export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## Native-language reasoning
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/native-bridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 457 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/native-bridge-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 570 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/native-bridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 243 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/native-bridge-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 429 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/native-bridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 491 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/native-bridge-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 132 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/native-bridge-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-yo-Phi-4-reasoning-eval-v10-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to perform native-language reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --mt_used \
    --train_exs 390 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
