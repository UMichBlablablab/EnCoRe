export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Phi 4 reasoning
## Translate reasoning prompts
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/pp-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-ms-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 2548 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-sw-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 2553 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/pp-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-id-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 2548 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/pp-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-hi-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 2547 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/pp-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-ig-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 2550 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/pp-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-am-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 2546 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-yo-Phi-4-reasoning-test-v13-global-piqa-nonparallel-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 2548 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
