export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# Qwen 3 8B
## Translate reasoning prompts
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/pp-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-ms-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ms \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 5773 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/pp-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language sw \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 5744 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/pp-id-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-id-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language id \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 5746 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/pp-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-hi-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language hi \
    --supported \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 5748 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/pp-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-ig-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 5735 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/pp-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-yo-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 5746 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/pp-am-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/pp-am-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model Qwen/Qwen3-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 5735 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
