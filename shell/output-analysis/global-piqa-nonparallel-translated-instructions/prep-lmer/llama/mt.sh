export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# DeepSeek R1 Distill Llama 8B
## General MT
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --train_exs 56730 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --train_exs 57888 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --train_exs 40467 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --train_exs 60776 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --train_exs 55456 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-yo-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-yo-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --train_exs 58414 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/mt-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform machine translation" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --train_exs 54825 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
