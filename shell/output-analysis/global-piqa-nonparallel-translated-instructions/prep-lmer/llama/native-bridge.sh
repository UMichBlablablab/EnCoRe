export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# DeepSeek R1 Distill Llama 8B
## Native-language reasoning
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 397 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 558 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 463 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 447 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 476 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 139 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/native-bridge-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform native-language reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --mt_used \
    --train_exs 399 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
