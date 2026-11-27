export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# DeepSeek R1 Distill Llama 8B
## Translate reasoning prompts
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 66.3 \
    --train_exs 5878 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 59.13 \
    --train_exs 5876 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 68.88 \
    --train_exs 5878 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 56.79 \
    --train_exs 5872 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 40.56 \
    --train_exs 5865 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 38.31 \
    --train_exs 5864 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-yo-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel.jsonl \
    postprocessed-results-global-piqa-nonparallel/pp-yo-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel.jsonl \
    --mt 22.65 \
    --train_exs 5878 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel.jsonl
