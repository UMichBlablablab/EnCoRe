export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# DeepSeek R1 Distill Llama 8B
## Synthetic CSW
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 66.3 \
    --mt_used \
    --train_exs 410 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 59.13 \
    --mt_used \
    --train_exs 575 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-hi-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language hi \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 56.79 \
    --mt_used \
    --train_exs 481 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-ig-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language ig \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 40.56 \
    --mt_used \
    --train_exs 510 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 68.88 \
    --mt_used \
    --train_exs 487 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-am-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language am \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 38.31 \
    --mt_used \
    --train_exs 171 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-translated-instructions.jsonl \
    postprocessed-results-global-piqa-nonparallel-translated-instructions/synthetic-csw-yo-DeepSeek-R1-Distill-Llama-8B-eval-v10-global-piqa-nonparallel-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to perform synthetically code-switched reasoning" \
    --language yo \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-global-piqa-nonparallel-translated-instructions.jsonl \
    --mt 22.65 \
    --mt_used \
    --train_exs 416 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-global-piqa-nonparallel-translated-instructions.jsonl \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl
