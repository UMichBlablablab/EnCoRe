export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Translate reasoning prompts
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ms-DeepSeek-R1-Distill-Llama-8B-v9.jsonl \
#     postprocessed-results/pp-ms-DeepSeek-R1-Distill-Llama-8B-v9-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 5878

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/pp-ms-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl  \
    --mt 66.3 \
    --train_exs 5878 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/llama/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-sw-DeepSeek-R1-Distill-Llama-8B-v10.jsonl \
#     postprocessed-results/pp-sw-DeepSeek-R1-Distill-Llama-8B-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 5876

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-sw-DeepSeek-R1-Distill-Llama-8B-test-v13.jsonl \
    postprocessed-results-test/pp-sw-DeepSeek-R1-Distill-Llama-8B-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 5876 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/llama/fluency-outputs-pp.jsonl
       
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-pp-id-reasoning-eval-v10.jsonl \
#     postprocessed-results/llama-pp-id-reasoning-eval-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 5878
    
python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/llama-pp-id-reasoning-test-v13.jsonl \
    postprocessed-results-test/llama-pp-id-reasoning-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 5878 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/llama/fluency-outputs-pp.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-deepseek-llama-v10.jsonl \
#     postprocessed-results/pp-hi-deepseek-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 5872

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-hi-deepseek-llama-test-v13.jsonl \
    postprocessed-results-test/pp-hi-deepseek-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 5872 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/llama/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ig-deepseek-llama-v10.jsonl \
#     postprocessed-results/pp-ig-deepseek-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 5865

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-ig-deepseek-llama-test-v13.jsonl \
    postprocessed-results-test/pp-ig-deepseek-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 5865 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/llama/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-am-deepseek-llama-v10.jsonl \
#     postprocessed-results/pp-am-deepseek-llama-v10-post.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --train_exs 5864

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-am-deepseek-llama-test-v13.jsonl \
    postprocessed-results-test/pp-am-deepseek-llama-test-v13-post.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --train_exs 5864 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/llama/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/parallel-prompts-yo-llama-v10.jsonl \
#     postprocessed-results/parallel-prompts-yo-llama-v10-post.jsonl \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid.jsonl \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language yo \
#     --mt 22.65 \
#     --train_exs 5878

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/parallel-prompts-yo-llama-test-v13.jsonl \
    postprocessed-results-test/parallel-prompts-yo-llama-test-v13-post.jsonl \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/word-lid-test-v13.jsonl \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language yo \
    --mt 22.65 \
    --train_exs 5878 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/llama/fluency-outputs-pp.jsonl