export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

## Translate reasoning prompts
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/phi-4-pp-ms-reasoning-eval.jsonl \
#     postprocessed-results/phi-4-pp-ms-reasoning-eval-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language ms \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid.jsonl \
#     --mt 66.3 \
#     --train_exs 2548

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/phi-4-pp-ms-reasoning-test-v13.jsonl \
    postprocessed-results-test/phi-4-pp-ms-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ms \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 66.3 \
    --train_exs 2548 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ms/phi4/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning.jsonl \
#     postprocessed-results/pp-sw-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language sw \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/output-lids/word-lid.jsonl \
#     --mt 59.13 \
#     --train_exs 2553

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/pp-sw-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/pp-sw-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language sw \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 59.13 \
    --train_exs 2553 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/sw/phi/fluency-outputs-pp.jsonl
       
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/phi-4-pp-id-reasoning-eval.jsonl \
#     postprocessed-results/phi-4-pp-id-reasoning-eval-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language id \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/lids/2026-02-20/word-lid.jsonl \
#     --mt 68.88 \
#     --train_exs 2548

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/phi-4-pp-id-reasoning-test-v13.jsonl \
    postprocessed-results-test/phi-4-pp-id-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language id \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --mt 68.88 \
    --train_exs 2548 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/id/phi/fluency-outputs-pp.jsonl
    
# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/pp-hi-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/pp-hi-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language hi \
#     --mt 56.79 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 2547

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/pp-hi-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/pp-hi-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language hi \
    --mt 56.79 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 2547 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/hi/phi/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/pp-ig-phi4-results.jsonl \
#     postprocessed-results/pp-ig-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language ig \
#     --mt 40.56 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 2550

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/pp-ig-phi4-test-v13.jsonl \
    postprocessed-results-test/pp-ig-phi4-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language ig \
    --mt 40.56 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 2550 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ig/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/ig/phi/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/pp-am-microsoft-Phi-4-reasoning.jsonl \
#     postprocessed-results/pp-am-microsoft-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language am \
#     --mt 38.31 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 2546

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/pp-am-microsoft-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/pp-am-microsoft-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language am \
    --mt 38.31 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 2546 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/am/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/am/phi/fluency-outputs-pp.jsonl

# python scripts/prep_lmer_data.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning.jsonl \
#     postprocessed-results/pp-yo-Phi-4-reasoning-post.jsonl \
#     --model microsoft/Phi-4-reasoning \
#     --condition "Fine-tune to translate reasoning prompts into English" \
#     --language yo \
#     --mt 22.65 \
#     --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/word-lid.jsonl \
#     --train_exs 2548

python scripts/prep_lmer_data.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/pp-yo-Phi-4-reasoning-test-v13.jsonl \
    postprocessed-results-test/pp-yo-Phi-4-reasoning-test-v13-post.jsonl \
    --model microsoft/Phi-4-reasoning \
    --condition "Fine-tune to translate reasoning prompts into English" \
    --language yo \
    --mt 22.65 \
    --word_lid ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/word-lid-test-v13.jsonl \
    --train_exs 2548 \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/microsoft/Phi-4-reasoning/accuracy-outputs-pp-csw-ids.jsonl \
    --fluency_ratings shell/output-analysis/csw-fluency/yo/phi/fluency-outputs-pp.jsonl