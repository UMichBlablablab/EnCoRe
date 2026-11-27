# uncomment below to run all word lid scripts

# find shell/output-analysis/global-piqa-nonparallel-translated-instructions/word-lid -type f -print0 | while IFS= read -r -d '' filepath; do
#     "$filepath"
# done

# find shell/output-analysis/gemma-teacher/global-mmlu/word-lid/sw -type f -print0 | while IFS= read -r -d '' filepath; do
#     "$filepath"
# done

find shell/output-analysis/gemma-teacher/global-piqa-nonparallel/word-lid/sw/qwen3-8b -type f -print0 | while IFS= read -r -d '' filepath; do
    "$filepath"
done

# uncomment below to run only Igbo (fasttext) word lid scripts
# find shell/output-analysis/global-piqa-nonparallel/word-lid/ig -type f -print0 | while IFS= read -r -d '' filepath; do
#     "$filepath"
# done
