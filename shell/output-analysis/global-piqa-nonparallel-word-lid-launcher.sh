#!/bin/bash
# Run every Global PIQA word-level LID script (CPU).
find shell/output-analysis/global-piqa-nonparallel-translated-instructions/word-lid \
    shell/output-analysis/gemma-teacher/global-piqa-nonparallel-translated-instructions/word-lid \
    -type f -name '*.sh' -print0 | while IFS= read -r -d '' filepath; do
    "$filepath"
done
