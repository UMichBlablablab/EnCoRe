#!/usr/bin/env bash
# Run once after `source env.sh`.
#
# Two kinds of files hold ${CSR_WORK}-style variables that nothing expands at run time:
#   - yaml/**/*.yaml    LLaMA-Factory training configs
#   - shell/**/*.txt    lists of generation files read by the output-analysis launchers
# This writes the values from your environment into those files in place. git will then
# show them as modified; do not commit that change.
set -euo pipefail
: "${CSR_ROOT:?source env.sh first}" "${CSR_WORK:?source env.sh first}" "${CSR_WORK2:?source env.sh first}"
: "${HF_HOME:?source env.sh first}" "${LLAMA_FACTORY_DIR:?source env.sh first}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
n=0
while IFS= read -r -d '' f; do
    tmp=$(mktemp)
    envsubst '${HF_HOME} ${LLAMA_FACTORY_DIR} ${CSR_ROOT} ${CSR_WORK} ${CSR_WORK2}' < "$f" > "$tmp"
    cat "$tmp" > "$f"
    rm -f "$tmp"
    n=$((n + 1))
done < <(find yaml shell \( -name '*.yaml' -o -name '*.txt' \) -type f -print0)
echo "Rendered $n files."
