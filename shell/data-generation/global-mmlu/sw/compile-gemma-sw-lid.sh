#!/bin/bash
set -euo pipefail

OUT=${OUT:-${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Global-MMLU-LID}
NUM_SHARDS=${NUM_SHARDS:-20}
PYTHON=${PYTHON:-python}

refuse_if_exists() {
    if [ -e "$1" ]; then
        echo "Refusing to overwrite existing file: $1" >&2
        exit 1
    fi
}

refuse_if_exists "$OUT/lid-outputs.jsonl"
refuse_if_exists "$OUT/global-mmlu-lid.jsonl"

shards=()
for i in $(seq 0 $((NUM_SHARDS - 1))); do
    f="$OUT/lid-outputs.shard${i}of${NUM_SHARDS}.jsonl"
    if [ ! -e "$f" ]; then
        echo "Missing shard: $f" >&2
        exit 1
    fi
    shards+=("$f")
done

cat "${shards[@]}" > "$OUT/lid-outputs.jsonl"

"$PYTHON" scripts/postprocess_lid.py "$OUT/lid-outputs.jsonl" "$OUT/global-mmlu-lid.jsonl"

wc -l "$OUT/lid-outputs.jsonl" "$OUT/global-mmlu-lid.jsonl"
