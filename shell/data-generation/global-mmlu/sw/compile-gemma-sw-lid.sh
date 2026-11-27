#!/bin/bash
# Merge the 20 Gemma Swahili LID shards and postprocess them (see README, "Swahili strategic
# code-switching (Gemma-4)"). Run after every task of the sw-lid-gemma-a6000.sh array has finished;
# its output, Global-MMLU-LID/global-mmlu-lid.jsonl, is the --lids input of
# shell/build-datasets/strategic-csw/sw/*-gemma.sh.
#
# Shards are concatenated in NUMERIC order, not with a `shard*of20` glob. lid.py splits the
# requests into contiguous shards and postprocess_lid.py only unions LID codes over consecutive
# rows of the same sample_id, so a lexical glob (shard0, shard1, shard10, ..., shard2) splits any
# sample that straddles a shard boundary into two partial rows.
#
# Login-node script, no GPU. Refuses to overwrite any existing output. OUT, NUM_SHARDS and PYTHON
# can be overridden from the environment (used by tests/test_compile_gemma_sw_lid.py).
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

# Check every shard exists before writing anything.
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
