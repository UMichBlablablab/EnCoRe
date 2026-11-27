#!/bin/bash
# Step 3 of the Gemma Swahili MT post-processing pipeline: merge per-part Apertus
# outputs, reassemble sentences into per-sample records, and attach metadata.
# Run from the repo root after the improve_sw_mt_*_gemma*.sh jobs finish.
# Login-node script, no Slurm. Refuses to overwrite any existing output.
#
# Usage: compile-improved-sw-mt-gemma.sh [--only {answers,cot,both}]   (default: both)
#   answers  only the answers branch (feeds the langbridge builders)
#   cot      only the CoT branch (feeds the native-bridge builders)
# Each branch only checks and writes its own outputs, so the answers branch can run while the
# CoT array is still going. The CoT branch requires ALL parts below to exist and fails before
# writing anything otherwise: a bare `part*` glob would merge only the finished parts, and the
# refuse-if-exists guard would then lock that truncated file in.
#
# BASE, PARSING_OUT and PYTHON can be overridden from the environment (used by
# tests/test_compile_improved_sw_mt_gemma.py).
set -euo pipefail

BASE=${BASE:-${CSR_WORK}/reasoning-behavior/sft_data/langbridge}
PARSING_OUT=${PARSING_OUT:-parsing-out}
PYTHON=${PYTHON:-python}
EN=$BASE/en/google/gemma-4-26B-A4B-it
SW=$BASE/sw/google/gemma-4-26B-A4B-it
COT=$SW/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr
ANS=$SW/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr
V=v14

# Same order as PARTS in improve_sw_mt_cot_gemma{,_a6000}.sh.
PARTS=(part0 part0-1 part0-2 part1 part1-1 part1-2 part2 part2-1 part2-2 part3 part3-1 part3-2 \
       part4 part4-1 part5 part5-1 part6 part6-1 part6-2 part6-3)

ONLY=both
while [ $# -gt 0 ]; do
    case "$1" in
        --only) ONLY=${2:-}; shift 2 || shift ;;
        --only=*) ONLY=${1#*=}; shift ;;
        *) echo "Unknown argument: $1 (usage: $0 [--only {answers,cot,both}])" >&2; exit 1 ;;
    esac
done
case "$ONLY" in
    answers) DO_COT=0; DO_ANS=1 ;;
    cot)     DO_COT=1; DO_ANS=0 ;;
    both)    DO_COT=1; DO_ANS=1 ;;
    *) echo "Invalid --only '$ONLY': expected answers, cot or both" >&2; exit 1 ;;
esac

refuse_if_exists() {
    if [ -e "$1" ]; then
        echo "Refusing to overwrite existing file: $1" >&2
        exit 1
    fi
}

COT_OUT="$SW/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-$V.jsonl"
ANS_OUT="$SW/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-$V.jsonl"
COT_LOG="$PARSING_OUT/sw-improved-mt-cot-gemma-compilation-log-$V.txt"
ANS_LOG="$PARSING_OUT/sw-improved-mt-answers-gemma-compilation-log-$V.txt"

if [ "$DO_COT" = 1 ]; then
    for f in "$COT/improved-mt-rr-outputs.jsonl" \
             "$COT/improved-mt-rr-outputs-compiled-$V.jsonl" \
             "$COT_OUT" "$COT_LOG"; do
        refuse_if_exists "$f"
    done
    # Check every part exists before writing anything.
    part_files=()
    for part in "${PARTS[@]}"; do
        f="$COT/$part/improved-mt-rr-outputs.jsonl"
        if [ ! -e "$f" ]; then
            echo "Missing CoT part output: $f" >&2
            echo "Wait for the improve_sw_mt_cot_gemma*.sh array to finish, or rerun with --only answers." >&2
            exit 1
        fi
        part_files+=("$f")
    done
fi
if [ "$DO_ANS" = 1 ]; then
    for f in "$ANS/improved-mt-rr-outputs-compiled-$V.jsonl" "$ANS_OUT" "$ANS_LOG"; do
        refuse_if_exists "$f"
    done
fi

outs=()
# add_metadata2improved_mt.py joins sample_id -> id and DROPS unmatched rows; compare
# row counts if the output is much smaller than the compiled input.
if [ "$DO_COT" = 1 ]; then
    cat "${part_files[@]}" > "$COT/improved-mt-rr-outputs.jsonl"
    "$PYTHON" scripts/assemble_improved_mt.py \
        "$COT/improved-mt-rr-outputs.jsonl" \
        "$COT/improved-mt-rr-outputs-compiled-$V.jsonl" \
        > "$COT_LOG"
    "$PYTHON" scripts/add_metadata2improved_mt.py \
        "$COT/improved-mt-rr-outputs-compiled-$V.jsonl" \
        "$EN/gmmlu-sw-cot-all-deduped.jsonl" \
        "$COT_OUT"
    outs+=("$COT/improved-mt-rr-outputs-compiled-$V.jsonl" "$COT_OUT")
fi
if [ "$DO_ANS" = 1 ]; then
    "$PYTHON" scripts/assemble_improved_mt.py \
        "$ANS/improved-mt-rr-outputs.jsonl" \
        "$ANS/improved-mt-rr-outputs-compiled-$V.jsonl" \
        > "$ANS_LOG"
    "$PYTHON" scripts/add_metadata2improved_mt.py \
        "$ANS/improved-mt-rr-outputs-compiled-$V.jsonl" \
        "$EN/gmmlu-en-verified-with-sw-answers-deduped.jsonl" \
        "$ANS_OUT"
    outs+=("$ANS/improved-mt-rr-outputs-compiled-$V.jsonl" "$ANS_OUT")
fi

wc -l "${outs[@]}"
