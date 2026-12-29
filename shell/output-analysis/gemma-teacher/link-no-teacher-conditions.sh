#!/bin/bash
# Build postprocessed-results-gemma-plus-noteacher/{global-mmlu,global-piqa}/ for
# notebooks/pooled-lmer.R's --mmlu-dir/--piqa-dir: symlinks (no copies) to - the four recoded
# Gemma-demonstration files (Qwen3-8B, Swahili), and - the three recoded v13 Qwen3-8B Swahili
# conditions that use no teacher demonstrations (base, mt, pp), which the Gemma experiment shares
# rather than re-running.
#
# Usage (CPU, seconds): bash shell/output-analysis/gemma-teacher/link-no-teacher-conditions.sh
#   ROOT=<repo root>  (default ${CSR_ROOT})
#   OUT, GEMMA_MMLU, GEMMA_PIQA, V13_MMLU, V13_PIQA override the output / source directories
#   (defaults below, under ROOT), e.g. to link the valid-responses-only copies (README,
#   "Valid-Responses-Only Reruns").
set -euo pipefail

ROOT="${ROOT:-${CSR_ROOT}}"
OUT="${OUT:-$ROOT/postprocessed-results-gemma-plus-noteacher}"

GEMMA_MMLU="${GEMMA_MMLU:-$ROOT/postprocessed-results-gemma-recoded-v2}"
GEMMA_PIQA="${GEMMA_PIQA:-$ROOT/postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2}"
V13_MMLU="${V13_MMLU:-$ROOT/postprocessed-results-test-recoded-v2}"
V13_PIQA="${V13_PIQA:-$ROOT/postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2}"

GEMMA_STEMS=(langbridge native-bridge strategic-csw synthetic-csw)
NO_TEACHER=(base mt pp)

sources=()
for s in "${GEMMA_STEMS[@]}"; do
  sources+=("global-mmlu $GEMMA_MMLU/$s-sw-Qwen3-8B-gemma-test-v14-post.jsonl")
  sources+=("global-piqa $GEMMA_PIQA/$s-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions-post.jsonl")
done
for c in "${NO_TEACHER[@]}"; do
  sources+=("global-mmlu $V13_MMLU/$c-sw-Qwen3-8B-test-v13-post.jsonl")
  sources+=("global-piqa $V13_PIQA/$c-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl")
done

missing=0
for entry in "${sources[@]}"; do
  src="${entry#* }"
  if [[ ! -f "$src" ]]; then echo "missing source: $src" >&2; missing=1; fi
done
[[ $missing -eq 0 ]] || exit 1

for entry in "${sources[@]}"; do
  ds="${entry%% *}"
  src="${entry#* }"
  link="$OUT/$ds/$(basename "$src")"
  mkdir -p "$OUT/$ds"
  if [[ -L "$link" && "$(readlink "$link")" == "$src" ]]; then
    continue
  fi
  if [[ -e "$link" || -L "$link" ]]; then
    echo "refusing to replace existing $link" >&2
    exit 1
  fi
  ln -s "$src" "$link"
done

for ds in global-mmlu global-piqa; do
  echo "$OUT/$ds: $(ls "$OUT/$ds" | wc -l) files"
done
