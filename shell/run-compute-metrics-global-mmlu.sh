#!/bin/bash
# Run every Global MMLU compute-metrics leaf script under shell/compute-metrics/**/*.sh
# (the Global PIQA Nonparallel subtrees are excluded; see
# shell/run-compute-metrics-global-piqa-nonparallel.sh for those).
#
# These are plain CPU jobs (scripts/compute_metrics.py does not touch a GPU), so they
# run here as bounded-parallelism background processes instead of going through Slurm.
#
# Unlike the Global PIQA runner, the Global MMLU scored .jsonl files and parsing-out/
# logs on disk predate the improved answer parser (commit 1d4c8752) and have not been
# rescored yet. To avoid overwriting them, this runner requires either -o/--output-suffix
# (every leaf's --output ...jsonl and parsing-out/ log paths are rewritten in memory to
# add the suffix before running -- the checked-in leaf scripts themselves are never
# modified) or an explicit --in-place opt-out.
#
# Usage:
#   shell/run-compute-metrics-global-mmlu.sh (-o SUFFIX | --in-place) \
#       [-j N] [-f PATTERN] [-r DIR] [-s] [-n] [-h]
#
#   -o, --output-suffix SUFFIX  Rewrite every leaf's --output path from X.jsonl to
#                       X-SUFFIX.jsonl, and every parsing-out/ path it redirects into to
#                       parsing-out-SUFFIX/, before running it. Required unless --in-place
#                       is passed. Mutually exclusive with --in-place.
#   --in-place          Run leaves unmodified, overwriting their existing --output .jsonl
#                       and parsing-out/**.txt logs. Mutually exclusive with -o.
#   -j, --jobs N        Max concurrent scripts (default: 8; 1 = sequential)
#   -f, --filter PAT    Only run scripts whose repo-relative path matches PAT
#                        (substring match, e.g. -f baseline or -f 'mt/hi')
#   -r, --leaf-root DIR Run the leaves under DIR instead of shell/compute-metrics
#                        (relative paths are resolved against the repo root). Any
#                        global-piqa-nonparallel* subtree under DIR is still excluded.
#                        Runner logs go to <parsing-out root>/launch-logs/<basename of DIR>.
#   -s, --skip-existing Skip scripts whose (possibly suffixed) --output .jsonl already
#                        exists and is non-empty (i.e. only run what hasn't been computed)
#   -n, --dry-run        List the scripts that would run and exit
#   -h, --help           Show this help
#
# DRY_RUN=1 in the environment is equivalent to --dry-run.
# SKIP_EXISTING=1 in the environment is equivalent to --skip-existing.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
LEAF_ROOT="$REPO_ROOT/shell/compute-metrics"

JOBS=8
FILTER=""
OUTPUT_SUFFIX=""
IN_PLACE=0
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-0}

usage() {
    sed -n '2,38p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Echo the --output path a compute-metrics leaf script passes to
# scripts/compute_metrics.py, or nothing if it can't be determined.
leaf_output_path() {
    sed -n 's/^[[:space:]]*--output[[:space:]]\{1,\}\([^[:space:]\\]\{1,\}\).*/\1/p' "$1" | head -n 1
}

# Echo the parsing-out/**.txt log path(s) a leaf script redirects into, one per line
# (deduplicated), or nothing if it has none.
leaf_log_paths() {
    sed -n '/^[[:space:]]*#/!{ s/.*[^-[:alnum:]_]\(parsing-out[^[:space:]]*\.txt\).*/\1/p }' "$1" | sort -u
}

# Rewrite a leaf's non-comment --output ....jsonl and parsing-out/ paths to add
# OUTPUT_SUFFIX, writing the result to $2. The source file ($1) is never modified.
rewrite_leaf() {
    sed -E \
        -e '/^[[:space:]]*#/!s#(--output[[:space:]]+[^[:space:]\\]+)\.jsonl#\1-'"$OUTPUT_SUFFIX"'.jsonl#' \
        -e '/^[[:space:]]*#/!s#(^|[^-[:alnum:]_])parsing-out/#\1parsing-out-'"$OUTPUT_SUFFIX"'/#g' \
        "$1" > "$2"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -o|--output-suffix)
            OUTPUT_SUFFIX=$2
            shift 2
            ;;
        --in-place)
            IN_PLACE=1
            shift
            ;;
        -j|--jobs)
            JOBS=$2
            shift 2
            ;;
        -f|--filter)
            FILTER=$2
            shift 2
            ;;
        -r|--leaf-root)
            root=${2%/}
            [[ "$root" = /* ]] || root="$REPO_ROOT/$root"
            LEAF_ROOT=$root
            shift 2
            ;;
        -s|--skip-existing)
            SKIP_EXISTING=1
            shift
            ;;
        -n|--dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -n "$OUTPUT_SUFFIX" && "$IN_PLACE" == 1 ]]; then
    echo "-o/--output-suffix and --in-place are mutually exclusive" >&2
    exit 1
fi

if [[ -z "$OUTPUT_SUFFIX" && "$IN_PLACE" != 1 ]]; then
    echo "Refusing to run: the Global MMLU scored .jsonl files and parsing-out/ logs on" >&2
    echo "disk predate the improved answer parser and have not been rescored yet." >&2
    echo "Pass -o/--output-suffix SUFFIX to write rescored output to new, suffixed paths," >&2
    echo "or --in-place to explicitly overwrite the existing results." >&2
    exit 1
fi

if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || ((JOBS < 1)); then
    echo "-j/--jobs must be a positive integer, got: $JOBS" >&2
    exit 1
fi

if [[ ! -d "$LEAF_ROOT" ]]; then
    echo "--leaf-root is not a directory: $LEAF_ROOT" >&2
    exit 1
fi

PARSING_OUT_ROOT="parsing-out"
[[ -n "$OUTPUT_SUFFIX" ]] && PARSING_OUT_ROOT="parsing-out-$OUTPUT_SUFFIX"

# Per-root log dir, so a run over another root cannot overwrite another root's logs.
LOG_DIR="$REPO_ROOT/$PARSING_OUT_ROOT/launch-logs/$(basename "$LEAF_ROOT")"

mapfile -t ALL_SCRIPTS < <(find "$LEAF_ROOT" -type d -name 'global-piqa-nonparallel*' -prune -o -type f -name '*.sh' -print | sort)

if ((${#ALL_SCRIPTS[@]} == 0)); then
    echo "No Global MMLU compute-metrics scripts found under $LEAF_ROOT" >&2
    exit 1
fi

SCRIPTS=()
for script in "${ALL_SCRIPTS[@]}"; do
    rel=${script#"$REPO_ROOT"/}
    if [[ -z "$FILTER" || "$rel" == *"$FILTER"* ]]; then
        SCRIPTS+=("$script")
    fi
done

if ((${#SCRIPTS[@]} == 0)); then
    echo "No scripts matched filter: $FILTER" >&2
    exit 1
fi

# Rewritten (suffixed) copy of each entry in SCRIPTS, same index, executed in its
# place. In --in-place mode this is just SCRIPTS itself -- nothing is rewritten.
REWRITE_DIR=""
EFFECTIVE=()
if ((IN_PLACE == 1)); then
    EFFECTIVE=("${SCRIPTS[@]}")
else
    REWRITE_DIR=$(mktemp -d)
    for script in "${SCRIPTS[@]}"; do
        rel=${script#"$LEAF_ROOT"/}
        flat=$(echo "$rel" | tr '/' '-')
        rewritten="$REWRITE_DIR/$flat"
        rewrite_leaf "$script" "$rewritten"
        EFFECTIVE+=("$rewritten")
    done
fi

cleanup() {
    [[ -n "$REWRITE_DIR" ]] && rm -rf "$REWRITE_DIR"
    [[ -n "${STATUS_DIR:-}" ]] && rm -rf "$STATUS_DIR"
}
trap cleanup EXIT

SKIPPED=()
if ((SKIP_EXISTING == 1)); then
    TO_RUN_SCRIPTS=()
    TO_RUN_EFFECTIVE=()
    for i in "${!SCRIPTS[@]}"; do
        rel=${SCRIPTS[$i]#"$LEAF_ROOT"/}
        out=$(leaf_output_path "${EFFECTIVE[$i]}")
        if [[ -z "$out" ]]; then
            echo "Warning: no --output found in $rel; running it" >&2
            TO_RUN_SCRIPTS+=("${SCRIPTS[$i]}")
            TO_RUN_EFFECTIVE+=("${EFFECTIVE[$i]}")
        elif [[ -s "$out" ]]; then
            SKIPPED+=("$rel")
        else
            TO_RUN_SCRIPTS+=("${SCRIPTS[$i]}")
            TO_RUN_EFFECTIVE+=("${EFFECTIVE[$i]}")
        fi
    done
    SCRIPTS=("${TO_RUN_SCRIPTS[@]}")
    EFFECTIVE=("${TO_RUN_EFFECTIVE[@]}")

    if ((${#SCRIPTS[@]} == 0)); then
        echo "All ${#SKIPPED[@]} script(s) already have non-empty outputs; nothing to do."
        exit 0
    fi
fi

if ((DRY_RUN == 1)); then
    if ((SKIP_EXISTING == 1)); then
        echo "DRY RUN: would run ${#SCRIPTS[@]} script(s) with -j $JOBS (skipping ${#SKIPPED[@]} with existing outputs)"
    else
        echo "DRY RUN: would run ${#SCRIPTS[@]} script(s) with -j $JOBS"
    fi
    for i in "${!SCRIPTS[@]}"; do
        script=${SCRIPTS[$i]}
        echo "  ${script#"$REPO_ROOT"/}"
        if ((IN_PLACE != 1)); then
            out=$(leaf_output_path "${EFFECTIVE[$i]}")
            [[ -n "$out" ]] && echo "      --output $out"
            while IFS= read -r log; do
                [[ -n "$log" ]] && echo "      log      $log"
            done < <(leaf_log_paths "${EFFECTIVE[$i]}")
        fi
    done
    if ((${#SKIPPED[@]} > 0)); then
        echo "Skipping (output exists):"
        for rel in "${SKIPPED[@]}"; do
            echo "  $rel"
        done
    fi
    exit 0
fi

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"

# Pre-create the <parsing-out root>/<category>/<lang> output dirs the leaf scripts
# redirect into, so their `>` redirection can't fail on a missing dir. Derived two
# ways: from the leaf's own directory (covers the common case, including the 9 leaves
# with no redirect at all) and from its actual redirect target as found in the
# rewritten script (covers the rare leaf whose --language/redirect names a different
# language than its own directory, e.g. a leaf misfiled under the wrong language dir --
# a pre-existing mismatch in the checked-in leaves that this only guards against, not
# fixes).
for i in "${!SCRIPTS[@]}"; do
    rel=${SCRIPTS[$i]#"$LEAF_ROOT"/}
    category=${rel%%/*}
    rest=${rel#*/}
    lang=${rest%%/*}
    mkdir -p "$REPO_ROOT/$PARSING_OUT_ROOT/$category/$lang"

    while IFS= read -r log; do
        [[ -n "$log" ]] || continue
        [[ "$log" = /* ]] || log="$REPO_ROOT/$log"
        mkdir -p "$(dirname "$log")"
    done < <(leaf_log_paths "${EFFECTIVE[$i]}")
done

STATUS_DIR=$(mktemp -d)

total=${#SCRIPTS[@]}
running=0
declare -A PID_TO_INDEX=()

run_one() {
    local idx=$1 script=$2 rel=$3
    local category rest lang log_name
    category=${rel%%/*}
    rest=${rel#*/}
    lang=${rest%%/*}
    log_name=$(echo "$rel" | tr '/' '-')
    local log_file="$LOG_DIR/${log_name%.sh}.log"

    if bash "$script" >"$log_file" 2>&1; then
        echo "ok" >"$STATUS_DIR/$idx.status"
    else
        echo "fail" >"$STATUS_DIR/$idx.status"
    fi
    echo "$log_file" >"$STATUS_DIR/$idx.log"
    echo "$rel" >"$STATUS_DIR/$idx.rel"
}

echo "Running $total Global MMLU compute-metrics script(s) with -j $JOBS"

for i in "${!SCRIPTS[@]}"; do
    script=${SCRIPTS[$i]}
    effective=${EFFECTIVE[$i]}
    rel=${script#"$LEAF_ROOT"/}
    printf '[%d/%d] %s\n' "$((i + 1))" "$total" "$rel"

    run_one "$i" "$effective" "$rel" &
    PID_TO_INDEX[$!]=$i
    ((running++))

    if ((running >= JOBS)); then
        wait -n
        ((running--))
    fi
done

wait

succeeded=0
failed=0
failed_list=()

for i in "${!SCRIPTS[@]}"; do
    status_file="$STATUS_DIR/$i.status"
    log_file=$(cat "$STATUS_DIR/$i.log" 2>/dev/null || echo "unknown")
    rel=$(cat "$STATUS_DIR/$i.rel" 2>/dev/null || echo "unknown")
    if [[ -f "$status_file" && "$(cat "$status_file")" == "ok" ]]; then
        ((succeeded++))
    else
        ((failed++))
        failed_list+=("$rel -> $log_file")
    fi
done

echo
if ((${#SKIPPED[@]} > 0)); then
    echo "Done: $succeeded succeeded, $failed failed (of $total); ${#SKIPPED[@]} skipped (output exists)"
else
    echo "Done: $succeeded succeeded, $failed failed (of $total)"
fi

if ((failed > 0)); then
    echo "Failed scripts:"
    for entry in "${failed_list[@]}"; do
        echo "  $entry"
    done
    exit 1
fi

exit 0
