#!/bin/bash
# Run every Global PIQA Nonparallel compute-metrics leaf script under
# shell/compute-metrics/global-piqa-nonparallel/**/*.sh.
#
# These are plain CPU jobs (scripts/compute_metrics.py does not touch a GPU),
# so they run here as bounded-parallelism background processes instead of
# going through Slurm.
#
# Usage:
#   shell/run-compute-metrics-global-piqa-nonparallel.sh [-j N] [-f PATTERN] [-r DIR] [-s] [-n] [-h]
#
#   -j, --jobs N       Max concurrent scripts (default: 8; 1 = sequential)
#   -f, --filter PAT   Only run scripts whose repo-relative path matches PAT
#                       (substring match, e.g. -f baseline or -f 'mt/hi')
#   -r, --leaf-root DIR Run the leaves under DIR instead of
#                       shell/compute-metrics/global-piqa-nonparallel (relative paths are
#                       resolved against the repo root), e.g.
#                       shell/compute-metrics/global-piqa-nonparallel-translated-instructions.
#                       Runner logs go to parsing-out/launch-logs/<basename of DIR>.
#   -s, --skip-existing Skip scripts whose --output .jsonl already exists and is
#                       non-empty (i.e. only run what hasn't been computed yet)
#   -n, --dry-run       List the scripts that would run and exit
#   -h, --help          Show this help
#
# DRY_RUN=1 in the environment is equivalent to --dry-run.
# SKIP_EXISTING=1 in the environment is equivalent to --skip-existing.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
LEAF_ROOT="$REPO_ROOT/shell/compute-metrics/global-piqa-nonparallel"

JOBS=8
FILTER=""
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-0}

usage() {
    sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Echo the --output path a compute-metrics leaf script passes to
# scripts/compute_metrics.py, or nothing if it can't be determined.
leaf_output_path() {
    sed -n 's/^[[:space:]]*--output[[:space:]]\{1,\}\([^[:space:]\\]\{1,\}\).*/\1/p' "$1" | head -n 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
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

if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || ((JOBS < 1)); then
    echo "-j/--jobs must be a positive integer, got: $JOBS" >&2
    exit 1
fi

if [[ ! -d "$LEAF_ROOT" ]]; then
    echo "--leaf-root is not a directory: $LEAF_ROOT" >&2
    exit 1
fi

# Per-root log dir (same as before for the default root), so a run over another
# root cannot overwrite the default root's logs.
LOG_DIR="$REPO_ROOT/parsing-out/launch-logs/$(basename "$LEAF_ROOT")"

mapfile -t ALL_SCRIPTS < <(find "$LEAF_ROOT" -type f -name '*.sh' | sort)

if ((${#ALL_SCRIPTS[@]} == 0)); then
    echo "No Global PIQA Nonparallel compute-metrics scripts found under $LEAF_ROOT" >&2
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

SKIPPED=()
if ((SKIP_EXISTING == 1)); then
    TO_RUN=()
    for script in "${SCRIPTS[@]}"; do
        rel=${script#"$LEAF_ROOT"/}
        out=$(leaf_output_path "$script")
        if [[ -z "$out" ]]; then
            echo "Warning: no --output found in $rel; running it" >&2
            TO_RUN+=("$script")
        elif [[ -s "$out" ]]; then
            SKIPPED+=("$rel")
        else
            TO_RUN+=("$script")
        fi
    done
    SCRIPTS=("${TO_RUN[@]}")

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
    for script in "${SCRIPTS[@]}"; do
        echo "  ${script#"$REPO_ROOT"/}"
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

# Pre-create the parsing-out/<category>/<lang> output dirs the leaf scripts
# redirect into, so their `>` redirection can't fail on a missing dir.
for script in "${SCRIPTS[@]}"; do
    rel=${script#"$LEAF_ROOT"/}
    category=${rel%%/*}
    rest=${rel#*/}
    lang=${rest%%/*}
    mkdir -p "$REPO_ROOT/parsing-out/$category/$lang"
done

STATUS_DIR=$(mktemp -d)
trap 'rm -rf "$STATUS_DIR"' EXIT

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

echo "Running $total Global PIQA Nonparallel compute-metrics script(s) with -j $JOBS"

for i in "${!SCRIPTS[@]}"; do
    script=${SCRIPTS[$i]}
    rel=${script#"$LEAF_ROOT"/}
    printf '[%d/%d] %s\n' "$((i + 1))" "$total" "$rel"

    run_one "$i" "$script" "$rel" &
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
