#!/bin/bash
# Rerun postprocessing (and everything downstream of it) for every Global PIQA
# Nonparallel instance-lid leaf script under
# shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid/**/*.sh, without
# redoing the GPU stage (scripts/concat_input_jsonl.py + scripts/lid.py).
#
# Each leaf checks SKIP_LID and, when it is set to 1, skips straight to
# scripts/postprocess_lid.py using the existing lid-outputs.jsonl, then reruns
# the CPU-only count_csw.py/gather_csw.py steps for all 7 interventions. This
# script runs every matched leaf locally and serially with SKIP_LID=1 -- no
# GPU, no sbatch queue.
#
# Usage:
#   shell/rerun-instance-lid-postprocess-global-piqa-nonparallel.sh [-f PATTERN] [-r DIR] [-n] [-h]
#
#   -f, --filter PAT   Only run scripts whose repo-relative path matches PAT
#                       (substring match, e.g. -f am or -f 'hi/qwen3-8b')
#   -r, --leaf-root DIR Run the leaves under DIR instead of
#                       shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid
#                       (relative paths are resolved against the repo root), e.g.
#                       shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid.
#   -n, --dry-run       List the scripts that would be run and exit
#   -h, --help          Show this help
#
# DRY_RUN=1 in the environment is equivalent to --dry-run.
#
# Every leaf's outputs already exist from a prior run and are meant to be
# overwritten here, so there is no --skip-existing option.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
LEAF_ROOT="$REPO_ROOT/shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid"

FILTER=""
DRY_RUN=${DRY_RUN:-0}

usage() {
    awk 'NR==1{next} /^#/{print; next} {exit}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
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

if [[ ! -d "$LEAF_ROOT" ]]; then
    echo "--leaf-root is not a directory: $LEAF_ROOT" >&2
    exit 1
fi

mapfile -t ALL_SCRIPTS < <(find "$LEAF_ROOT" -type f -name '*.sh' | sort)

if ((${#ALL_SCRIPTS[@]} == 0)); then
    echo "No Global PIQA Nonparallel instance-lid scripts found under $LEAF_ROOT" >&2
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

if ((DRY_RUN == 1)); then
    echo "DRY RUN: would run ${#SCRIPTS[@]} script(s) locally with SKIP_LID=1"
    for script in "${SCRIPTS[@]}"; do
        echo "  ${script#"$REPO_ROOT"/}"
    done
    exit 0
fi

cd "$REPO_ROOT"

total=${#SCRIPTS[@]}
succeeded=0
failed=0
failed_list=()

echo "Running $total Global PIQA Nonparallel instance-lid postprocess rerun(s) locally (SKIP_LID=1)"

for i in "${!SCRIPTS[@]}"; do
    script=${SCRIPTS[$i]}
    rel=${script#"$REPO_ROOT"/}
    printf '[%d/%d] %s\n' "$((i + 1))" "$total" "$rel"

    if SKIP_LID=1 bash "$script"; then
        ((succeeded++))
    else
        echo "  failed: $rel" >&2
        failed_list+=("$rel")
        ((failed++))
    fi
done

echo
echo "Done: $succeeded succeeded, $failed failed (of $total)"

if ((failed > 0)); then
    echo "Scripts that failed:"
    for entry in "${failed_list[@]}"; do
        echo "  $entry"
    done
    exit 1
fi

exit 0
