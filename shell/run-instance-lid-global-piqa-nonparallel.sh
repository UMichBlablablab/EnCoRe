#!/bin/bash
# Submit every Global PIQA Nonparallel instance-lid leaf script under
# shell/output-analysis/global-piqa-nonparallel/instance-lid/**/*.sh.
#
# Each leaf runs scripts/lid.py under vLLM and needs a GPU, so unlike the
# compute-metrics launcher this submits via sbatch instead of running the
# scripts locally.
#
# Usage:
#   shell/run-instance-lid-global-piqa-nonparallel.sh [-f PATTERN] [-r DIR] [-s] [-n] [-h]
#
#   -f, --filter PAT   Only submit scripts whose repo-relative path matches PAT
#                       (substring match, e.g. -f am or -f 'hi/qwen3-8b')
#   -r, --leaf-root DIR Submit the leaves under DIR instead of
#                       shell/output-analysis/global-piqa-nonparallel/instance-lid
#                       (relative paths are resolved against the repo root), e.g.
#                       shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid.
#   -s, --skip-existing Skip leaves whose 7 csw-outputs-global-piqa-nonparallel.jsonl
#                       files all exist and are non-empty (i.e. already finished)
#   -n, --dry-run       List the scripts that would be submitted and exit
#   -h, --help          Show this help
#
# DRY_RUN=1 in the environment is equivalent to --dry-run.
# SKIP_EXISTING=1 in the environment is equivalent to --skip-existing.
#
# Each leaf script checks its own inputs and exits 1 if the matching
# shell/compute-metrics/global-piqa-nonparallel/*/<lang>/<model>.sh scripts
# haven't been run yet (their outputs feed the manifest here) -- as of this
# writing, 38 of 150 are still missing, so several jobs are expected to fail
# fast until those are backfilled.
#
# A leaf only writes its 7 csw-outputs-*.jsonl files once it finishes, so a
# leaf that is still running looks incomplete. Use -s only when no instance-lid
# jobs are pending or running, or you may submit duplicates.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
LEAF_ROOT="$REPO_ROOT/shell/output-analysis/global-piqa-nonparallel/instance-lid"

FILTER=""
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-0}

usage() {
    awk 'NR==1{next} /^#/{print; next} {exit}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Echo the final gather_csw.py output paths a leaf writes -- one per
# condition, the last artifacts the leaf produces. The suffix is left open so this
# also matches the translated-instructions variant's csw-outputs-*-translated-instructions.jsonl.
leaf_final_outputs() {
    sed -n 's/^[[:space:]]*"\(\/[^"]*csw-outputs-global-piqa-nonparallel[^"]*\.jsonl\)".*/\1/p' "$1"
}

# True when every final output the leaf writes exists and is non-empty. Leaves
# don't `set -e`, so a leaf that died partway still has its earlier artifacts.
leaf_is_complete() {
    local out found=0
    while IFS= read -r out; do
        [[ -n "$out" ]] || continue
        found=1
        [[ -s "$out" ]] || return 1
    done < <(leaf_final_outputs "$1")
    ((found > 0))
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

SKIPPED=()
if ((SKIP_EXISTING == 1)); then
    TO_RUN=()
    for script in "${SCRIPTS[@]}"; do
        rel=${script#"$REPO_ROOT"/}
        if ! leaf_final_outputs "$script" | grep -q .; then
            echo "Warning: no csw-outputs paths found in $rel; submitting it" >&2
            TO_RUN+=("$script")
        elif leaf_is_complete "$script"; then
            SKIPPED+=("$rel")
        else
            TO_RUN+=("$script")
        fi
    done
    SCRIPTS=("${TO_RUN[@]}")

    if ((${#SCRIPTS[@]} == 0)); then
        echo "All ${#SKIPPED[@]} leaf/leaves already have complete outputs; nothing to submit."
        exit 0
    fi
fi

if ((DRY_RUN == 1)); then
    if ((SKIP_EXISTING == 1)); then
        echo "DRY RUN: would submit ${#SCRIPTS[@]} script(s) via sbatch (skipping ${#SKIPPED[@]} already complete)"
    else
        echo "DRY RUN: would submit ${#SCRIPTS[@]} script(s) via sbatch"
    fi
    for script in "${SCRIPTS[@]}"; do
        echo "  ${script#"$REPO_ROOT"/}"
    done
    if ((${#SKIPPED[@]} > 0)); then
        echo "Skipping (already complete):"
        for rel in "${SKIPPED[@]}"; do
            echo "  $rel"
        done
    fi
    exit 0
fi

mkdir -p "$REPO_ROOT/slurm-out"
cd "$REPO_ROOT"

if ((SKIP_EXISTING == 1)); then
    queued=$(squeue -u "$USER" -h -o '%j' 2>/dev/null | grep -c -- '-lid-')
    if ((queued > 0)); then
        echo "Warning: $queued LID job(s) already queued/running for $USER. A leaf's" >&2
        echo "         outputs don't all exist until it finishes, so -s may submit" >&2
        echo "         a duplicate." >&2
    fi
fi

total=${#SCRIPTS[@]}
submitted=0
failed=0
failed_list=()

echo "Submitting $total Global PIQA Nonparallel instance-lid script(s) via sbatch"

for i in "${!SCRIPTS[@]}"; do
    script=${SCRIPTS[$i]}
    rel=${script#"$REPO_ROOT"/}
    printf '[%d/%d] %s\n' "$((i + 1))" "$total" "$rel"

    if job_id=$(sbatch --parsable "$script" 2>&1); then
        echo "  submitted as job $job_id"
        ((submitted++))
    else
        echo "  sbatch failed: $job_id" >&2
        failed_list+=("$rel -> $job_id")
        ((failed++))
    fi
done

echo
if ((${#SKIPPED[@]} > 0)); then
    echo "Done: $submitted submitted, $failed failed to submit (of $total); ${#SKIPPED[@]} skipped (already complete)"
else
    echo "Done: $submitted submitted, $failed failed to submit (of $total)"
fi

if ((failed > 0)); then
    echo "Scripts that failed to submit:"
    for entry in "${failed_list[@]}"; do
        echo "  $entry"
    done
    exit 1
fi

exit 0
