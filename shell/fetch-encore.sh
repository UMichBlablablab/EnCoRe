#!/usr/bin/env bash
# Download the EnCoRe dataset release and link it into the paths this code reads.
#
#   bash shell/fetch-encore.sh                 # eval outputs + taxonomy/lmer + misc (what the regressions need)
#   bash shell/fetch-encore.sh --only sft      # SFT training sets (for LLaMA-Factory)
#   bash shell/fetch-encore.sh --only all      # the whole release (about 13 GB)
#   bash shell/fetch-encore.sh --link-only     # only (re)create the links for what is already downloaded
#
# Options:
#   --dir <path>    where the release lives (default: $ENCORE_DIR, else data-release/ in this repository)
#   --only <part>   analysis (default) | eval | taxonomy | sft | all
#   --repo <id>     Hugging Face dataset id (default: Blablablab/EnCoRe)
#   --root <path>   repository to link into (default: the parent of this script's directory)
#   --link-only     skip the download
# The download needs the huggingface_hub Python package ($PYTHON, default: python).
#
# Links are only created where nothing exists yet; an existing file or directory is never replaced.
# The SFT sets need no link: pass `dataset_dir=<dir>/sft/train` to llamafactory-cli (see README).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ENCORE_DIR:-}"
ONLY="analysis"
REPO="Blablablab/EnCoRe"
LINK_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dir) DIR="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --repo) REPO="$2"; shift 2 ;;
        --root) ROOT="$2"; shift 2 ;;
        --link-only) LINK_ONLY=1; shift ;;
        -h|--help) sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
DIR="${DIR:-$ROOT/data-release}"

if [ "$LINK_ONLY" -eq 0 ]; then
    case "$ONLY" in
        analysis) INCLUDE=("eval-outputs/*" "taxonomy/lmer/*" "misc/*" "README.md" "MANIFEST.sha256") ;;
        eval)     INCLUDE=("eval-outputs/*" "misc/*") ;;
        taxonomy) INCLUDE=("taxonomy/*") ;;
        sft)      INCLUDE=("sft/*" "eval-split/reasoning-eval/*") ;;
        all)      INCLUDE=() ;;
        *) echo "unknown --only value: $ONLY (analysis | eval | taxonomy | sft | all)" >&2; exit 2 ;;
    esac
    echo "Downloading $REPO (${ONLY}) to $DIR"
    # huggingface_hub's Python API rather than its command-line tool, whose name and options
    # differ between versions (huggingface-cli / hf).
    "${PYTHON:-python}" - "$REPO" "$DIR" ${INCLUDE[@]+"${INCLUDE[@]}"} <<'PY'
import sys
from huggingface_hub import snapshot_download

repo, dest, *patterns = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", local_dir=dest, allow_patterns=patterns or None)
PY
fi

if [ ! -d "$DIR" ]; then
    echo "release directory not found: $DIR" >&2
    exit 1
fi
DIR="$(cd "$DIR" && pwd)"

# link <path under the release> <path under the repository>
link() {
    local src="$DIR/$1" dst="$ROOT/$2"
    if [ ! -e "$src" ]; then
        echo "skip    $2 (not downloaded: $1)"
    elif [ -L "$dst" ] && [ "$(readlink "$dst")" = "$src" ]; then
        echo "ok      $2"
    elif [ -e "$dst" ] || [ -L "$dst" ]; then
        echo "exists  $2 (left as it is)"
    else
        mkdir -p "$(dirname "$dst")"
        ln -s "$src" "$dst"
        echo "linked  $2 -> $src"
    fi
}

for d in \
    postprocessed-results-test-recoded-v2 \
    postprocessed-results-test-full \
    postprocessed-results-gemma-recoded-v2 \
    postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2 \
    postprocessed-results-global-piqa-nonparallel-translated-instructions-full \
    postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2
do
    link "eval-outputs/$d" "$d"
done
link taxonomy/lmer taxonomy-lmer
link taxonomy/fluency data/fluency_output
link taxonomy/annotations data/annotations
link misc/nllb_eval.csv data/nllb_eval.csv
link misc/seamless_eval.csv data/seamless_eval.csv
