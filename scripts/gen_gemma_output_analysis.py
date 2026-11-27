# gen_gemma_output_analysis.py
#
# Generates the "gemma-teacher" output-analysis tree: instance-lid / csw-acc /
# csw-fluency judge leaves, word-lid leaves and prep-lmer leaves for the Swahili
# Qwen3-8B cells fine-tuned on Gemma-4 demonstrations (langbridge, native-bridge,
# strategic-csw, synthetic-csw), across the three eval sets Global MMLU,
# Global PIQA nonparallel and Global PIQA nonparallel translated-instructions.
#
#   shell/output-analysis/gemma-teacher/<dataset>/instance-lid/sw/qwen3-8b.{sh,txt}
#   shell/output-analysis/gemma-teacher/<dataset>/csw-acc/sw/qwen3-8b.{sh,txt}
#   shell/output-analysis/gemma-teacher/<dataset>/csw-fluency/sw/qwen3-8b.{sh,txt}
#   shell/output-analysis/gemma-teacher/<dataset>/word-lid/sw/qwen3-8b/<cond>.sh
#   shell/output-analysis/gemma-teacher/<dataset>/prep-lmer/qwen3-8b/<cond>.sh
#
# These are built from a template, not derived from the v13 Qwen-teacher leaves
# (unlike scripts/gen_translated_instruction_launchers.py): the Gemma paths
# differ from the v13 ones in too many ways at once (v14, a "gemma" infix, an
# extra google/gemma-4-26B-A4B-it/ path segment, and only 4 conditions with no
# baseline/mt/pp) for a regex transform of the old scripts to be the smaller or
# safer option.
#
# Every judge scratch directory (LID_DIR/ACC_DIR/FLUENCY_DIR) lives under
# ${CSR_WORK2}/output-analysis/gemma-teacher/, never under the v13
# ${CSR_WORK}/.../instance-lid|csw-acc|csw-fluency/ paths. Every write-back file
# (csw-ids*/csw-outputs*/accuracy-outputs*/fluency-outputs*/word-lid*) lands
# beside its Gemma-scored file, under .../google/gemma-4-26B-A4B-it/..., never
# beside the v13 file in .../sw/Qwen/Qwen3-8B/ directly -- so nothing this tree
# writes can collide with a v13 artifact.
#
# Usage:
#   python scripts/gen_gemma_output_analysis.py --write   # (re)generate the tree
#   python scripts/gen_gemma_output_analysis.py --check   # exit 1 if it has drifted
import argparse
import os
import stat
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREE_ROOT = "shell/output-analysis/gemma-teacher"

# A stub added by hand alongside the rest of this tree (commit 1cbae5c8) that was
# never actually specific to Gemma: it read the v13 manifest and wrote into the
# v13 LID_DIR, so submitting it would have overwritten v13 instance-lid results.
# Removed in favor of the tree this generator produces.
_STALE_STUB = "shell/output-analysis/gemma-teacher/lid/qwen3-8b-global-piqa-nonparallel.sh"

REASONING_BEHAVIOR = "${CSR_WORK}/reasoning-behavior"
SCRATCH_ROOT = "${CSR_WORK2}/output-analysis/gemma-teacher"

# (folder name under sft_data/<cond>/, human-readable condition label for prep-lmer)
CONDITIONS = [
    ("langbridge", "Fine-tune for reasoning in English"),
    ("native-bridge", "Fine-tune to perform native-language reasoning"),
    ("strategic-csw", "Fine-tune to perform strategically code-switched reasoning"),
    ("synthetic-csw", "Fine-tune to perform synthetically code-switched reasoning"),
]

# (dataset key, filename suffix, --piqa postprocess flag, short id for job names)
DATASETS = [
    ("global-mmlu", "", False, "mmlu"),
    ("global-piqa-nonparallel", "-global-piqa-nonparallel", True, "piqa"),
    ("global-piqa-nonparallel-translated-instructions",
     "-global-piqa-nonparallel-translated-instructions", True, "piqa-ti"),
]

_JUDGE_FLAGS = """\
        --model Qwen/Qwen3.5-27B \\
        --generator Qwen/Qwen3-8B \\
        --output_dir "{dir_var}" \\
        --max_tokens 4096 \\
        --temperature 0.7 \\
        --top_p 0.8 \\
        --top_k 20 \\
        --min_p 0.0 \\
        --presence_penalty 1.5 \\
        --repetition_penalty 1.0 \\
        --task {task}"""

_HEADER = """#!/bin/bash
#SBATCH --job-name=gemma-{job}-{short}        # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2

start_time=$(date +%s)

source "${{CONDA_SH}}"
conda activate qwen35 || {{ echo "FATAL: qwen35 env missing on $(hostname)"; exit 1; }}

# Fail in ~5s with a clear message instead of ~1min into vLLM startup with a bare
# KeyError -- see A6000-VARIANTS.md and job 60272, which hit exactly this on a node
# whose qwen35 env had a transformers too old to recognize Qwen3.5-27B.
python -c "from transformers import AutoConfig; AutoConfig.for_model('qwen3_5')" \\
    || {{ echo "FATAL: transformers on $(hostname) does not recognize model type qwen3_5 (needed for the Qwen/Qwen3.5-27B judge)"; exit 1; }}

export HF_HOME=${{HF_HOME}}
export HF_DATASETS_CACHE=${{HF_HOME}}
export HF_HUB_CACHE=${{HF_HOME}}
export VLLM_CACHE_ROOT=${{HF_HOME}}
"""


def _cond_dir(cond):
    return f"{REASONING_BEHAVIOR}/sft_data/{cond}/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B"


def _gemma_file(cond, suffix):
    return f"{_cond_dir(cond)}/{cond}-sw-Qwen3-8B-gemma-test-v14{suffix}.jsonl"


def _scratch_dir(stage, ds):
    return f"{SCRATCH_ROOT}/{stage}/{ds}/sw/Qwen/Qwen3-8B"


def instance_lid_manifest(suffix):
    return "".join(f"{_gemma_file(cond, suffix)}\n" for cond, _ in CONDITIONS)


def instance_lid_script(ds, suffix, piqa, short):
    lid_dir = _scratch_dir("instance-lid", ds)
    manifest = f"{TREE_ROOT}/{ds}/instance-lid/sw/qwen3-8b.txt"
    piqa_flag = " \\\n    --piqa" if piqa else ""

    body = _HEADER.format(job="lid", short=short)
    body += f"""
MANIFEST={manifest}
LID_DIR={lid_dir}

if [ -s "$LID_DIR/lid-outputs.jsonl" ]; then
    echo "SKIP: reusing existing $LID_DIR/lid-outputs.jsonl (the judge is stochastic at T=0.7, so a finished run is never overwritten -- remove it by hand to redo)"
else
    # Fail fast if any of the compute-metrics-gemma outputs this manifest lists
    # haven't been produced yet (run the matching
    # shell/compute-metrics-gemma/{ds}/*/sw/qwen3-8b.sh first).
    missing=0
    while IFS= read -r p; do
        [ -z "$p" ] && continue
        if [ ! -s "$p" ]; then
            echo "Missing input: $p"
            missing=1
        fi
    done < "$MANIFEST"
    if [ "$missing" -ne 0 ]; then
        echo "Aborting: one or more inputs listed in $MANIFEST are missing."
        exit 1
    fi

    mkdir -p "$LID_DIR"

    python scripts/concat_input_jsonl.py "$MANIFEST" \\
        --output "$LID_DIR/inputs.jsonl"

    python scripts/lid.py \\
        "$LID_DIR/inputs.jsonl" \\
{_JUDGE_FLAGS.format(dir_var="$LID_DIR", task="lid")}
fi

python scripts/postprocess_lid.py \\
    "$LID_DIR/lid-outputs.jsonl" \\
    "$LID_DIR/lid-outputs-post.jsonl"{piqa_flag}
"""
    for cond, _ in CONDITIONS:
        gemma_file = _gemma_file(cond, suffix)
        basename = os.path.basename(gemma_file)
        cond_dir = _cond_dir(cond)
        body += f"""
# --- {cond} ---
grep -F '"source_file": "{basename}"' "$LID_DIR/lid-outputs-post.jsonl" \\
    > "$LID_DIR/lid-outputs-post-{cond}.jsonl"

python scripts/count_csw.py \\
    "$LID_DIR/lid-outputs-post-{cond}.jsonl" \\
    "{cond_dir}/csw-ids{suffix}.jsonl"

python scripts/gather_csw.py \\
    "{cond_dir}/csw-ids{suffix}.jsonl" \\
    "{gemma_file}" \\
    "{cond_dir}/csw-outputs{suffix}.jsonl"
"""
    body += """
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
"""
    return body


def _csw_judge_manifest(suffix):
    return "".join(f"{_cond_dir(cond)}/csw-outputs{suffix}.jsonl\n" for cond, _ in CONDITIONS)


def _csw_judge_script(ds, suffix, task, short):
    stage = {"accuracy": "csw-acc", "fluency": "csw-fluency"}[task]
    var = {"accuracy": "ACC_DIR", "fluency": "FLUENCY_DIR"}[task]
    out_file = {"accuracy": "accuracy-outputs.jsonl", "fluency": "fluency-outputs.jsonl"}[task]
    out_prefix = {"accuracy": "accuracy-outputs", "fluency": "fluency-outputs"}[task]
    job = {"accuracy": "acc", "fluency": "flu"}[task]
    scratch_dir = _scratch_dir(stage, ds)
    manifest = f"{TREE_ROOT}/{ds}/{stage}/sw/qwen3-8b.txt"

    body = _HEADER.format(job=job, short=short)
    body += f"""
MANIFEST={manifest}
{var}={scratch_dir}

if [ -s "${var}/{out_file}" ]; then
    echo "SKIP: reusing existing ${var}/{out_file} (the judge is stochastic at T=0.7, so a finished run is never overwritten -- remove it by hand to redo)"
else
    # Fail fast if the matching instance-lid leaf hasn't produced its
    # csw-outputs{suffix}.jsonl files yet (run
    # shell/output-analysis/gemma-teacher/{ds}/instance-lid/sw/qwen3-8b.sh first).
    missing=0
    while IFS= read -r p; do
        [ -z "$p" ] && continue
        if [ ! -s "$p" ]; then
            echo "Missing input: $p"
            missing=1
        fi
    done < "$MANIFEST"
    if [ "$missing" -ne 0 ]; then
        echo "Aborting: one or more inputs listed in $MANIFEST are missing."
        exit 1
    fi

    mkdir -p "${var}"

    # --full-path keeps the conditions distinguishable: all 4 inputs share the
    # basename csw-outputs{suffix}.jsonl.
    python scripts/concat_input_jsonl.py "$MANIFEST" \\
        --output "${var}/inputs.jsonl" \\
        --full-path

    python scripts/lid.py \\
        "${var}/inputs.jsonl" \\
{_JUDGE_FLAGS.format(dir_var="$" + var, task=task)}
fi
"""
    for cond, _ in CONDITIONS:
        cond_dir = _cond_dir(cond)
        csw_outputs = f"{cond_dir}/csw-outputs{suffix}.jsonl"
        body += f"""
# --- {cond} ---
grep -F '"source_file": "{csw_outputs}"' \\
    "${var}/{out_file}" \\
    > "${var}/{out_prefix}-{cond}.jsonl"

python scripts/gather_csw.py \\
    "{cond_dir}/csw-ids{suffix}.jsonl" \\
    "${var}/{out_prefix}-{cond}.jsonl" \\
    "{cond_dir}/{out_prefix}{suffix}.jsonl"
"""
    body += """
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
"""
    return body


def word_lid_script(cond, suffix):
    cond_dir = _cond_dir(cond)
    return f"""python scripts/get_word_lid.py \\
    {_gemma_file(cond, suffix)} \\
    {cond_dir}/word-lid{suffix}.jsonl \\
    --language sw
"""


def prep_lmer_script(cond, label, ds, suffix):
    cond_dir = _cond_dir(cond)
    gemma_file = _gemma_file(cond, suffix)
    out_name = os.path.basename(gemma_file).replace(".jsonl", "-post.jsonl")
    return f"""python scripts/prep_lmer_data.py \\
    {gemma_file} \\
    postprocessed-results-gemma/{ds}/{out_name} \\
    --model Qwen/Qwen3-8B \\
    --condition "{label} (Gemma demonstrations)" \\
    --language sw \\
    --supported \\
    --word_lid {cond_dir}/word-lid{suffix}.jsonl \\
    --mt 59.13 \\
    --accuracy_ratings {cond_dir}/accuracy-outputs{suffix}.jsonl \\
    --fluency_ratings {cond_dir}/fluency-outputs{suffix}.jsonl
"""


def expected_files():
    """{repo-relative path: (content, executable)} for every leaf this generator writes."""
    out = {}
    for ds, suffix, piqa, short in DATASETS:
        out[f"{TREE_ROOT}/{ds}/instance-lid/sw/qwen3-8b.sh"] = (instance_lid_script(ds, suffix, piqa, short), True)
        out[f"{TREE_ROOT}/{ds}/instance-lid/sw/qwen3-8b.txt"] = (instance_lid_manifest(suffix), False)
        for task in ("accuracy", "fluency"):
            stage = {"accuracy": "csw-acc", "fluency": "csw-fluency"}[task]
            out[f"{TREE_ROOT}/{ds}/{stage}/sw/qwen3-8b.sh"] = (_csw_judge_script(ds, suffix, task, short), True)
            out[f"{TREE_ROOT}/{ds}/{stage}/sw/qwen3-8b.txt"] = (_csw_judge_manifest(suffix), False)
        for cond, label in CONDITIONS:
            out[f"{TREE_ROOT}/{ds}/word-lid/sw/qwen3-8b/{cond}.sh"] = (word_lid_script(cond, suffix), True)
            out[f"{TREE_ROOT}/{ds}/prep-lmer/qwen3-8b/{cond}.sh"] = (prep_lmer_script(cond, label, ds, suffix), True)
    return out


def _existing():
    root = os.path.join(REPO_ROOT, TREE_ROOT)
    found = set()
    for d, _, files in os.walk(root):
        for f in files:
            found.add(os.path.relpath(os.path.join(d, f), REPO_ROOT))
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="(re)generate the tree")
    mode.add_argument("--check", action="store_true", help="exit 1 if the tree differs from what --write would produce")
    args = parser.parse_args(argv)

    expected = expected_files()
    stale = _existing() - set(expected)
    drift = []
    for rel, (content, executable) in sorted(expected.items()):
        path = os.path.join(REPO_ROOT, rel)
        current = open(path, encoding="utf8").read() if os.path.exists(path) else None
        if current == content:
            continue
        drift.append(rel)
        if args.write:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf8") as fh:
                fh.write(content)
            mode_bits = 0o755 if executable else 0o644
            os.chmod(path, mode_bits)

    if args.write:
        for rel in sorted(stale):
            os.remove(os.path.join(REPO_ROOT, rel))
        # clean up now-empty directories left behind (e.g. the old gemma-teacher/lid/)
        for d, dirs, files in os.walk(os.path.join(REPO_ROOT, TREE_ROOT), topdown=False):
            if not dirs and not files:
                os.rmdir(d)
        print(f"wrote {len(drift)} file(s), removed {len(stale)} stale; {len(expected)} leaves total")
        return 0

    for rel in drift + sorted(stale):
        print(f"DRIFT: {rel}", file=sys.stderr)
    print(f"{len(expected)} leaves expected; {len(drift)} differ, {len(stale)} stale")
    return 1 if drift or stale else 0


if __name__ == "__main__":
    sys.exit(main())
