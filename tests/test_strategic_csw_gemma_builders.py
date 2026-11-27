# test_strategic_csw_gemma_builders.py
#
# Tests for shell/build-datasets/strategic-csw/sw/{qwen3-8b,llama,phi4}-gemma.sh: the
# Gemma-4 (google/gemma-4-26B-A4B-it) Swahili variants of the strategic-csw builders.
#
# strategic-csw/sw/llama-gemma.sh was first committed as a verbatim copy of llama.sh (Qwen teacher
# paths, v9/v12 output), so these tests pin that each builder really reads the Gemma LID and
# demonstrations and writes to the Gemma v14 tree, and otherwise matches its Qwen-era sibling.
# Like tests/test_improve_mt_a6000_launchers.py they parse the script text rather than running it.
import os
import re
import shlex

import pytest

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
BUILD = os.path.join(REPO_ROOT, "shell", "build-datasets")

SFT = "${CSR_WORK}/reasoning-behavior/sft_data"
GEMMA = "google/gemma-4-26B-A4B-it"
GEMMA_LID = f"{SFT}/langbridge/sw/{GEMMA}/Global-MMLU-LID/global-mmlu-lid.jsonl"
GEMMA_DEMOS = f"{SFT}/langbridge/sw/{GEMMA}/gmmlu-sw-verified.jsonl"

# script stem -> (student --model, figure stem)
STUDENTS = {
    "qwen3-8b": ("Qwen/Qwen3-8B", "qwen3-8b-gemma-v14"),
    "llama": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "llama-gemma-v14"),
    "phi4": ("microsoft/Phi-4-reasoning", "phi4-gemma-v14"),
}
FILTER_OVERRIDES = {"--lids", "--demonstrations", "--data_output_dir", "--max_output_tokens"}


def _path(stem, condition="strategic-csw", gemma=True):
    return os.path.join(BUILD, condition, "sw", f"{stem}-gemma.sh" if gemma else f"{stem}.sh")


def _read(path):
    with open(path) as f:
        return f.read()


def _commands(path):
    """Uncommented `python ...` commands in the script, as token lists (continuations joined)."""
    text = _read(path).replace("\\\n", " ")
    cmds = []
    for line in text.splitlines():
        if line.lstrip().startswith("python "):
            cmds.append(shlex.split(line))
    return cmds


def _command(path, script):
    matches = [c for c in _commands(path) if c[1] == script]
    assert matches, f"no `python {script}` in {path}"
    return matches[-1]  # the last uncommented invocation is the live one


def _flags(tokens):
    """{--flag: [values...]} for a token list. Positionals before the first flag are skipped."""
    out, cur = {}, None
    for tok in tokens[2:]:
        if tok.startswith("--"):
            cur = tok
            out[cur] = []
        elif cur is not None:
            out[cur].append(tok)
    return out


def _filter_flags(path):
    return _flags(_command(path, "scripts/filter_csw.py"))


def _one(flags, name):
    assert len(flags[name]) == 1, f"{name} should take exactly one value, got {flags[name]}"
    return flags[name][0]


@pytest.mark.parametrize("stem", STUDENTS)
def test_builder_exists(stem):
    assert os.path.isfile(_path(stem))


@pytest.mark.parametrize("stem", STUDENTS)
def test_no_qwen_teacher_paths_left_over(stem):
    # The stale-copy failure mode: a "-gemma" builder still reading the Qwen teacher's files.
    assert "Qwen3-Next-80B-A3B-Thinking" not in _read(_path(stem))


@pytest.mark.parametrize("stem", STUDENTS)
def test_reads_gemma_lid_and_demonstrations(stem):
    flags = _filter_flags(_path(stem))
    assert _one(flags, "--lids") == GEMMA_LID
    assert _one(flags, "--demonstrations") == GEMMA_DEMOS


@pytest.mark.parametrize("stem,model", [(s, m[0]) for s, m in STUDENTS.items()])
def test_writes_to_gemma_v14_tree_for_its_own_student(stem, model):
    flags = _filter_flags(_path(stem))
    assert _one(flags, "--model") == model
    assert _one(flags, "--data_output_dir") == f"{SFT}/strategic-csw/sw/{GEMMA}/{model}/v14"


@pytest.mark.parametrize("stem", STUDENTS)
def test_max_output_tokens_matches_native_bridge_gemma(stem):
    # Derived rather than hardcoded so the three conditions cannot drift apart at v14.
    ours = _one(_filter_flags(_path(stem)), "--max_output_tokens")
    theirs = _one(_flags(_command(_path(stem, "native-bridge"), "scripts/curate_native_bridge.py")),
                  "--max_output_tokens")
    assert ours == theirs


@pytest.mark.parametrize("stem", STUDENTS)
def test_refuses_to_overwrite_existing_output(stem):
    path = _path(stem)
    out_dir = _one(_filter_flags(path), "--data_output_dir")
    guard = re.search(r'^if \[ -e "([^"]+)" \]; then .*Refusing to overwrite.*exit 1; fi$',
                      _read(path), re.MULTILINE)
    assert guard, "missing refuse-if-exists guard"
    assert guard.group(1) == out_dir
    # ...and it must come before anything is run.
    assert _read(path).index("Refusing to overwrite") < _read(path).index("python ")


@pytest.mark.parametrize("stem", STUDENTS)
def test_other_filter_args_match_qwen_era_sibling(stem):
    # Pins --token_budget, --language, --exclude, --model to the established sw recipe.
    ours = {k: v for k, v in _filter_flags(_path(stem)).items() if k not in FILTER_OVERRIDES}
    sibling = {k: v for k, v in _filter_flags(_path(stem, gemma=False)).items()
               if k not in FILTER_OVERRIDES}
    assert ours == sibling


@pytest.mark.parametrize("stem,fig", [(s, m[1]) for s, m in STUDENTS.items()])
def test_visualize_tokens_writes_gemma_v14_figure_with_same_model(stem, fig):
    path = _path(stem)
    cmd = _command(path, "scripts/visualize_tokens.py")
    assert cmd[-1] == f"figures/strategic-csw/sw/{fig}.png"
    # The figure path is a trailing positional, so read --model by position, not via _flags.
    assert cmd[cmd.index("--model") + 1] == _one(_filter_flags(path), "--model")


@pytest.mark.parametrize("stem", STUDENTS)
def test_show_dataset_reads_the_train_split_just_written(stem):
    path = _path(stem)
    out_dir = _one(_filter_flags(path), "--data_output_dir")
    assert _command(path, "scripts/show_dataset.py")[2] == f"{out_dir}/train"
