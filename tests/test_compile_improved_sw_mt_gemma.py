# test_compile_improved_sw_mt_gemma.py
#
# Tests for shell/data-generation/global-mmlu/sw/compile-improved-sw-mt-gemma.sh (step 3 of the
# Gemma Swahili MT post-processing) and filter-sw-mt-outputs-gemma.sh (step 4).
#
# The answers branch (feeds `langbridge`) and the CoT branch (feeds `native-bridge`) finish at
# different times, so both scripts take `--only {answers,cot,both}` (default `both`). The CoT merge
# used to be `cat "$COT"/part*/...`, which silently merged whatever parts existed and, through the
# refuse-if-exists guard, locked the truncated file in; it now requires all 20 parts.
import os
import subprocess

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
SW_DIR = os.path.join(REPO_ROOT, "shell", "data-generation", "global-mmlu", "sw")
COMPILE = os.path.join(SW_DIR, "compile-improved-sw-mt-gemma.sh")
FILTER = os.path.join(SW_DIR, "filter-sw-mt-outputs-gemma.sh")

PARTS = ["part0", "part0-1", "part0-2", "part1", "part1-1", "part1-2", "part2", "part2-1",
         "part2-2", "part3", "part3-1", "part3-2", "part4", "part4-1", "part5", "part5-1",
         "part6", "part6-1", "part6-2", "part6-3"]


class Env:
    """A hermetic BASE tree plus a fake interpreter that logs argv and touches its last arg."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.base = tmp_path / "base"
        self.parsing_out = tmp_path / "parsing-out"
        self.parsing_out.mkdir()
        self.sw = self.base / "sw" / "google" / "gemma-4-26B-A4B-it"
        self.cot = self.sw / "improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr"
        self.ans = self.sw / "improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr"
        self.ans.mkdir(parents=True)
        self.cot.mkdir(parents=True)
        self.log = tmp_path / "python-args.txt"
        shim = tmp_path / "fake-python"
        # The shim creates the output file a real run would write: the last argument, when it
        # is a path. (A trailing option value such as "10" must not become a file in the cwd.)
        shim.write_text(f'#!/bin/bash\necho "$@" >> "{self.log}"\n'
                        'case "${@: -1}" in */*) touch "${@: -1}" ;; esac\n')
        shim.chmod(0o755)
        self.python = str(shim)

    def write_answers(self):
        (self.ans / "improved-mt-rr-outputs.jsonl").write_text('{"sample_id": "a"}\n')

    def write_cot_parts(self, parts=PARTS):
        for p in parts:
            (self.cot / p).mkdir(exist_ok=True)
            (self.cot / p / "improved-mt-rr-outputs.jsonl").write_text(f'{{"sample_id": "{p}"}}\n')

    def run(self, script, *args):
        env = dict(os.environ, BASE=str(self.base), PARSING_OUT=str(self.parsing_out),
                   PYTHON=self.python)
        return subprocess.run(["bash", script, *args], cwd=REPO_ROOT, env=env,
                              capture_output=True, text=True)

    def calls(self):
        return [l.split() for l in self.log.read_text().splitlines()] if self.log.exists() else []


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def _scripts_called(env):
    return [os.path.basename(c[0]) for c in env.calls()]


# ---------------------------------------------------------------- step 3: compile

def test_only_answers_runs_just_the_answers_pair(env):
    env.write_answers()

    r = env.run(COMPILE, "--only", "answers")

    assert r.returncode == 0, r.stderr
    assert _scripts_called(env) == ["assemble_improved_mt.py", "add_metadata2improved_mt.py"]
    ans_compiled = str(env.ans / "improved-mt-rr-outputs-compiled-v14.jsonl")
    with_meta = str(env.sw / "improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-v14.jsonl")
    assemble, add_meta = env.calls()
    assert assemble == ["scripts/assemble_improved_mt.py",
                        str(env.ans / "improved-mt-rr-outputs.jsonl"), ans_compiled]
    assert add_meta[:2] == ["scripts/add_metadata2improved_mt.py", ans_compiled]
    assert add_meta[2].endswith("gmmlu-en-verified-with-sw-answers-deduped.jsonl")
    assert add_meta[3] == with_meta
    assert not (env.cot / "improved-mt-rr-outputs.jsonl").exists()


def test_only_answers_succeeds_with_cot_parts_missing(env):
    # The regression that motivates --only: CoT is unfinished, answers must still go through.
    env.write_answers()
    env.write_cot_parts(PARTS[:4])

    r = env.run(COMPILE, "--only", "answers")

    assert r.returncode == 0, r.stderr
    assert not (env.cot / "improved-mt-rr-outputs.jsonl").exists()


def test_only_cot_merges_all_parts_in_order(env):
    env.write_cot_parts()

    r = env.run(COMPILE, "--only", "cot")

    assert r.returncode == 0, r.stderr
    merged = (env.cot / "improved-mt-rr-outputs.jsonl").read_text().splitlines()
    assert merged == [f'{{"sample_id": "{p}"}}' for p in PARTS]
    assert _scripts_called(env) == ["assemble_improved_mt.py", "add_metadata2improved_mt.py"]
    assert env.calls()[1][2].endswith("gmmlu-sw-cot-all-deduped.jsonl")


@pytest.mark.parametrize("args", [["--only", "cot"], ["--only", "both"], []])
def test_missing_cot_part_fails_naming_it_before_writing(env, args):
    env.write_answers()
    env.write_cot_parts([p for p in PARTS if p != "part1-1"])

    r = env.run(COMPILE, *args)

    assert r.returncode != 0
    assert "part1-1" in r.stderr
    assert not (env.cot / "improved-mt-rr-outputs.jsonl").exists()
    assert env.calls() == []  # nothing ran, not even the answers half of `both`
    assert not list(env.sw.glob("*v14*"))


def test_no_flag_is_both(env):
    env.write_answers()
    env.write_cot_parts()

    r = env.run(COMPILE)

    assert r.returncode == 0, r.stderr
    assert _scripts_called(env) == [
        "assemble_improved_mt.py", "add_metadata2improved_mt.py",
        "assemble_improved_mt.py", "add_metadata2improved_mt.py",
    ]
    # CoT branch first, then answers (calls are grouped per branch; inputs/outputs are disjoint).
    assert env.calls()[0][1] == str(env.cot / "improved-mt-rr-outputs.jsonl")
    assert env.calls()[2][1] == str(env.ans / "improved-mt-rr-outputs.jsonl")


def test_invalid_only_value_is_rejected(env):
    env.write_answers()

    r = env.run(COMPILE, "--only", "bogus")

    assert r.returncode != 0
    assert "--only" in r.stderr
    assert env.calls() == []


def test_existing_cot_output_does_not_block_only_answers(env):
    env.write_answers()
    (env.cot / "improved-mt-rr-outputs.jsonl").write_text("precious\n")

    r = env.run(COMPILE, "--only", "answers")

    assert r.returncode == 0, r.stderr
    assert (env.cot / "improved-mt-rr-outputs.jsonl").read_text() == "precious\n"


def test_existing_answers_output_blocks_only_answers(env):
    env.write_answers()
    existing = env.ans / "improved-mt-rr-outputs-compiled-v14.jsonl"
    existing.write_text("precious\n")

    r = env.run(COMPILE, "--only", "answers")

    assert r.returncode != 0
    assert "Refusing to overwrite" in r.stderr
    assert existing.read_text() == "precious\n"
    assert env.calls() == []


def test_existing_cot_output_blocks_only_cot(env):
    env.write_cot_parts()
    (env.cot / "improved-mt-rr-outputs.jsonl").write_text("precious\n")

    r = env.run(COMPILE, "--only", "cot")

    assert r.returncode != 0
    assert "Refusing to overwrite" in r.stderr
    assert (env.cot / "improved-mt-rr-outputs.jsonl").read_text() == "precious\n"
    assert env.calls() == []


# ---------------------------------------------------------------- step 4: filter

def _filter_calls(env):
    return [c for c in env.calls() if c[0] == "scripts/filter_translations.py"]


def test_filter_only_answers_runs_one_filter_with_expected_flags(env):
    r = env.run(FILTER, "--only", "answers")

    assert r.returncode == 0, r.stderr
    (call,) = _filter_calls(env)
    p = str(env.sw / "improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr")
    assert call == [
        "scripts/filter_translations.py",
        f"{p}-with-meta-v14.jsonl", f"{p}-with-meta-filtered-v14.jsonl",
        "--bad", f"{p}-with-meta-bad-v14.jsonl",
        "--field", "improved_mt_txt", "--max_repeats", "10",
        "--quadrigram_cutoff", "10", "--token_quadrigram_cutoff", "10",
    ]
    assert "command not found" not in r.stderr


def test_filter_only_cot_and_default_cover_the_right_kinds(env):
    assert env.run(FILTER, "--only", "cot").returncode == 0
    assert [c[1].split("improved-sw-mt-")[1].split("-")[0] for c in _filter_calls(env)] == ["cot"]

    env.log.unlink()
    assert env.run(FILTER).returncode == 0
    assert [c[1].split("improved-sw-mt-")[1].split("-")[0] for c in _filter_calls(env)] == [
        "cot", "answers"]


def test_filter_invalid_only_value_is_rejected(env):
    r = env.run(FILTER, "--only", "bogus")

    assert r.returncode != 0
    assert _filter_calls(env) == []


def test_filter_leaves_existing_outputs_alone(env):
    p = env.sw / "improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v14.jsonl"
    p.write_text("precious\n")

    r = env.run(FILTER, "--only", "answers")

    assert "Refusing to overwrite" in r.stderr
    assert p.read_text() == "precious\n"
    assert _filter_calls(env) == []
