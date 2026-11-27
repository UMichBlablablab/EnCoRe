# test_compile_gemma_sw_lid.py
#
# Tests for shell/data-generation/global-mmlu/sw/compile-gemma-sw-lid.sh, which merges the 20
# lid-outputs.shard<i>of20.jsonl files written by the sw-lid-gemma-a6000.sh array and runs
# scripts/postprocess_lid.py on the result.
#
# Why order matters: lid.py:shard_items splits the request list into CONTIGUOUS slices, and
# postprocess_lid.py only unions LID codes over CONSECUTIVE rows sharing a sample_id. A bare
# `cat lid-outputs.shard*of20.jsonl` glob is lexical (shard0, shard1, shard10, ..., shard19,
# shard2, ...), which splits any sample straddling a shard boundary into two partial rows;
# utils.add_lid then keeps only the first. The script must therefore concatenate numerically.
import json
import os
import subprocess

import pytest

import postprocess_lid

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
SCRIPT = os.path.join(
    REPO_ROOT, "shell", "data-generation", "global-mmlu", "sw", "compile-gemma-sw-lid.sh"
)


def _read(path):
    with open(path) as f:
        return f.read()


def _write_shards(out_dir, num_shards):
    """One single-line shard per index; the line's sample_id records which shard wrote it."""
    for i in range(num_shards):
        path = os.path.join(out_dir, f"lid-outputs.shard{i}of{num_shards}.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"sample_id": f"s{i}", "lid_output": "`en`"}) + "\n")


def _shim_python(tmp_path):
    """A stand-in interpreter that records its argv and creates its last argument (the output
    file) instead of running postprocess_lid.py, whose `datasets` import the script's
    subprocess would not have stubbed."""
    log = tmp_path / "python-args.txt"
    shim = tmp_path / "fake-python"
    shim.write_text(f'#!/bin/bash\necho "$@" >> "{log}"\ntouch "${{@: -1}}"\n')
    shim.chmod(0o755)
    return str(shim), log


def _run(out_dir, num_shards, python):
    env = dict(os.environ, OUT=str(out_dir), NUM_SHARDS=str(num_shards), PYTHON=python)
    return subprocess.run(
        ["bash", SCRIPT], cwd=REPO_ROOT, env=env, capture_output=True, text=True
    )


def test_script_exists_and_is_strict():
    text = _read(SCRIPT)
    assert "set -euo pipefail" in text


def test_shards_are_concatenated_in_numeric_not_lexical_order(tmp_path):
    # With 11 shards a glob would put shard10 before shard2.
    _write_shards(tmp_path, 11)
    python, _ = _shim_python(tmp_path)

    result = _run(tmp_path, 11, python)

    assert result.returncode == 0, result.stderr
    ids = [json.loads(l)["sample_id"] for l in _read(tmp_path / "lid-outputs.jsonl").splitlines()]
    assert ids == [f"s{i}" for i in range(11)]


def test_postprocess_is_invoked_on_merged_file(tmp_path):
    _write_shards(tmp_path, 3)
    python, log = _shim_python(tmp_path)

    result = _run(tmp_path, 3, python)

    assert result.returncode == 0, result.stderr
    args = _read(log).split()
    assert args == [
        "scripts/postprocess_lid.py",
        str(tmp_path / "lid-outputs.jsonl"),
        str(tmp_path / "global-mmlu-lid.jsonl"),
    ]


@pytest.mark.parametrize("existing", ["lid-outputs.jsonl", "global-mmlu-lid.jsonl"])
def test_refuses_to_overwrite_existing_outputs(tmp_path, existing):
    _write_shards(tmp_path, 3)
    (tmp_path / existing).write_text("precious\n")
    python, log = _shim_python(tmp_path)

    result = _run(tmp_path, 3, python)

    assert result.returncode != 0
    assert "Refusing to overwrite" in result.stderr
    assert (tmp_path / existing).read_text() == "precious\n"
    # Nothing else may have been written or run either.
    assert not log.exists()
    other = {"lid-outputs.jsonl", "global-mmlu-lid.jsonl"} - {existing}
    assert not any((tmp_path / name).exists() for name in other)


def test_missing_shard_fails_before_writing_anything(tmp_path):
    _write_shards(tmp_path, 3)
    os.remove(tmp_path / "lid-outputs.shard1of3.jsonl")
    python, log = _shim_python(tmp_path)

    result = _run(tmp_path, 3, python)

    assert result.returncode != 0
    assert "lid-outputs.shard1of3.jsonl" in result.stderr
    assert not (tmp_path / "lid-outputs.jsonl").exists()
    assert not log.exists()


def _postprocess(rows, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    postprocess_lid.main(str(inp), str(out), piqa=False)
    return [json.loads(l) for l in out.read_text().splitlines()]


def test_postprocess_unions_consecutive_rows_of_one_sample(tmp_path):
    rows = [
        {"sample_id": "a", "lid_output": "`en`"},
        {"sample_id": "a", "lid_output": "`sw`"},
    ]
    out = _postprocess(rows, tmp_path)
    assert len(out) == 1
    assert set(out[0]["predicted_lid"]) == {"en", "sw"}


def test_postprocess_splits_a_sample_whose_rows_are_not_consecutive(tmp_path):
    # This is exactly what a lexically-ordered shard merge produces, and why the merge
    # script has to be numeric: the sample comes back as two partial rows.
    rows = [
        {"sample_id": "a", "lid_output": "`en`"},
        {"sample_id": "b", "lid_output": "`en`"},
        {"sample_id": "a", "lid_output": "`sw`"},
    ]
    out = _postprocess(rows, tmp_path)
    assert [o["sample_id"] for o in out] == ["a", "b", "a"]
