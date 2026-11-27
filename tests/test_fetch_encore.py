"""Tests for shell/fetch-encore.sh, which links a download of the EnCoRe dataset release
into the paths the analysis code reads.

Use cases:
1. --link-only links every release folder that exists to the path the code expects.
2. A path that already exists in the repository is left untouched (never overwritten).
3. Parts of the release that were not downloaded are skipped, and the script still succeeds.
4. Running it twice is harmless.
5. A release directory that does not exist is an error.
"""
import os
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [
    os.path.join(HERE, "..", "shell", "fetch-encore.sh"),  # public copy
    os.path.join(HERE, "..", "export", "overlay", "shell", "fetch-encore.sh"),  # this repo
]
SCRIPT = next((p for p in CANDIDATES if os.path.exists(p)), CANDIDATES[0])

EVAL_DIRS = [
    "postprocessed-results-test-recoded-v2",
    "postprocessed-results-test-full",
    "postprocessed-results-gemma-recoded-v2",
    "postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2",
    "postprocessed-results-global-piqa-nonparallel-translated-instructions-full",
    "postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2",
]


def run(root, release, *extra):
    return subprocess.run(
        ["bash", SCRIPT, "--link-only", "--root", str(root), "--dir", str(release), *extra],
        capture_output=True, text=True,
    )


@pytest.fixture
def release(tmp_path):
    rel = tmp_path / "release"
    for d in EVAL_DIRS:
        (rel / "eval-outputs" / d).mkdir(parents=True)
        (rel / "eval-outputs" / d / "x.jsonl").write_text("{}\n")
    for d in ("lmer", "fluency", "annotations"):
        (rel / "taxonomy" / d).mkdir(parents=True)
    (rel / "misc").mkdir()
    (rel / "misc" / "nllb_eval.csv").write_text("direction,chrf++\n")
    (rel / "misc" / "seamless_eval.csv").write_text("direction,chrF2++\n")
    return rel


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "data").mkdir(parents=True)
    return r


def test_links_every_release_folder(root, release):
    res = run(root, release)
    assert res.returncode == 0, res.stderr
    for d in EVAL_DIRS:
        link = root / d
        assert link.is_symlink()
        assert (link / "x.jsonl").read_text() == "{}\n"
    assert os.path.realpath(root / "taxonomy-lmer") == os.path.realpath(release / "taxonomy" / "lmer")
    assert os.path.realpath(root / "data" / "fluency_output") == os.path.realpath(release / "taxonomy" / "fluency")
    assert os.path.realpath(root / "data" / "annotations") == os.path.realpath(release / "taxonomy" / "annotations")
    assert (root / "data" / "nllb_eval.csv").read_text().startswith("direction")
    assert (root / "data" / "seamless_eval.csv").is_symlink()


def test_existing_path_is_not_overwritten(root, release):
    mine = root / "taxonomy-lmer"
    mine.mkdir()
    (mine / "keep.jsonl").write_text("mine\n")
    (root / "data" / "nllb_eval.csv").write_text("my own file\n")
    res = run(root, release)
    assert res.returncode == 0, res.stderr
    assert not mine.is_symlink()
    assert (mine / "keep.jsonl").read_text() == "mine\n"
    assert (root / "data" / "nllb_eval.csv").read_text() == "my own file\n"
    assert "taxonomy-lmer" in res.stdout and "exists" in res.stdout
    # the rest is still linked
    assert (root / EVAL_DIRS[0]).is_symlink()


def test_missing_parts_are_skipped(root, tmp_path):
    rel = tmp_path / "partial"
    (rel / "eval-outputs" / EVAL_DIRS[0]).mkdir(parents=True)
    res = run(root, rel)
    assert res.returncode == 0, res.stderr
    assert (root / EVAL_DIRS[0]).is_symlink()
    assert not os.path.lexists(root / "taxonomy-lmer")
    assert not os.path.lexists(root / EVAL_DIRS[1])


def test_second_run_is_harmless(root, release):
    assert run(root, release).returncode == 0
    res = run(root, release)
    assert res.returncode == 0, res.stderr
    assert os.path.realpath(root / "taxonomy-lmer") == os.path.realpath(release / "taxonomy" / "lmer")


def test_missing_release_directory_is_an_error(root, tmp_path):
    res = run(root, tmp_path / "nope")
    assert res.returncode != 0
    assert "nope" in res.stderr


# 6. Without --link-only the release is downloaded through huggingface_hub's Python API (the
#    command-line tool was renamed between versions), restricted to the requested part.

def run_download(root, release, tmp_path, *extra):
    """Runs the script with $PYTHON replaced by a stub that records its arguments and
    creates the release directory, as a real download would."""
    log = tmp_path / "python-args.txt"
    stub = tmp_path / "fake-python"
    stub.write_text(f'#!/usr/bin/env bash\ncat > /dev/null\nprintf "%s\\n" "$@" > "{log}"\nmkdir -p "$3/misc"\n')
    stub.chmod(0o755)
    res = subprocess.run(
        ["bash", SCRIPT, "--root", str(root), "--dir", str(release), *extra],
        capture_output=True, text=True, env={**os.environ, "PYTHON": str(stub)},
    )
    return res, (log.read_text().splitlines() if log.exists() else None)


def test_download_passes_repo_directory_and_patterns(root, tmp_path):
    release = tmp_path / "dl"
    res, args = run_download(root, release, tmp_path, "--only", "sft")
    assert res.returncode == 0, res.stderr
    assert args == ["-", "Blablablab/EnCoRe", str(release), "sft/*", "eval-split/reasoning-eval/*"]


def test_download_all_passes_no_pattern(root, tmp_path):
    release = tmp_path / "dl"
    res, args = run_download(root, release, tmp_path, "--only", "all", "--repo", "someone/fork")
    assert res.returncode == 0, res.stderr
    assert args == ["-", "someone/fork", str(release)]


def test_unknown_part_is_an_error(root, tmp_path):
    res, args = run_download(root, tmp_path / "dl", tmp_path, "--only", "everything")
    assert res.returncode != 0 and args is None
