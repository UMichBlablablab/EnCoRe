# Tests for shell/output-analysis/gemma-teacher/link-no-teacher-conditions.sh, which builds
# postprocessed-results-gemma-plus-noteacher/{global-mmlu,global-piqa}/: symlinks to the four
# recoded Gemma-demonstration files plus the three recoded v13 Qwen3-8B Swahili conditions that
# use no teacher demonstrations (base, mt, pp), so notebooks/pooled-lmer.R can fit them together
# through its single --mmlu-dir/--piqa-dir.
import os
import subprocess

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
SCRIPT = os.path.join(REPO_ROOT, "shell", "output-analysis", "gemma-teacher", "link-no-teacher-conditions.sh")

GEMMA_MMLU = "postprocessed-results-gemma-recoded-v2"
GEMMA_PIQA = "postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2"
V13_MMLU = "postprocessed-results-test-recoded-v2"
V13_PIQA = "postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2"
OUT = "postprocessed-results-gemma-plus-noteacher"

GEMMA_STEMS = ["langbridge", "native-bridge", "strategic-csw", "synthetic-csw"]
NO_TEACHER = ["base", "mt", "pp"]


def _touch(path, text="{}\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _fake_root(tmp_path):
    root = tmp_path / "repo"
    for stem in GEMMA_STEMS:
        _touch(str(root / GEMMA_MMLU / f"{stem}-sw-Qwen3-8B-gemma-test-v14-post.jsonl"))
        _touch(str(root / GEMMA_PIQA /
                   f"{stem}-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions-post.jsonl"))
    for cond in NO_TEACHER + ["langbridge", "native-bridge"]:
        _touch(str(root / V13_MMLU / f"{cond}-sw-Qwen3-8B-test-v13-post.jsonl"))
        _touch(str(root / V13_PIQA / f"{cond}-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl"))
    _touch(str(root / V13_MMLU / "base-hi-Qwen3-8B-test-v13-post.jsonl"))
    _touch(str(root / V13_MMLU / "base-sw-microsoft-Phi-4-reasoning-test-v13-post.jsonl"))
    return root


def _run(root):
    return subprocess.run(["bash", SCRIPT], env=dict(os.environ, ROOT=str(root)),
                          capture_output=True, text=True)


def _expected(root):
    return {
        "global-mmlu": {
            **{f"{s}-sw-Qwen3-8B-gemma-test-v14-post.jsonl": root / GEMMA_MMLU for s in GEMMA_STEMS},
            **{f"{c}-sw-Qwen3-8B-test-v13-post.jsonl": root / V13_MMLU for c in NO_TEACHER},
        },
        "global-piqa": {
            **{f"{s}-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions-post.jsonl":
               root / GEMMA_PIQA for s in GEMMA_STEMS},
            **{f"{c}-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl": root / V13_PIQA for c in NO_TEACHER},
        },
    }


def test_script_is_strict():
    with open(SCRIPT) as f:
        assert "set -euo pipefail" in f.read()


def test_links_exactly_gemma_plus_no_teacher_files(tmp_path):
    root = _fake_root(tmp_path)
    r = _run(root)
    assert r.returncode == 0, r.stderr
    for ds, files in _expected(root).items():
        out_dir = root / OUT / ds
        assert sorted(os.listdir(out_dir)) == sorted(files)
        for name, src_dir in files.items():
            link = out_dir / name
            assert link.is_symlink()
            assert os.readlink(link) == str(src_dir / name)


def test_rerun_is_a_noop(tmp_path):
    root = _fake_root(tmp_path)
    assert _run(root).returncode == 0
    r = _run(root)
    assert r.returncode == 0, r.stderr
    assert sorted(os.listdir(root / OUT / "global-mmlu")) == sorted(_expected(root)["global-mmlu"])


def test_refuses_to_replace_an_existing_file(tmp_path):
    root = _fake_root(tmp_path)
    clash = root / OUT / "global-mmlu" / "base-sw-Qwen3-8B-test-v13-post.jsonl"
    _touch(str(clash), "precious\n")
    r = _run(root)
    assert r.returncode != 0
    assert not clash.is_symlink()
    assert clash.read_text() == "precious\n"


def test_missing_source_fails_before_linking_anything(tmp_path):
    root = _fake_root(tmp_path)
    os.remove(root / V13_PIQA / "pp-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl")
    r = _run(root)
    assert r.returncode != 0
    assert "pp-sw-Qwen3-8B" in r.stderr
    assert not (root / OUT).exists()


def test_source_and_output_dirs_can_be_overridden(tmp_path):
    root = _fake_root(tmp_path)
    alt = tmp_path / "valid"
    dirs = {"GEMMA_MMLU": alt / "gm", "GEMMA_PIQA": alt / "gp", "V13_MMLU": alt / "vm",
            "V13_PIQA": alt / "vp"}
    for stem in GEMMA_STEMS:
        _touch(str(dirs["GEMMA_MMLU"] / f"{stem}-sw-Qwen3-8B-gemma-test-v14-post.jsonl"))
        _touch(str(dirs["GEMMA_PIQA"] /
                   f"{stem}-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions-post.jsonl"))
    for cond in NO_TEACHER:
        _touch(str(dirs["V13_MMLU"] / f"{cond}-sw-Qwen3-8B-test-v13-post.jsonl"))
        _touch(str(dirs["V13_PIQA"] / f"{cond}-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl"))
    out = alt / "plus-noteacher"
    env = dict(os.environ, ROOT=str(root), OUT=str(out), **{k: str(v) for k, v in dirs.items()})
    r = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    link = out / "global-piqa" / "base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-post.jsonl"
    assert os.readlink(link) == str(dirs["V13_PIQA"] / link.name)
    link = out / "global-mmlu" / "langbridge-sw-Qwen3-8B-gemma-test-v14-post.jsonl"
    assert os.readlink(link) == str(dirs["GEMMA_MMLU"] / link.name)
    assert len(os.listdir(out / "global-mmlu")) == 7 and len(os.listdir(out / "global-piqa")) == 7
    assert not (root / OUT).exists()
