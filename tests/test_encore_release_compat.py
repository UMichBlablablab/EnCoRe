"""Checks that a download of the EnCoRe dataset release plugs into this code.

Skipped unless ENCORE_DIR points at the release (see shell/fetch-encore.sh):

    ENCORE_DIR=/path/to/EnCoRe python -m pytest tests/test_encore_release_compat.py

Use cases:
1. The recoded evaluation outputs carry every column the boundary-coded regressions
   (notebooks/pooled-lmer.R --coding=boundary) require.
2. Their `condition` and `model` values are levels notebooks/pooled-lmer.R accepts.
3. Every dataset a training config under yaml/ names is registered in the release's
   LLaMA-Factory registry (sft/train/dataset_info.json), and the registered file exists.
   The cells the paper did not train or release are listed in NOT_RELEASED.
4. Every registered dataset is used by some training config.
5. Every registered file has the columns its registry entry maps (prompt, query, response).
"""
import glob
import json
import os
import re

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ENCORE = os.environ.get("ENCORE_DIR", "")
pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.path.join(ENCORE, "eval-outputs")) and not os.path.isdir(os.path.join(ENCORE, "sft")),
    reason="set ENCORE_DIR to a download of the EnCoRe release",
)

RECODED_DIRS = [
    "postprocessed-results-test-recoded-v2",
    "postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2",
    "postprocessed-results-gemma-recoded-v2",
    "postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2",
]
TASKS = ["langbridge", "native-bridge", "mt", "parallel-prompts", "strategic-csw", "synthetic-csw"]
LANGS = ["am", "hi", "id", "ig", "ms", "sw", "yo"]


def not_released(yaml_path):
    """Training configs with no released data: the Yoruba native-language and synthetic
    code-switching sets (not released, see the paper), and the Gemma-teacher configs for
    students other than Qwen3-8B (not trained)."""
    task, lang, name = yaml_path.split(os.sep)[-3:]
    if lang == "yo" and task in ("native-bridge", "synthetic-csw"):
        return True
    return name.endswith("-gemma.yaml") and not name.startswith("qwen3-8b")


def r_vector(name):
    text = open(os.path.join(REPO, "notebooks", "pooled-lmer-helpers.R")).read()
    body = re.search(rf"^{name} <- c\((.*?)^\)", text, re.S | re.M).group(1)
    body = re.sub(r"#.*", "", body)
    return re.findall(r'"([^"]+)"', body)


def head_rows(path, n=50):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def eval_files(d):
    files = sorted(glob.glob(os.path.join(ENCORE, "eval-outputs", d, "*.jsonl")))
    if not files:
        pytest.skip(f"eval-outputs/{d} not downloaded")
    return files


@pytest.mark.parametrize("d", RECODED_DIRS)
def test_recoded_outputs_have_boundary_columns(d):
    required = set(r_vector("BOUNDARY_REQUIRED_COLUMNS")) | {"correct", "id", "language", "model", "condition", "mt_used"}
    seen = set()
    for f in eval_files(d):
        for row in head_rows(f):
            seen |= set(row)
    assert not required - seen, f"{d} lacks {sorted(required - seen)}"


@pytest.mark.parametrize("d", RECODED_DIRS)
def test_condition_and_model_values_are_known_levels(d):
    conditions, models = set(r_vector("CONDITION_LEVELS")), set(r_vector("MODEL_LEVELS"))
    for f in eval_files(d):
        row = head_rows(f, 1)[0]
        assert row["condition"] in conditions, (f, row["condition"])
        assert row["model"] in models, (f, row["model"])
        assert row["language"] in LANGS, (f, row["language"])


def registry():
    path = os.path.join(ENCORE, "sft", "train", "dataset_info.json")
    if not os.path.exists(path):
        pytest.skip("sft/train not downloaded")
    return json.load(open(path))


def yaml_datasets():
    out = {}
    for task in TASKS:
        for lang in LANGS:
            for f in sorted(glob.glob(os.path.join(REPO, "yaml", task, lang, "*.yaml"))):
                names = re.findall(r"^(?:dataset|eval_dataset):\s*(\S+)", open(f).read(), re.M)
                out[f] = names
    return out


def test_training_configs_name_registered_datasets():
    reg = registry()
    configs = yaml_datasets()
    assert configs, "no training configs found under yaml/"
    missing = {}
    for f, names in configs.items():
        if not_released(f):
            continue
        for n in names:
            if n not in reg:
                missing.setdefault(os.path.relpath(f, REPO), []).append(n)
            else:
                assert os.path.exists(os.path.join(ENCORE, "sft", "train", reg[n]["file_name"])), reg[n]["file_name"]
    assert not missing, missing


def test_registered_files_have_the_columns_the_registry_maps():
    pq = pytest.importorskip("pyarrow.parquet")
    for name, entry in registry().items():
        columns = set(pq.read_schema(os.path.join(ENCORE, "sft", "train", entry["file_name"])).names)
        missing = set(entry["columns"].values()) - columns
        assert not missing, (name, sorted(missing))


def test_every_registered_dataset_is_used_by_a_config():
    reg = registry()
    used = {n for names in yaml_datasets().values() for n in names}
    assert not set(reg) - used, sorted(set(reg) - used)
