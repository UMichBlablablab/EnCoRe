# test_compute_metrics_global_mmlu_walk.py
#
# Tests for the Global MMLU generations walk in scripts/compute_metrics.py's
# main(). Real generation trees nest Global PIQA Nonparallel output inside
# Global MMLU generation trees, e.g.
#   <run>/translated-instructions/global-piqa-nonparallel/*.json
# which has the same <dir>/<dir>/<file>.json shape the Global MMLU walk looks
# for, so without an explicit skip those PIQA files get loaded as Global MMLU
# and trip main()'s "Dataset ... not supported for id extraction"
# NotImplementedError (confirmed against 144 of shell/compute-metrics'
# real Global MMLU leaves -- see shell/run-compute-metrics-global-mmlu.sh).
import json
import os

import pandas as pd
import pytest


def _write_json(path, **fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(fields, f)


def _mmlu_entry(**overrides):
    entry = {
        "prompt": "p", "input": "i", "content": r"\boxed{B}",
        "dataset": "Global MMLU", "src_lang": "hi", "tgt_lang": "hi", "tgt": "",
    }
    entry.update(overrides)
    return entry


def _piqa_entry(**overrides):
    entry = {
        "prompt": "p", "input": "i", "content": r"\boxed{A}",
        "dataset": "Global PIQA Nonparallel", "src_lang": "hi", "tgt_lang": "hi", "tgt": "",
    }
    entry.update(overrides)
    return entry


@pytest.fixture
def gmmlu_load_dataset(monkeypatch):
    """Patches compute_metrics.load_dataset to return Global MMLU metadata
    (sample_id/answer/option_a..d) for the one category/split/id fixture rows
    use, keeping the test off the network and out of ${HF_HOME}."""
    import compute_metrics

    frame = pd.DataFrame([
        {"sample_id": "abstract_algebra/test/99", "answer": "B",
         "option_a": "wrong0", "option_b": "right", "option_c": "wrong1", "option_d": "wrong2"},
    ])

    class _FakeSplit:
        def to_pandas(self):
            return frame

    monkeypatch.setattr(compute_metrics, "load_dataset",
                         lambda *a, **kw: {"test": _FakeSplit()})
    return frame


def _run(generations_path, output_path, language="hi", model="Qwen/Qwen3-8B"):
    import compute_metrics
    compute_metrics.main(str(generations_path), str(output_path), model, language)


def _read_ids(output_path):
    with open(output_path) as f:
        return [json.loads(line)["id"] for line in f]


# --- case 1: nested translated-instructions/global-piqa-nonparallel/ -------

def test_nested_translated_instructions_piqa_tree_is_skipped(tmp_path, gmmlu_load_dataset):
    gen = tmp_path / "generations"
    _write_json(str(gen / "abstract_algebra" / "test" / "99.json"), **_mmlu_entry())
    _write_json(str(gen / "translated-instructions" / "global-piqa-nonparallel" / "group0000_ex000015_hin_deva_0_v1.json"),
                **_piqa_entry())

    out = tmp_path / "out.jsonl"
    _run(gen, out)  # must not raise NotImplementedError

    ids = _read_ids(out)
    assert ids == ["abstract_algebra/test/99"]


# --- case 2: flat global-piqa-nonparallel/ at level 1 (regression guard) ---

def test_flat_piqa_dir_at_top_level_is_skipped(tmp_path, gmmlu_load_dataset):
    gen = tmp_path / "generations"
    _write_json(str(gen / "abstract_algebra" / "test" / "99.json"), **_mmlu_entry())
    _write_json(str(gen / "global-piqa-nonparallel" / "group0000_ex000015_hin_deva_0_v1.json"),
                **_piqa_entry())

    out = tmp_path / "out.jsonl"
    _run(gen, out)

    ids = _read_ids(out)
    assert ids == ["abstract_algebra/test/99"]


# --- case 3: "global-piqa-nonparallel*" prefix match ------------------------

def test_piqa_dirname_prefix_variant_is_skipped(tmp_path, gmmlu_load_dataset):
    gen = tmp_path / "generations"
    _write_json(str(gen / "abstract_algebra" / "test" / "99.json"), **_mmlu_entry())
    _write_json(str(gen / "translated-instructions" / "global-piqa-nonparallel-extra" / "group0000_ex000015_hin_deva_0_v1.json"),
                **_piqa_entry())

    out = tmp_path / "out.jsonl"
    _run(gen, out)

    ids = _read_ids(out)
    assert ids == ["abstract_algebra/test/99"]


# --- case 4: a genuinely unknown dataset still raises -----------------------

def test_unknown_dataset_in_a_non_piqa_dir_still_raises(tmp_path, gmmlu_load_dataset):
    gen = tmp_path / "generations"
    _write_json(str(gen / "some_category" / "test" / "1.json"),
                **_mmlu_entry(dataset="Some Future Dataset"))

    out = tmp_path / "out.jsonl"
    with pytest.raises(NotImplementedError, match="Some Future Dataset"):
        _run(gen, out)


# --- case 5: the top-level PIQA dispatch is unaffected ----------------------

def test_generations_path_ending_in_piqa_dirname_still_dispatches_to_piqa(tmp_path, monkeypatch):
    import compute_metrics

    gen = tmp_path / "run" / "global-piqa-nonparallel"
    _write_json(str(gen / "group0000_ex000015_hin_deva_0_v1.json"), **_piqa_entry(id="unused"))

    frame = pd.DataFrame([
        {"example_id": "group0000_ex000015_hin_deva_0_v1", "label": 0,
         "solution0": "right", "solution1": "wrong"},
    ])

    class _FakeSplit:
        def to_pandas(self):
            return frame

    monkeypatch.setattr(compute_metrics, "load_dataset", lambda *a, **kw: {"test": _FakeSplit()})

    out = tmp_path / "out.jsonl"
    _run(gen, out)  # must not raise, and must take the PIQA branch (not MMLU)

    ids = _read_ids(out)
    assert ids == ["group0000_ex000015_hin_deva_0_v1"]
