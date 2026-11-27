# test_recode_taxonomy_rows.py
#
# Covers scripts/recode_taxonomy_rows.py, which applies the SFT output-analysis
# boundary coding (scripts/recode_csw_rows.py) to the taxonomy / CoRe corpus behind
# the paper's Figure 2 (taxonomy-lmer/*-scored-lmer.jsonl). Differences from the SFT
# directories that the driver has to handle:
#   - each taxonomy file mixes 10 models, so there is no per-cell --model to key on;
#     instance-level LID is looked up by sample_id across the three combined
#     lid-outputs-postprocessed.jsonl files instead;
#   - taxonomy "content" holds ONLY the thinking text (never "</think>"), and every
#     trace has a final answer, so the truncation filter must be off.

import json
import math
import os

import pytest

from recode_csw_rows import MissingInstanceLidError, recode_file
from recode_taxonomy_rows import load_taxonomy_instance_lid, recode_taxonomy_directory


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _read_jsonl(path):
    with open(str(path)) as f:
        return [json.loads(line) for line in f if line.strip()]


# --- recode_file(drop_truncated=False) ---------------------------------------

def test_recode_file_keeps_rows_without_think_tag_when_drop_truncated_false(tmp_path):
    post = tmp_path / "ar-scored-lmer.jsonl"
    _write_jsonl(post, [{"id": "r1", "content": "thinking only, no tag", "language": "ar"}])
    wl = tmp_path / "ar-word-lid.jsonl"
    _write_jsonl(wl, [{"id": "r1", "word_lids": ["EN", "EN"]}])
    dest = tmp_path / "out" / "ar-scored-lmer.jsonl"

    n = recode_file(str(post), str(wl), {"r1": ["en"]}, language="ar", framing="native",
                    dest_path=str(dest), drop_truncated=False)

    assert n == 1
    assert _read_jsonl(dest)[0]["id"] == "r1"


def test_recode_file_default_still_drops_rows_without_think_tag(tmp_path):
    post = tmp_path / "p.jsonl"
    _write_jsonl(post, [{"id": "r1", "content": "no tag", "language": "ar"}])
    wl = tmp_path / "wl.jsonl"
    _write_jsonl(wl, [{"id": "r1", "word_lids": ["EN"]}])
    dest = tmp_path / "out" / "p.jsonl"

    assert recode_file(str(post), str(wl), {"r1": ["en"]}, language="ar", framing="native",
                       dest_path=str(dest)) == 0


# --- load_taxonomy_instance_lid ----------------------------------------------

def test_load_taxonomy_instance_lid_unions_files_by_sample_id(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_jsonl(a, [{"sample_id": "x", "predicted_lid": ["en"], "source_file": "ar.jsonl"}])
    _write_jsonl(b, [{"sample_id": "y", "predicted_lid": ["en", "sw"], "source_file": "sw.jsonl"}])

    assert load_taxonomy_instance_lid([str(a), str(b)]) == {"x": ["en"], "y": ["en", "sw"]}


def test_load_taxonomy_instance_lid_accepts_identical_duplicates(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_jsonl(a, [{"sample_id": "x", "predicted_lid": ["en"]}])
    _write_jsonl(b, [{"sample_id": "x", "predicted_lid": ["en"]}])

    assert load_taxonomy_instance_lid([str(a), str(b)]) == {"x": ["en"]}


def test_load_taxonomy_instance_lid_raises_on_conflicting_duplicate(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_jsonl(a, [{"sample_id": "x", "predicted_lid": ["en"]}])
    _write_jsonl(b, [{"sample_id": "x", "predicted_lid": ["ar"]}])

    with pytest.raises(ValueError, match="x"):
        load_taxonomy_instance_lid([str(a), str(b)])


# --- recode_taxonomy_directory ---------------------------------------------------

def _taxonomy_fixture(tmp_path):
    lmer_dir = tmp_path / "taxonomy-lmer"
    wl_dir = tmp_path / "fluency_output"
    _write_jsonl(lmer_dir / "ar-scored-lmer.jsonl", [
        {"id": "Global MMLU Lite__m1__ar__q1", "content": "mono english", "language": "ar", "correct": True},
        {"id": "Global MMLU Lite__m2__ar__q1", "content": "mixed", "language": "ar", "correct": False},
    ])
    _write_jsonl(wl_dir / "ar-word-lid.jsonl", [
        # word-level disagrees (sees AR) but instance-level says monolingual EN
        {"id": "Global MMLU Lite__m1__ar__q1", "word_lids": ["EN", "AR", "EN"]},
        {"id": "Global MMLU Lite__m2__ar__q1", "word_lids": ["EN", "EN", "AR", "AR", "ZH"]},
    ])
    lid = tmp_path / "lid-outputs-postprocessed.jsonl"
    _write_jsonl(lid, [
        {"sample_id": "Global MMLU Lite__m1__ar__q1", "predicted_lid": ["en"]},
        {"sample_id": "Global MMLU Lite__m2__ar__q1", "predicted_lid": ["en", "ar", "None"]},
    ])
    return lmer_dir, wl_dir, lid


def test_recode_taxonomy_directory_codes_every_row(tmp_path):
    lmer_dir, wl_dir, lid = _taxonomy_fixture(tmp_path)
    out_dir = tmp_path / "out"

    total = recode_taxonomy_directory(str(lmer_dir), str(wl_dir), [str(lid)], str(out_dir), log=lambda *_: None)

    assert total == 2
    mono, mixed = _read_jsonl(out_dir / "ar-scored-lmer.jsonl")
    # monolingual override: instance-level EN wins over word-level
    assert mono["intra_reasoning_csw"] == 0
    assert mono["cmi"] == 0 and mono["i_index"] == 0
    assert math.isnan(mono["burstiness"])
    assert mono["switch_prompt_reasoning"] == 1  # AR prompt -> EN reasoning
    assert mono["matrix"]["top_languages"] == ["EN"]
    # code-switched: word-level first/last fallback (EN first, ZH last)
    assert mixed["intra_reasoning_csw"] == 1
    assert mixed["switch_prompt_reasoning"] == 1
    assert mixed["switch_reasoning_answer"] == 1
    assert mixed["correct"] is False


def test_recode_taxonomy_directory_never_overwrites(tmp_path):
    lmer_dir, wl_dir, lid = _taxonomy_fixture(tmp_path)
    out_dir = tmp_path / "out"
    existing = out_dir / "ar-scored-lmer.jsonl"
    _write_jsonl(existing, [{"sentinel": 1}])

    total = recode_taxonomy_directory(str(lmer_dir), str(wl_dir), [str(lid)], str(out_dir), log=lambda *_: None)

    assert total == 0
    assert _read_jsonl(existing) == [{"sentinel": 1}]


def test_recode_taxonomy_directory_raises_on_missing_instance_lid(tmp_path):
    lmer_dir, wl_dir, _ = _taxonomy_fixture(tmp_path)
    empty_lid = tmp_path / "empty.jsonl"
    _write_jsonl(empty_lid, [])

    with pytest.raises(MissingInstanceLidError):
        recode_taxonomy_directory(str(lmer_dir), str(wl_dir), [str(empty_lid)], str(tmp_path / "out"),
                                  log=lambda *_: None)
    assert not (tmp_path / "out" / "ar-scored-lmer.jsonl").exists()


def test_recode_taxonomy_directory_skips_language_without_word_lid(tmp_path):
    lmer_dir, wl_dir, lid = _taxonomy_fixture(tmp_path)
    os.remove(str(wl_dir / "ar-word-lid.jsonl"))
    logged = []

    total = recode_taxonomy_directory(str(lmer_dir), str(wl_dir), [str(lid)], str(tmp_path / "out"),
                                      log=logged.append)

    assert total == 0
    assert any("word-lid" in m for m in logged)


def test_recode_file_drop_missing_instance_lid_drops_and_logs_rows(tmp_path):
    post = tmp_path / "my-scored-lmer.jsonl"
    _write_jsonl(post, [
        {"id": "r1", "content": "burmese only", "language": "my"},
        {"id": "r2", "content": "english", "language": "my"},
    ])
    wl = tmp_path / "my-word-lid.jsonl"
    _write_jsonl(wl, [{"id": "r1", "word_lids": ["MY"]}, {"id": "r2", "word_lids": ["EN"]}])
    dest = tmp_path / "out" / "my-scored-lmer.jsonl"
    logged = []

    n = recode_file(str(post), str(wl), {"r1": [], "r2": ["en"]}, language="my", framing="native",
                    dest_path=str(dest), log=logged.append, drop_truncated=False,
                    drop_missing_instance_lid=True)

    assert n == 1
    assert [r["id"] for r in _read_jsonl(dest)] == ["r2"]
    assert any("r1" in m for m in logged)


def test_recode_taxonomy_directory_drops_missing_instance_lid_rows(tmp_path):
    lmer_dir, wl_dir, _ = _taxonomy_fixture(tmp_path)
    lid = tmp_path / "partial.jsonl"
    _write_jsonl(lid, [{"sample_id": "Global MMLU Lite__m1__ar__q1", "predicted_lid": ["en"]},
                       {"sample_id": "Global MMLU Lite__m2__ar__q1", "predicted_lid": []}])

    total = recode_taxonomy_directory(str(lmer_dir), str(wl_dir), [str(lid)], str(tmp_path / "out"),
                                      log=lambda *_: None, drop_missing_instance_lid=True)

    assert total == 1
