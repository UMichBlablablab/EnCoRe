# test_rescore_mmlu_prox_taxonomy.py
#
# Covers scripts/rescore_mmlu_prox_taxonomy.py. Every MMLU ProX Lite row in
# taxonomy-lmer/ has correct=False because scripts/ingest_data.py stored the answer
# key as a stringified pandas Series ("382    J\nName: answer, dtype: object"), which
# the original scorer compared to a single letter. The re-score takes the gold
# letter from li-lab/MMLU-ProX-Lite (by question_id), cross-checks it against the
# letter embedded in that string, and re-parses the model's answer with
# answer_parsing.parse_mmlu_prox_letter().

import json
import os

import pytest

from rescore_mmlu_prox_taxonomy import (
    reference_letter_from_series_str,
    rescore_lmer_rows,
    rescore_directory,
)

PROX = "MMLU ProX Lite__gemma-3-4b-it__ar__{}"


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _read_jsonl(path):
    with open(str(path)) as f:
        return [json.loads(line) for line in f if line.strip()]


def _series(rowidx, letter):
    return "{}    {}\nName: answer, dtype: object".format(rowidx, letter)


# --- reference_letter_from_series_str ------------------------------------------

def test_reference_letter_from_series_str_extracts_letter():
    assert reference_letter_from_series_str(_series(382, "J")) == "J"
    assert reference_letter_from_series_str(_series(0, "a")) == "A"


def test_reference_letter_from_series_str_none_for_other_formats():
    assert reference_letter_from_series_str("J") is None
    assert reference_letter_from_series_str(None) is None


# --- rescore_lmer_rows -----------------------------------------------------------

def _scored(qid, answer, ref_letter):
    return {"answer": answer, "reference": _series(7, ref_letter)}


def test_rescore_marks_correct_and_incorrect_prox_rows():
    rows = [
        {"id": PROX.format(452), "language": "ar", "correct": False},
        {"id": PROX.format(10), "language": "ar", "correct": False},
    ]
    scored = {
        PROX.format(452): _scored(452, "\n\nالإجابة هي (J).", "J"),
        PROX.format(10): _scored(10, "\n\nالإجابة هي (C).", "E"),
    }
    gold = {"ar": {452: "J", 10: "E"}}

    out = rescore_lmer_rows(rows, scored, gold)

    assert [r["correct"] for r in out] == [True, False]
    assert out[0]["pred_letter"] == "J" and out[0]["gold_letter"] == "J"
    assert out[1]["pred_letter"] == "C" and out[1]["gold_letter"] == "E"
    assert all(r["correct_original"] is False and r["rescored_mmlu_prox"] is True for r in out)


def test_rescore_unparsed_answer_is_incorrect():
    rows = [{"id": PROX.format(1), "language": "ar", "correct": False}]
    scored = {PROX.format(1): _scored(1, "no answer given", "B")}

    out = rescore_lmer_rows(rows, scored, {"ar": {1: "B"}})

    assert out[0]["correct"] is False
    assert out[0]["pred_letter"] is None


def test_rescore_leaves_non_prox_rows_untouched():
    row = {"id": "Global MMLU Lite__m__ar__astronomy/test/5", "language": "ar", "correct": True, "cmi": 1.5}

    out = rescore_lmer_rows([row], {}, {})

    assert out == [row]
    assert "rescored_mmlu_prox" not in out[0]


def test_rescore_raises_when_gold_disagrees_with_stored_reference():
    rows = [{"id": PROX.format(452), "language": "ar", "correct": False}]
    scored = {PROX.format(452): _scored(452, "الإجابة هي (J)", "C")}

    with pytest.raises(ValueError, match="452"):
        rescore_lmer_rows(rows, scored, {"ar": {452: "J"}})


def test_rescore_raises_when_answer_missing_from_scored_file():
    rows = [{"id": PROX.format(452), "language": "ar", "correct": False}]

    with pytest.raises(ValueError, match="452"):
        rescore_lmer_rows(rows, {}, {"ar": {452: "J"}})


def test_rescore_raises_when_question_id_not_in_gold():
    rows = [{"id": PROX.format(999), "language": "ar", "correct": False}]
    scored = {PROX.format(999): _scored(999, "الإجابة هي (J)", "J")}

    with pytest.raises(ValueError, match="999"):
        rescore_lmer_rows(rows, scored, {"ar": {452: "J"}})


# --- rescore_directory -----------------------------------------------------------

def _fixture(tmp_path):
    lmer_dir = tmp_path / "taxonomy-lmer"
    scored_dir = tmp_path / "fluency_output"
    _write_jsonl(lmer_dir / "ar-scored-lmer.jsonl", [
        {"id": PROX.format(452), "language": "ar", "correct": False},
        {"id": "UniMoral__m__ar__RQ1_1", "language": "ar", "correct": True},
    ])
    _write_jsonl(scored_dir / "ar-scored.jsonl", [
        {"id": PROX.format(452), "answer": "الإجابة هي (J)", "reference": _series(382, "J")},
        {"id": "UniMoral__m__ar__RQ1_1", "answer": "(b)", "reference": "['1']"},
    ])
    _write_jsonl(lmer_dir / "yo-scored-lmer.jsonl", [
        {"id": "Global MMLU Lite__m__yo__q", "language": "yo", "correct": False},
    ])
    _write_jsonl(scored_dir / "yo-scored.jsonl", [
        {"id": "Global MMLU Lite__m__yo__q", "answer": "x", "reference": "A"},
    ])
    return lmer_dir, scored_dir


def test_rescore_directory_writes_every_language(tmp_path):
    lmer_dir, scored_dir = _fixture(tmp_path)
    out_dir = tmp_path / "out"
    loaded = []

    def gold_loader(lang):
        loaded.append(lang)
        return {452: "J"}

    total = rescore_directory(str(lmer_dir), str(scored_dir), str(out_dir), gold_loader=gold_loader,
                              log=lambda *_: None)

    assert total == 3
    ar = _read_jsonl(out_dir / "ar-scored-lmer.jsonl")
    assert ar[0]["correct"] is True
    assert ar[1] == {"id": "UniMoral__m__ar__RQ1_1", "language": "ar", "correct": True}
    assert _read_jsonl(out_dir / "yo-scored-lmer.jsonl") == [
        {"id": "Global MMLU Lite__m__yo__q", "language": "yo", "correct": False}]
    assert loaded == ["ar"]  # gold only loaded for languages that have ProX rows


def test_rescore_directory_never_overwrites(tmp_path):
    lmer_dir, scored_dir = _fixture(tmp_path)
    out_dir = tmp_path / "out"
    _write_jsonl(out_dir / "ar-scored-lmer.jsonl", [{"sentinel": 1}])

    total = rescore_directory(str(lmer_dir), str(scored_dir), str(out_dir), gold_loader=lambda lang: {452: "J"},
                              log=lambda *_: None)

    assert total == 1  # only yo written
    assert _read_jsonl(out_dir / "ar-scored-lmer.jsonl") == [{"sentinel": 1}]


def test_rescore_directory_leaves_no_file_on_error(tmp_path):
    lmer_dir, scored_dir = _fixture(tmp_path)
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError):
        rescore_directory(str(lmer_dir), str(scored_dir), str(out_dir), gold_loader=lambda lang: {452: "C"},
                          log=lambda *_: None)

    assert not (out_dir / "ar-scored-lmer.jsonl").exists()
    assert not (out_dir / "ar-scored-lmer.jsonl.tmp").exists()


# --- SFT-parser fallback (parse_mmlu_letter when the suffix regex finds nothing) --

def test_rescore_suffix_match_is_recorded_as_suffix():
    rows = [{"id": PROX.format(452), "language": "ar", "correct": False}]
    scored = {PROX.format(452): _scored(452, "الإجابة هي (J)", "J")}

    out = rescore_lmer_rows(rows, scored, {"ar": {452: "J"}})

    assert out[0]["pred_source"] == "suffix"


def test_rescore_falls_back_to_sft_parser_when_suffix_absent():
    rows = [{"id": PROX.format(1), "language": "ar", "correct": False},
            {"id": PROX.format(2), "language": "ar", "correct": False}]
    scored = {PROX.format(1): _scored(1, "reasoning...\n\n**Answer: (B)**", "B"),
              PROX.format(2): _scored(2, "so \\boxed{D}", "C")}

    out = rescore_lmer_rows(rows, scored, {"ar": {1: "B", 2: "C"}})

    assert [r["pred_letter"] for r in out] == ["B", "D"]
    assert [r["pred_source"] for r in out] == ["fallback", "fallback"]
    assert [r["correct"] for r in out] == [True, False]


def test_rescore_unparsed_by_both_has_no_source():
    rows = [{"id": PROX.format(1), "language": "ar", "correct": False}]
    scored = {PROX.format(1): _scored(1, "no answer given", "B")}

    out = rescore_lmer_rows(rows, scored, {"ar": {1: "B"}})

    assert out[0]["pred_letter"] is None and out[0]["pred_source"] is None
