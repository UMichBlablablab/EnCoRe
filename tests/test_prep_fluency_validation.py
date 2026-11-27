# test_prep_fluency_validation.py
#
# scripts/prep_fluency_validation.py turns a reference-scored code-switching
# dataset into the JSONL that `scripts/lid.py --task fluency` reads (rows with an
# `id` and a `thinking` field), keeping the dataset's own fluency score alongside
# as `reference_score` so scripts/analyze_fluency_validation.py can correlate the
# judge's scores against it.
#
# The SwitchLingua adapter is tested on small hand-written CSVs in the dataset's
# real column layout: `data_generation_result` is a Python-literal list of
# utterances and `fluency_result` a Python-literal dict holding `fluency_score`.
import json

import pandas as pd
import pytest

import prep_fluency_validation as pfv


def _row(utterances, score, first_language="Spanish"):
    return {
        "topic": "science",
        "first_language": first_language,
        "second_language": "English",
        "data_generation_result": repr(utterances),
        "fluency_result": repr({"fluency_score": score, "errors": [], "summary": "ok"}),
        "score": 8.5,
    }


def _write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


# 1. Parsing one SwitchLingua row.
def test_parse_text_joins_the_utterance_list_with_newlines():
    cell = repr(["El hueso fue descubierto. It's fascinating.", "Otro ejemplo, you know?"])

    assert pfv.parse_text(cell) == "El hueso fue descubierto. It's fascinating.\nOtro ejemplo, you know?"


def test_parse_text_accepts_a_bare_string():
    assert pfv.parse_text("Solo una frase with English.") == "Solo una frase with English."


@pytest.mark.parametrize("cell", ["[]", "", None, float("nan"), "['unterminated"])
def test_parse_text_returns_none_when_there_is_no_usable_text(cell):
    assert pfv.parse_text(cell) is None


def test_parse_reference_score_reads_fluency_score():
    assert pfv.parse_reference_score("{'fluency_score': 8, 'errors': [], 'summary': 'x'}") == 8


@pytest.mark.parametrize("cell", [
    "{'errors': []}",                 # no score key
    "{'fluency_score': 'high'}",      # non-numeric
    "{'fluency_score': 8",            # malformed literal
    "not a dict",
    None,
])
def test_parse_reference_score_returns_none_rather_than_guessing(cell):
    assert pfv.parse_reference_score(cell) is None


# 2. Loading a language file: unparseable rows are dropped and counted.
def test_load_switchlingua_language_drops_and_counts_bad_rows(tmp_path):
    path = _write_csv(tmp_path / "Spanish_eng.csv", [
        _row(["uno one"], 8),
        {**_row(["dos two"], 7), "fluency_result": "{'errors': []}"},
        {**_row(["tres three"], 9), "data_generation_result": "[]"},
        _row(["cuatro four"], 6),
    ])

    records, n_dropped = pfv.load_switchlingua_language(path, "es")

    assert n_dropped == 2
    assert [r["thinking"] for r in records] == ["uno one", "cuatro four"]
    assert [r["reference_score"] for r in records] == [8, 6]


def test_load_switchlingua_language_record_schema(tmp_path):
    path = _write_csv(tmp_path / "Spanish_eng.csv", [_row(["uno one"], 8), _row(["dos two"], 7)])

    records, _ = pfv.load_switchlingua_language(path, "es")

    assert records[1] == {
        "id": "switchlingua__es__1",
        "thinking": "dos two",
        "language": "es",
        "reference_score": 7,
        "reference_source": "switchlingua",
        "source_file": path,
    }


def test_ids_use_the_source_row_number_and_contain_no_slash(tmp_path):
    # lid.py makedirs(dirname(id)) for every row, so ids must not contain "/".
    # The row number is the position in the source CSV, so an id still points at
    # the same source row when earlier rows were dropped.
    path = _write_csv(tmp_path / "Spanish_eng.csv", [
        {**_row(["malo"], 8), "fluency_result": "garbage"},
        _row(["bueno good"], 8),
    ])

    records, _ = pfv.load_switchlingua_language(path, "es")

    assert [r["id"] for r in records] == ["switchlingua__es__1"]
    assert "/" not in records[0]["id"]


# 3. Sampling.
def _records(scores):
    return [{"id": f"r{i}", "reference_score": s} for i, s in enumerate(scores)]


def test_sample_records_is_seeded_and_sized():
    records = _records([8] * 50)

    a = pfv.sample_records(records, n=10, seed=0)
    b = pfv.sample_records(records, n=10, seed=0)
    c = pfv.sample_records(records, n=10, seed=1)

    assert len(a) == 10
    assert len({r["id"] for r in a}) == 10
    assert a == b
    assert a != c


def test_sample_records_returns_everything_when_n_exceeds_the_pool():
    records = _records([8, 7, 9])

    assert sorted(r["id"] for r in pfv.sample_records(records, n=10, seed=0)) == ["r0", "r1", "r2"]


def test_sample_records_balance_scores_spreads_across_score_levels():
    # 90 rows at 8, 5 at 3, 5 at 10: a plain sample of 15 is nearly all 8s; a
    # balanced one takes every rare-level row and fills the rest from the 8s.
    records = _records([8] * 90 + [3] * 5 + [10] * 5)

    sample = pfv.sample_records(records, n=15, seed=0, balance_scores=True)
    counts = pd.Series([r["reference_score"] for r in sample]).value_counts().to_dict()

    assert len(sample) == 15
    assert counts == {8: 5, 3: 5, 10: 5}


def test_sample_records_balance_scores_redistributes_unused_quota():
    # Level 3 has only 2 rows, so its unused share goes to the other levels.
    records = _records([8] * 50 + [3] * 2 + [10] * 50)

    sample = pfv.sample_records(records, n=12, seed=0, balance_scores=True)
    counts = pd.Series([r["reference_score"] for r in sample]).value_counts().to_dict()

    assert counts == {3: 2, 8: 5, 10: 5}


# 4. End to end.
def _dataset_dir(tmp_path, filenames=None):
    filenames = filenames or pfv.SWITCHLINGUA_FILES
    data_dir = tmp_path / "switchlingua"
    data_dir.mkdir()
    for code, name in filenames.items():
        _write_csv(data_dir / name, [_row([f"{code} texto {i} with English"], 5 + i % 5) for i in range(20)])
    return str(data_dir)


def test_switchlingua_files_cover_the_ten_validation_languages():
    assert sorted(pfv.SWITCHLINGUA_FILES) == ["ar", "de", "es", "fr", "hi", "it", "ja", "ko", "ru", "zh"]
    assert pfv.SWITCHLINGUA_FILES["it"] == "Italian_eng.csv"
    assert pfv.SWITCHLINGUA_FILES["de"] == "German_Eng.csv"   # not German_French.csv
    assert pfv.SWITCHLINGUA_FILES["zh"] == "Chinese_eng.csv"  # Mandarin, not Can_Eng.csv


def test_main_writes_n_per_language_rows(tmp_path):
    out = tmp_path / "out" / "judge-input.jsonl"

    pfv.main(["--data-dir", _dataset_dir(tmp_path), "--output", str(out), "--n-per-language", "4"])

    rows = _read_jsonl(out)
    assert len(rows) == len(pfv.SWITCHLINGUA_FILES) * 4
    assert pd.Series([r["language"] for r in rows]).value_counts().to_dict() == {c: 4 for c in pfv.SWITCHLINGUA_FILES}
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(set(r) == {"id", "thinking", "language", "reference_score", "reference_source", "source_file"}
               for r in rows)


def test_main_languages_flag_restricts_the_languages(tmp_path):
    out = tmp_path / "judge-input.jsonl"

    pfv.main(["--data-dir", _dataset_dir(tmp_path), "--output", str(out), "--n-per-language", "3",
              "--languages", "es", "hi"])

    assert sorted({r["language"] for r in _read_jsonl(out)}) == ["es", "hi"]


def test_main_accepts_italian(tmp_path):
    out = tmp_path / "judge-input.jsonl"
    data_dir = _dataset_dir(tmp_path, {"it": "Italian_eng.csv"})

    pfv.main(["--data-dir", data_dir, "--output", str(out), "--n-per-language", "3", "--languages", "it"])

    rows = _read_jsonl(out)
    assert len(rows) == 3
    assert all(r["language"] == "it" for r in rows)
    assert all(r["id"].startswith("switchlingua__it__") for r in rows)
    assert all(r["source_file"].endswith("Italian_eng.csv") for r in rows)


def test_main_refuses_to_overwrite_an_existing_output(tmp_path):
    out = tmp_path / "judge-input.jsonl"
    out.write_text("precious\n")

    with pytest.raises(SystemExit) as excinfo:
        pfv.main(["--data-dir", _dataset_dir(tmp_path), "--output", str(out)])

    assert "Refusing to overwrite" in str(excinfo.value)
    assert out.read_text() == "precious\n"


def test_main_reports_score_distribution_and_dropped_rows(tmp_path, capsys):
    out = tmp_path / "judge-input.jsonl"

    pfv.main(["--data-dir", _dataset_dir(tmp_path), "--output", str(out), "--n-per-language", "5",
              "--languages", "es"])

    printed = capsys.readouterr().out
    assert "es" in printed
    assert "dropped" in printed
    assert "reference_score" in printed
