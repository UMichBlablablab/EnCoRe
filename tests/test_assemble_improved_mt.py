# test_assemble_improved_mt.py
#
# Characterization tests for scripts/assemble_improved_mt.py, the step that turns
# sentence-level Apertus `improve_mt_rr` outputs (improved-mt-rr-outputs.jsonl) back
# into one record per sample. The Swahili Gemma pipeline (see README, "Swahili MT
# post-processing") depends on two behaviours that had no coverage:
#   1. stripping the boilerplate Apertus prepends to its Swahili refinements, and
#   2. falling back to the original MT sentence when a refinement looks like the
#      model talking about the task instead of translating (too long, or mentions
#      "translation"/"note"/"sorry" when the source MT did not).
import json

import pytest

import assemble_improved_mt


def _rec(sample_id, idx, mt, improved, original="Good morning"):
    return {
        "sample_id": sample_id,
        "sentence_idx": idx,
        "original_sentence": original,
        "mt_sentence": mt,
        "improved_mt_prompt": "unused",
        "improved_mt_output": improved,
    }


def _assemble(tmp_path, records):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    assemble_improved_mt.main(str(src), str(dst))
    return [json.loads(line) for line in dst.read_text().splitlines()]


@pytest.mark.parametrize("improved", [
    "Hapa ni tafsiri bora zaidi kwa Kiswahili: Habari ya asubuhi",
    "Tafsiri bora: Habari ya asubuhi",
    "Tafsiri bora zaidi kwa Kiswahili: Habari ya asubuhi",
])
def test_swahili_boilerplate_prefix_is_stripped(tmp_path, improved):
    out = _assemble(tmp_path, [_rec("a/test/1", 0, "Habari asubuhi", improved)])

    assert out[0]["improved_mt_txt"] == "Habari ya asubuhi"


def test_refinement_more_than_twice_as_long_falls_back_to_mt(tmp_path):
    mt = "Habari asubuhi"  # 2 words
    improved = "Habari ya asubuhi kwako rafiki yangu mpendwa sana"  # 8 words, no trigger words

    out = _assemble(tmp_path, [_rec("a/test/1", 0, mt, improved)])

    assert out[0]["improved_mt_txt"] == mt


@pytest.mark.parametrize("trigger", ["translation", "note", "sorry"])
def test_refinement_introducing_meta_word_falls_back_to_mt(tmp_path, trigger):
    mt = "Habari ya asubuhi"  # 3 words
    improved = f"Habari {trigger} asubuhi"  # not >2x longer, only the trigger differs

    out = _assemble(tmp_path, [_rec("a/test/1", 0, mt, improved)])

    assert out[0]["improved_mt_txt"] == mt


def test_meta_word_already_in_mt_is_not_rejected(tmp_path):
    mt = "Habari ya translation"
    improved = "Habari nzuri translation"

    out = _assemble(tmp_path, [_rec("a/test/1", 0, mt, improved)])

    assert out[0]["improved_mt_txt"] == improved


def test_sentences_are_reassembled_in_order_and_formatting_rows_kept(tmp_path):
    records = [
        _rec("a/test/1", 2, "Usiku mwema", "Usiku mwema sana", original="Good night"),
        {"sample_id": "a/test/1", "sentence_idx": 1, "formatting": ""},
        _rec("a/test/1", 0, "Habari asubuhi", "Habari ya asubuhi", original="Good morning"),
        _rec("b/test/2", 0, "Asante", "Asante sana", original="Thanks"),
    ]

    out = {r["sample_id"]: r for r in _assemble(tmp_path, records)}

    assert out["a/test/1"]["improved_mt_txt"] == "Habari ya asubuhi\n\nUsiku mwema sana"
    assert out["a/test/1"]["mt_txt"] == "Habari asubuhi\n\nUsiku mwema"
    assert out["a/test/1"]["original_txt"] == "Good morning\n\nGood night"
    assert out["b/test/2"]["improved_mt_txt"] == "Asante sana"
