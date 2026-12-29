# Covers scripts/build_response_table.py, which writes one row per ENCORE test-set response (all
# 84,600, invalid ones included) with its validity status and the number of tokens it generated.

import csv
import json

import pytest

from build_response_table import (
    FIELDS,
    count_tokens,
    count_tokens_batch,
    main,
    response_record,
    short_model,
)


class WordTok:
    """Fake tokenizer: one token per whitespace word."""

    def __call__(self, text, add_special_tokens=False):
        class R:
            pass
        r = R()
        r.input_ids = text.split()
        return r


def _mmlu(content="<think>a b c</think> \\boxed{A}", pred_letter="A", **kw):
    row = {"id": "q/test/1", "model": "Qwen/Qwen3-8B",
           "condition": "Base reasoning model", "language": "sw",
           "content": content, "correct": "True", "pred_letter": pred_letter}
    row.update(kw)
    return row


def test_short_model_strips_org():
    assert short_model("microsoft/Phi-4-reasoning") == "Phi-4-reasoning"
    assert short_model("Qwen3-8B") == "Qwen3-8B"


def test_count_tokens_splits_reasoning_and_answer():
    n = count_tokens("<think>a b c</think> d e", WordTok())
    assert n["gen_tokens"] == 5
    assert n["think_tokens"] == 3
    assert n["answer_tokens"] == 2


def test_count_tokens_truncated_has_no_answer():
    n = count_tokens("<think>a b c d", WordTok())
    assert n["think_tokens"] == 4
    assert n["answer_tokens"] == 0


class BatchWordTok(WordTok):
    """Also accepts a list of strings, like a HF fast tokenizer."""

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, list):
            class R:
                pass
            r = R()
            r.input_ids = [t.split() for t in text]
            return r
        return super().__call__(text, add_special_tokens)


def test_count_tokens_batch_matches_one_at_a_time():
    contents = ["<think>a b c</think> d e", "<think>a b c d", None, "", "<think> </think>x"]
    tok = BatchWordTok()
    assert count_tokens_batch(contents, tok) == [count_tokens(c, tok) for c in contents]


def test_count_tokens_empty_content():
    n = count_tokens(None, WordTok())
    assert n == {"gen_tokens": 0, "think_tokens": 0, "answer_tokens": 0}


def test_record_valid_mmlu():
    r = response_record(_mmlu(), "global-mmlu", WordTok())
    assert r["invalid"] == 0 and r["invalid_reason"] == ""
    assert r["truncated"] == 0 and r["correct"] == 1
    assert r["model"] == "Qwen3-8B" and r["dataset"] == "global-mmlu"
    assert r["think_tokens"] == 3
    assert set(r) == set(FIELDS)


def test_record_truncated_is_invalid_even_if_correct():
    r = response_record(_mmlu(content="<think>a b c", correct="True"), "global-mmlu", WordTok())
    assert r["invalid"] == 1 and r["invalid_reason"] == "truncated"
    assert r["truncated"] == 1
    assert r["correct_strict"] == 0


def test_record_unparsed_mmlu():
    r = response_record(_mmlu(pred_letter=None, correct="False"), "global-mmlu", WordTok())
    assert r["invalid"] == 1 and r["invalid_reason"] == "unparsed"
    assert r["truncated"] == 0


def test_record_empty_reasoning_flag():
    r = response_record(_mmlu(content="<think>\n</think> A"), "global-mmlu", WordTok())
    assert r["empty_reasoning"] == 1 and r["invalid"] == 0


def test_record_piqa_uses_lookup():
    row = _mmlu(content="<think>x</think> A", id="7")
    row.pop("pred_letter")
    key = ("Base reasoning model", "sw", "Qwen3-8B", "7")
    r = response_record(row, "global-piqa", WordTok(), piqa_lookup={key: False})
    assert r["invalid_reason"] == "unparsed"


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_main_writes_table_and_refuses_overwrite(tmp_path, monkeypatch):
    mdir = tmp_path / "mmlu"
    mdir.mkdir()
    _write(mdir / "base-sw-Qwen3-8B-test-v13-post.jsonl",
           [_mmlu(), _mmlu(id="q/test/2", content="<think>a")])
    out = tmp_path / "table.csv"
    import build_response_table as brt
    monkeypatch.setattr(brt, "load_tokenizer", lambda model, cache_dir: BatchWordTok())
    main(["--mmlu-dir", str(mdir), "--out", str(out)])
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert [r["invalid_reason"] for r in rows] == ["", "truncated"]
    assert rows[0]["file"] == "base-sw-Qwen3-8B-test-v13-post.jsonl"
    with pytest.raises(SystemExit):
        main(["--mmlu-dir", str(mdir), "--out", str(out)])
