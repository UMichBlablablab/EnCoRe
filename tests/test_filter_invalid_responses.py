# Covers scripts/filter_invalid_responses.py, which writes copies of the ENCORE postprocessed
# directories with invalid responses removed, for the ARR-revision "valid responses only"
# sensitivity reruns.

import csv
import json

import pytest

from filter_invalid_responses import (
    invalid_reason,
    load_piqa_parsed_lookup,
    piqa_key,
    main,
)


def _mmlu(content="<think>x</think>\\boxed{A}", pred_letter="A", **kw):
    row = {"id": "q/test/1", "model": "Qwen/Qwen3-8B",
           "condition": "Base reasoning model", "language": "sw",
           "content": content, "correct": True, "pred_letter": pred_letter,
           "pred_source": "boxed"}
    row.update(kw)
    return row


def _piqa(content="<think>x</think>A", **kw):
    row = {"id": "7", "model": "Qwen/Qwen3-8B",
           "condition": "Base reasoning model", "language": "sw",
           "content": content, "correct": True}
    row.update(kw)
    return row


def test_valid_mmlu_row():
    assert invalid_reason(_mmlu(), "global-mmlu") is None


def test_truncated_mmlu_row():
    r = _mmlu(content="<think>never ends", pred_letter=None,
              pred_source="no_thinking_terminator")
    assert invalid_reason(r, "global-mmlu") == "truncated"


def test_unparsed_mmlu_row():
    r = _mmlu(pred_letter=None, pred_source="boxed_unparsed", correct=False)
    assert invalid_reason(r, "global-mmlu") == "unparsed"


def test_mmlu_row_without_content_uses_pred_source():
    r = _mmlu(pred_letter=None, pred_source="no_thinking_terminator")
    del r["content"]
    assert invalid_reason(r, "global-mmlu") == "truncated"


def test_valid_piqa_row():
    lookup = {piqa_key(_piqa()): True}
    assert invalid_reason(_piqa(), "global-piqa", lookup) is None


def test_truncated_piqa_row_even_if_parsed_and_correct():
    r = _piqa(content="<think>never ends ... A")
    lookup = {piqa_key(r): True}
    assert invalid_reason(r, "global-piqa", lookup) == "truncated"


def test_unparsed_piqa_row():
    r = _piqa(correct=False)
    lookup = {piqa_key(r): False}
    assert invalid_reason(r, "global-piqa", lookup) == "unparsed"


def test_piqa_row_missing_from_lookup_raises():
    with pytest.raises(KeyError):
        invalid_reason(_piqa(), "global-piqa", {})


def test_load_piqa_parsed_lookup(tmp_path):
    p = tmp_path / "items.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "condition_label", "language", "model", "item_id", "parsed"])
        w.writerow(["baseline", "Base reasoning model", "sw", "Qwen3-8B", "7", "True"])
        w.writerow(["baseline", "Base reasoning model", "sw", "Qwen3-8B", "8", "False"])
    lookup = load_piqa_parsed_lookup(str(p))
    assert lookup[piqa_key(_piqa(id="7"))] is True
    assert lookup[piqa_key(_piqa(id="8"))] is False


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def test_main_filters_mmlu_and_writes_audit(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    rows = [_mmlu(id="a"),
            _mmlu(id="b", content="<think>cut", pred_letter=None,
                  pred_source="no_thinking_terminator"),
            _mmlu(id="c", pred_letter=None, pred_source=None)]
    _write_jsonl(in_dir / "x-post.jsonl", rows)
    out_dir = tmp_path / "out"; audit = tmp_path / "audit.csv"
    main(["--dataset", "global-mmlu", "--in-dir", str(in_dir),
          "--out-dir", str(out_dir), "--audit", str(audit)])
    kept = _read_jsonl(out_dir / "x-post.jsonl")
    assert [r["id"] for r in kept] == ["a"]
    with open(audit) as f:
        a = list(csv.DictReader(f))
    assert a[0]["file"] == "x-post.jsonl"
    assert (a[0]["n_in"], a[0]["n_kept"], a[0]["n_truncated"], a[0]["n_unparsed"]) == ("3", "1", "1", "1")
    assert len(_read_jsonl(in_dir / "x-post.jsonl")) == 3


def test_main_piqa_uses_items_csv(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    _write_jsonl(in_dir / "y-post.jsonl", [_piqa(id="7"), _piqa(id="8", correct=False)])
    items = tmp_path / "items.csv"
    with open(items, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition_label", "language", "model", "item_id", "parsed"])
        w.writerow(["Base reasoning model", "sw", "Qwen3-8B", "7", "True"])
        w.writerow(["Base reasoning model", "sw", "Qwen3-8B", "8", "False"])
    out_dir = tmp_path / "out"
    main(["--dataset", "global-piqa", "--in-dir", str(in_dir), "--out-dir", str(out_dir),
          "--piqa-items", str(items), "--audit", str(tmp_path / "audit.csv")])
    assert [r["id"] for r in _read_jsonl(out_dir / "y-post.jsonl")] == ["7"]


def test_main_skips_existing_outputs_and_refuses_existing_audit(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    _write_jsonl(in_dir / "x-post.jsonl", [_mmlu(id="a")])
    out_dir = tmp_path / "out"; out_dir.mkdir()
    _write_jsonl(out_dir / "x-post.jsonl", [_mmlu(id="sentinel")])
    main(["--dataset", "global-mmlu", "--in-dir", str(in_dir),
          "--out-dir", str(out_dir), "--audit", str(tmp_path / "audit.csv")])
    assert [r["id"] for r in _read_jsonl(out_dir / "x-post.jsonl")] == ["sentinel"]
    with pytest.raises(SystemExit):
        main(["--dataset", "global-mmlu", "--in-dir", str(in_dir),
              "--out-dir", str(out_dir), "--audit", str(tmp_path / "audit.csv")])


def test_main_rejects_out_dir_equal_to_in_dir(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    _write_jsonl(in_dir / "x-post.jsonl", [_mmlu()])
    with pytest.raises(SystemExit):
        main(["--dataset", "global-mmlu", "--in-dir", str(in_dir),
              "--out-dir", str(in_dir), "--audit", str(tmp_path / "audit.csv")])


from filter_invalid_responses import load_piqa_raw_lookup


def _write_raw(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(r + "\n")


def test_load_piqa_raw_lookup_null_and_nan_are_unparsed(tmp_path):
    raw = tmp_path / "strategic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-x.jsonl"
    _write_raw(raw, ['{"id": "1", "correct": true}', '{"id": "2", "correct": false}',
                     '{"id": "3", "correct": null}', '{"id": "4", "correct": NaN}'])
    lookup = load_piqa_raw_lookup([str(raw)])
    by_id = lookup["strategic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-x-post.jsonl"]
    assert by_id == {"1": True, "2": True, "3": False, "4": False}


def test_load_piqa_raw_lookup_rejects_duplicate_names(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    _write_raw(tmp_path / "a" / "x.jsonl", ['{"id": "1", "correct": true}'])
    _write_raw(tmp_path / "b" / "x.jsonl", ['{"id": "1", "correct": true}'])
    with pytest.raises(ValueError):
        load_piqa_raw_lookup([str(tmp_path / "a" / "x.jsonl"), str(tmp_path / "b" / "x.jsonl")])


def test_invalid_reason_piqa_falls_back_to_raw_lookup():
    r = _piqa(id="9", correct=False)
    assert invalid_reason(r, "global-piqa", {}, raw_by_id={"9": False}) == "unparsed"
    assert invalid_reason(r, "global-piqa", {}, raw_by_id={"9": True}) is None
    with pytest.raises(KeyError):
        invalid_reason(r, "global-piqa", {}, raw_by_id={"10": True})


def test_items_table_takes_precedence_over_raw():
    r = _piqa(id="7")
    assert invalid_reason(r, "global-piqa", {piqa_key(r): True}, raw_by_id={"7": False}) is None


def test_main_piqa_raw_glob_and_symlinked_input(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    _write_jsonl(src / "base-sw-post.jsonl", [_piqa(id="7"), _piqa(id="8", correct=False)])
    in_dir = tmp_path / "in"; in_dir.mkdir()
    (in_dir / "base-sw-post.jsonl").symlink_to(src / "base-sw-post.jsonl")
    gemma_cond = "Fine-tune for reasoning in English (Gemma demonstrations)"
    _write_jsonl(in_dir / "langbridge-sw-gemma-post.jsonl",
                 [_piqa(id="1", condition=gemma_cond), _piqa(id="2", condition=gemma_cond)])
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    _write_raw(raw_dir / "langbridge-sw-gemma.jsonl",
               ['{"id": "1", "correct": true}', '{"id": "2", "correct": NaN}'])
    items = tmp_path / "items.csv"
    with open(items, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition_label", "language", "model", "item_id", "parsed"])
        w.writerow(["Base reasoning model", "sw", "Qwen3-8B", "7", "True"])
        w.writerow(["Base reasoning model", "sw", "Qwen3-8B", "8", "False"])
    out_dir = tmp_path / "out"; audit = tmp_path / "audit.csv"
    main(["--dataset", "global-piqa", "--in-dir", str(in_dir), "--out-dir", str(out_dir),
          "--piqa-items", str(items), "--piqa-raw", str(raw_dir / "*.jsonl"),
          "--audit", str(audit)])
    assert [r["id"] for r in _read_jsonl(out_dir / "base-sw-post.jsonl")] == ["7"]
    assert [r["id"] for r in _read_jsonl(out_dir / "langbridge-sw-gemma-post.jsonl")] == ["1"]
    assert not (out_dir / "base-sw-post.jsonl").is_symlink()
    assert len(_read_jsonl(src / "base-sw-post.jsonl")) == 2


def test_main_piqa_accepts_raw_without_items(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    _write_jsonl(in_dir / "g-post.jsonl", [_piqa(id="1")])
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    _write_raw(raw_dir / "g.jsonl", ['{"id": "1", "correct": false}'])
    out_dir = tmp_path / "out"
    main(["--dataset", "global-piqa", "--in-dir", str(in_dir), "--out-dir", str(out_dir),
          "--piqa-raw", str(raw_dir / "*.jsonl"), "--audit", str(tmp_path / "a.csv")])
    assert [r["id"] for r in _read_jsonl(out_dir / "g-post.jsonl")] == ["1"]


def test_main_piqa_raw_glob_matching_nothing_is_an_error(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    _write_jsonl(in_dir / "g-post.jsonl", [_piqa(id="1")])
    with pytest.raises(SystemExit):
        main(["--dataset", "global-piqa", "--in-dir", str(in_dir), "--out-dir",
              str(tmp_path / "out"), "--piqa-raw", str(tmp_path / "nope" / "*.jsonl"),
              "--audit", str(tmp_path / "a.csv")])


def _tax(row_id, **kw):
    row = {"id": row_id, "model": "Qwen3-8B", "language": "hi",
           "content": "thinking only, no closing tag", "correct": True}
    row.update(kw)
    return row


def test_taxonomy_thinking_only_content_is_not_truncated():
    assert invalid_reason(_tax("Global MMLU Lite__Qwen3-8B__hi__1", pred_letter="A"),
                          "taxonomy") is None


def test_taxonomy_mmlu_unparsed():
    assert invalid_reason(_tax("Global MMLU Lite__Qwen3-8B__hi__1", pred_letter=None),
                          "taxonomy") == "unparsed"
    assert invalid_reason(_tax("MMLU ProX Lite__Qwen3-8B__hi__2", pred_letter=None),
                          "taxonomy") == "unparsed"
    assert invalid_reason(_tax("MMLU ProX Lite__Qwen3-8B__hi__2", pred_letter="J"),
                          "taxonomy") is None


def test_taxonomy_unimoral_rq1_to_rq3():
    for rq in ("RQ1", "RQ2", "RQ3"):
        rid = f"UniMoral__Qwen3-8B__hi__{rq}_12"
        assert invalid_reason(_tax(rid, pred_label="a"), "taxonomy") is None
        assert invalid_reason(_tax(rid, pred_label=None), "taxonomy") == "unparsed"


def test_taxonomy_unimoral_rq4_kept():
    assert invalid_reason(_tax("UniMoral__Qwen3-8B__hi__RQ4_5"), "taxonomy") is None


def test_taxonomy_missing_parse_field_raises():
    with pytest.raises(KeyError):
        invalid_reason(_tax("Global MMLU Lite__Qwen3-8B__hi__1"), "taxonomy")
    with pytest.raises(KeyError):
        invalid_reason(_tax("UniMoral__Qwen3-8B__hi__RQ2_1"), "taxonomy")
    with pytest.raises(ValueError):
        invalid_reason(_tax("SomethingElse__Qwen3-8B__hi__1", pred_letter="A"), "taxonomy")


def test_main_taxonomy(tmp_path):
    in_dir = tmp_path / "in"; in_dir.mkdir()
    _write_jsonl(in_dir / "hi-scored-lmer.jsonl", [
        _tax("Global MMLU Lite__Qwen3-8B__hi__1", pred_letter="A"),
        _tax("MMLU ProX Lite__Qwen3-8B__hi__2", pred_letter=None),
        _tax("UniMoral__Qwen3-8B__hi__RQ1_3", pred_label=None),
        _tax("UniMoral__Qwen3-8B__hi__RQ4_4")])
    out_dir = tmp_path / "out"; audit = tmp_path / "audit.csv"
    main(["--dataset", "taxonomy", "--in-dir", str(in_dir), "--out-dir", str(out_dir),
          "--audit", str(audit)])
    kept = _read_jsonl(out_dir / "hi-scored-lmer.jsonl")
    assert [r["id"].split("__")[0] + r["id"][-1] for r in kept] == ["Global MMLU Lite1", "UniMoral4"]
    with open(audit) as f:
        a = list(csv.DictReader(f))
    assert (a[0]["n_in"], a[0]["n_kept"], a[0]["n_truncated"], a[0]["n_unparsed"]) == ("4", "2", "0", "2")
