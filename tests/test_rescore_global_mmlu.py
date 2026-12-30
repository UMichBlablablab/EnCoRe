# Covers scripts/rescore_global_mmlu.py, which re-scores the Global MMLU `correct` field behind
# the paper's Section 4 with answer_parsing.parse_mmlu_letter_v2().

import json
import os

import pytest

from rescore_global_mmlu import (
    build_launcher_map,
    options_from_scored,
    rescore_directory,
    rescore_rows,
    transition_table,
)

MODEL = "Qwen/Qwen3-8B"


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _read_jsonl(path):
    with open(str(path)) as f:
        return [json.loads(line) for line in f if line.strip()]


def _scored(row_id, answer, reference, content=None, **extra):
    row = {"id": row_id, "answer": answer, "reference": reference, "language": "sw",
           "content": content if content is not None else "reasoning</think>" + answer,
           "option_a": "one", "option_b": "two", "option_c": "three", "option_d": "four"}
    row.update(extra)
    return row


def _post(row_id, correct, content=None, answer=""):
    return {"id": row_id, "correct": correct, "language": "sw", "model": MODEL,
            "content": content if content is not None else "reasoning</think>" + answer, "cmi": 1.5}


def _post_of(scored_row, correct):
    return _post(scored_row["id"], correct, content=scored_row["content"])


def _by_id(scored_rows):
    return {r["id"]: r for r in scored_rows}


def test_options_come_from_the_option_fields():
    assert options_from_scored(_scored("q/1", "", "A")) == {"A": "one", "B": "two", "C": "three", "D": "four"}


def test_options_fall_back_to_the_prompt_lines():
    scored = {"id": "q/1", "prompt": "The following are multiple choice questions.\nA question?\n"
                                     "(A) half your height\n(B) half your distance\n(C) your distance\n"
                                     "(D) more than your distance\nPlease reason step by step.\n"}
    assert options_from_scored(scored) == {"A": "half your height", "B": "half your distance",
                                           "C": "your distance", "D": "more than your distance"}


def test_rescore_sets_correct_and_audit_fields():
    scored = [_scored("q/1", r"\boxed{\text{C}}", "C"), _scored("q/2", r"\boxed{B}", "C")]
    rows = [_post("q/1", False, answer=r"\boxed{\text{C}}"), _post("q/2", True, answer=r"\boxed{B}")]
    out = rescore_rows(rows, _by_id(scored), MODEL)
    assert [r["correct"] for r in out] == [True, False]
    assert [r["correct_original"] for r in out] == [False, True]
    assert [r["pred_letter"] for r in out] == ["C", "B"]
    assert [r["gold_letter"] for r in out] == ["C", "C"]
    assert [r["pred_source"] for r in out] == ["boxed", "boxed"]
    assert all(r["rescored_global_mmlu"] is True for r in out)
    assert out[0]["cmi"] == 1.5
    assert rows[0]["correct"] is False and "pred_letter" not in rows[0]


def test_rescore_unparsed_answer_is_incorrect():
    scored = [_scored("q/1", r"\boxed{B, D}", "B"), _scored("q/2", "no idea at all", "A")]
    out = rescore_rows([_post_of(s, True) for s in scored], _by_id(scored), MODEL)
    assert [r["correct"] for r in out] == [False, False]
    assert [r["pred_letter"] for r in out] == [None, None]
    assert [r["pred_source"] for r in out] == ["boxed_unparsed", None]


def test_rescore_uses_option_text():
    scored = [_scored("q/1", r"\boxed{three}", "C")]
    out = rescore_rows([_post_of(scored[0], False)], _by_id(scored), MODEL)
    assert (out[0]["correct"], out[0]["pred_letter"], out[0]["pred_source"]) == (True, "C", "boxed_text")


def test_rescore_only_accepts_letters_a_to_d():
    scored = [_scored("q/1", "as shown in case (I) above", "A")]
    out = rescore_rows([_post_of(scored[0], True)], _by_id(scored), MODEL)
    assert out[0]["pred_letter"] is None and out[0]["correct"] is False


def test_rescore_truncated_generation_is_unparsed():
    content = "Let me think. The answer is (B). But wait, maybe"
    scored = [_scored("q/1", content, "B", content=content)]
    out = rescore_rows([_post("q/1", True, content=content)], _by_id(scored), MODEL)
    assert (out[0]["correct"], out[0]["pred_letter"], out[0]["pred_source"]) == (False, None, "no_thinking_terminator")


def test_rescore_string_correct_original_is_kept_verbatim():
    scored = [_scored("q/1", r"\boxed{A}", "A")]
    out = rescore_rows([dict(_post_of(scored[0], True), correct="nan")], _by_id(scored), MODEL)
    assert out[0]["correct_original"] == "nan" and out[0]["correct"] is True


def test_rescore_raises_for_a_row_with_no_scored_entry():
    with pytest.raises(ValueError, match="q/9"):
        rescore_rows([_post("q/9", True)], {}, MODEL)


def test_rescore_raises_for_a_gold_that_is_not_a_letter():
    scored = [_scored("q/1", r"\boxed{A}", "the nucleus")]
    with pytest.raises(ValueError, match="q/1"):
        rescore_rows([_post("q/1", True)], _by_id(scored), MODEL)


def test_rescore_raises_when_generation_differs_from_the_scored_file():
    scored = [_scored("q/1", r"\boxed{A}", "A", content="other</think>" r"\boxed{A}")]
    with pytest.raises(ValueError, match="q/1"):
        rescore_rows([_post("q/1", True, content="mine</think>" r"\boxed{B}")], _by_id(scored), MODEL)


def _launcher(path, calls):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "w") as f:
        f.write("#!/bin/bash\n")
        for scored_path, out_name, model in calls:
            f.write("python scripts/prep_lmer_data.py \\\n    {} \\\n    postprocessed-results-test/{} \\\n"
                    "    --model {} \\\n    --language sw\n\n".format(scored_path, out_name, model))


def test_build_launcher_map_keys_on_output_basename(tmp_path):
    _launcher(tmp_path / "prep-lmer" / "qwen" / "base.sh", [("/x/base-sw.jsonl", "base-sw-post.jsonl", MODEL)])
    _launcher(tmp_path / "prep-lmer" / "phi" / "mt.sh", [("/x/mt-sw.jsonl", "mt-sw-post.jsonl", "microsoft/Phi-4-reasoning")])
    mapping = build_launcher_map([str(tmp_path / "prep-lmer")])
    assert mapping["base-sw-post.jsonl"] == {"input_file": "/x/base-sw.jsonl", "model": MODEL}
    assert mapping["mt-sw-post.jsonl"]["model"] == "microsoft/Phi-4-reasoning"


def test_build_launcher_map_rejects_conflicting_inputs(tmp_path):
    _launcher(tmp_path / "prep-lmer" / "a.sh", [("/x/one.jsonl", "base-sw-post.jsonl", MODEL)])
    _launcher(tmp_path / "prep-lmer" / "b.sh", [("/x/two.jsonl", "base-sw-post.jsonl", MODEL)])
    with pytest.raises(ValueError, match="base-sw-post.jsonl"):
        build_launcher_map([str(tmp_path / "prep-lmer")])


def _fake_tree(tmp_path):
    scored_path = tmp_path / "shared" / "base-sw.jsonl"
    _write_jsonl(scored_path, [_scored("q/1", r"\boxed{\text{C}}", "C"), _scored("q/2", r"\boxed{B}", "C"),
                               _scored("q/3", "unused", "A")])
    in_dir = tmp_path / "post"
    _write_jsonl(in_dir / "base-sw-post.jsonl", [_post("q/1", False, answer=r"\boxed{\text{C}}"),
                                                 _post("q/2", True, answer=r"\boxed{B}")])
    return in_dir, {"base-sw-post.jsonl": {"input_file": str(scored_path), "model": MODEL}}


def test_rescore_directory_writes_same_ids_in_order(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    out_dir = tmp_path / "out"
    total = rescore_directory(str(in_dir), str(out_dir), mapping, log=lambda *_: None)
    out = _read_jsonl(out_dir / "base-sw-post.jsonl")
    assert total == 2
    assert [r["id"] for r in out] == ["q/1", "q/2"]
    assert [r["correct"] for r in out] == [True, False]
    assert not [n for n in os.listdir(str(out_dir)) if n.endswith(".tmp")]


def test_rescore_directory_leaves_inputs_untouched(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    before = open(str(in_dir / "base-sw-post.jsonl")).read()
    rescore_directory(str(in_dir), str(tmp_path / "out"), mapping, log=lambda *_: None)
    assert open(str(in_dir / "base-sw-post.jsonl")).read() == before


def test_rescore_directory_never_overwrites_an_existing_output(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    out_dir = tmp_path / "out"
    _write_jsonl(out_dir / "base-sw-post.jsonl", [{"sentinel": True}])
    total = rescore_directory(str(in_dir), str(out_dir), mapping, log=lambda *_: None)
    assert total == 0
    assert _read_jsonl(out_dir / "base-sw-post.jsonl") == [{"sentinel": True}]


def test_rescore_directory_is_idempotent(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    out_dir = tmp_path / "out"
    rescore_directory(str(in_dir), str(out_dir), mapping, log=lambda *_: None)
    first = open(str(out_dir / "base-sw-post.jsonl")).read()
    assert rescore_directory(str(in_dir), str(out_dir), mapping, log=lambda *_: None) == 0
    assert open(str(out_dir / "base-sw-post.jsonl")).read() == first


def test_rescore_directory_refuses_to_write_into_the_input_directory(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    with pytest.raises(ValueError, match="same directory"):
        rescore_directory(str(in_dir), str(in_dir), mapping, log=lambda *_: None)


def test_rescore_directory_errors_for_a_file_with_no_launcher_before_writing_anything(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    _write_jsonl(in_dir / "zz-orphan-post.jsonl", [_post("q/1", True)])
    out_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="zz-orphan-post.jsonl"):
        rescore_directory(str(in_dir), str(out_dir), mapping, log=lambda *_: None)
    assert not os.path.exists(str(out_dir)) or os.listdir(str(out_dir)) == []


def test_rescore_directory_round_trips_nan_metrics(tmp_path):
    in_dir, mapping = _fake_tree(tmp_path)
    rows = _read_jsonl(in_dir / "base-sw-post.jsonl")
    rows[0]["memory"] = float("nan")
    _write_jsonl(in_dir / "base-sw-post.jsonl", rows)
    rescore_directory(str(in_dir), str(tmp_path / "out"), mapping, log=lambda *_: None)
    out = _read_jsonl(tmp_path / "out" / "base-sw-post.jsonl")
    assert out[0]["memory"] != out[0]["memory"]
