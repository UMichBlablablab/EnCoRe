# Covers scripts/recode_csw_rows.py.

import json
import math
import os

import pytest

from get_csw_metrics import burstiness, memory
from recode_csw_rows import (
    strip_independent,
    boundary_langs,
    intra_switches,
    boundary_fields,
    recode_row,
    is_truncated_generation,
    MissingInstanceLidError,
    parse_prep_lmer_calls,
    parse_instance_lid_launcher,
    build_instance_lid_index,
    resolve_instance_lid,
    AmbiguousInstanceLidError,
    recode_file,
    recode_directory,
)


def test_strip_independent_removes_only_independent_tags():
    assert strip_independent(["EN", "INDEPENDENT", "SW", "INDEPENDENT"]) == ["EN", "SW"]


def test_boundary_langs_ignores_independent_but_not_other():
    assert boundary_langs(["INDEPENDENT", "EN", "OTHER", "SW", "INDEPENDENT"]) == ("EN", "SW")


def test_boundary_langs_empty_when_no_real_tokens():
    assert boundary_langs(["INDEPENDENT", "INDEPENDENT"]) == (None, None)
    assert boundary_langs([]) == (None, None)


def test_intra_switches_other_between_two_en_counts_as_two_switches():
    assert intra_switches(["EN", "OTHER", "EN"]) == 2


def test_intra_switches_independent_between_two_en_counts_as_zero():
    assert intra_switches(["EN", "INDEPENDENT", "EN"]) == 0


def test_intra_switches_matches_burstiness_definedness():
    cases = [["EN"] * 5, ["EN", "SW"], ["EN", "SW", "EN", "SW"], ["INDEPENDENT"] * 3, [], ["EN", "OTHER", "EN"]]
    for lids in cases:
        is_nan = math.isnan(burstiness(lids))
        assert (intra_switches(lids) == 0) == is_nan, lids


def test_intra_reasoning_csw_from_instance_lid_single_language():
    fields = boundary_fields(["EN"] * 5, instance_lid=["en"], language="sw", framing="native")
    assert fields["intra_reasoning_csw"] == 0
    assert fields["n_instance_langs"] == 1


def test_intra_reasoning_csw_from_instance_lid_multiple_languages():
    fields = boundary_fields(["EN"] * 5, instance_lid=["en", "sw"], language="sw", framing="native")
    assert fields["intra_reasoning_csw"] == 1
    assert fields["n_instance_langs"] == 2


def test_instance_lid_none_token_is_stripped_and_deduped():
    fields = boundary_fields(["EN"] * 3, instance_lid=["en", "None", "en", "None"], language="sw", framing="native")
    assert fields["instance_lid"] == ["en"]
    assert fields["n_instance_langs"] == 1
    assert fields["intra_reasoning_csw"] == 0


def test_single_tag_path_matches_your_worked_example():
    fields = boundary_fields(["EN"] * 5, instance_lid=["en"], language="ms", framing="english")
    assert fields["switch_prompt_reasoning"] == 0
    assert fields["switch_reasoning_answer"] == 0


def test_single_tag_path_mmlu_swahili_prompt_english_reasoning():
    fields = boundary_fields(["EN"] * 5, instance_lid=["en"], language="sw", framing="native")
    assert fields["switch_prompt_reasoning"] == 1
    assert fields["switch_reasoning_answer"] == 1


def test_single_tag_path_swahili_prompt_and_reasoning_has_no_switch():
    fields = boundary_fields(["SW"] * 5, instance_lid=["sw"], language="sw", framing="native")
    assert fields["switch_prompt_reasoning"] == 0
    assert fields["switch_reasoning_answer"] == 0


def test_multi_tag_path_uses_word_level_first_last_for_position():
    lids = ["EN"] * 5 + ["SW"] * 5
    fields = boundary_fields(lids, instance_lid=["en", "sw"], language="sw", framing="native")
    assert fields["intra_reasoning_csw"] == 1
    assert fields["switch_prompt_reasoning"] == 1
    assert fields["switch_reasoning_answer"] == 0


def test_multi_tag_path_reversed_word_level_order_flips_the_pattern():
    lids = ["SW"] * 5 + ["EN"] * 5
    fields = boundary_fields(lids, instance_lid=["en", "sw"], language="sw", framing="native")
    assert fields["switch_prompt_reasoning"] == 0
    assert fields["switch_reasoning_answer"] == 1


def test_multi_tag_path_defaults_to_switch_when_word_level_has_no_signal():
    fields = boundary_fields(["INDEPENDENT"] * 3, instance_lid=["en", "sw"], language="sw", framing="native")
    assert fields["word_lid_first_lang"] is None
    assert fields["switch_prompt_reasoning"] == 1
    assert fields["switch_reasoning_answer"] == 1


def test_empty_reasoning_zeros_every_switch_even_with_no_instance_lid():
    fields = boundary_fields([], instance_lid=[], language="sw", framing="native")
    assert fields["empty_reasoning"] == 1
    assert fields["intra_reasoning_csw"] == 0
    assert fields["switch_prompt_reasoning"] == 0
    assert fields["switch_reasoning_answer"] == 0


def test_non_empty_reasoning_with_no_instance_lid_signal_raises():
    with pytest.raises(MissingInstanceLidError):
        boundary_fields(["EN"] * 5, instance_lid=[], language="sw", framing="native")


def test_non_empty_reasoning_with_only_none_tokens_raises():
    with pytest.raises(MissingInstanceLidError):
        boundary_fields(["EN"] * 5, instance_lid=["None"], language="sw", framing="native")


def test_unknown_framing_raises_value_error_not_missing_instance_lid_error():
    with pytest.raises(ValueError):
        boundary_fields(["EN"], instance_lid=["en"], language="sw", framing="bogus")


def test_word_lid_csw_and_memory_defined_are_diagnostic_word_level_fields():
    lids = ["EN"] * 5
    fields = boundary_fields(lids, instance_lid=["en"], language="sw", framing="native")
    assert fields["word_lid_csw"] == 0
    assert fields["memory_defined"] == 0
    assert math.isnan(memory(lids))


def test_recode_row_overwrites_metrics_and_adds_boundary_fields_only():
    old_row = {
        "id": "x/1", "correct": True, "condition": "Base reasoning model", "model": "m",
        "language": "sw", "content": "<think>foo</think>answer",
        "cmi": 999.0, "m_index": 999.0, "i_index": 999.0, "burstiness": 999.0, "memory": 999.0,
        "matrix": {"top_languages": ["ZZ"], "max_count": 999}, "fluency_rating": 2,
    }
    lids = ["EN", "EN", "SW", "SW"]
    new_row = recode_row(old_row, lids, instance_lid=["en", "sw"], language="sw", framing="native")

    for key in ("id", "correct", "condition", "model", "language", "content", "fluency_rating"):
        assert new_row[key] == old_row[key]
    assert new_row["cmi"] != 999.0
    assert new_row["burstiness"] != 999.0
    assert "switch_prompt_reasoning" in new_row
    assert "boundary_pattern" in new_row


def test_recode_row_empty_lids_marks_empty_reasoning():
    old_row = {"id": "x/2", "content": "<think></think>answer"}
    new_row = recode_row(old_row, [], instance_lid=[], language="sw", framing="native")
    assert new_row["empty_reasoning"] == 1


def test_monolingual_lids_relabels_real_tags_and_keeps_independent():
    from recode_csw_rows import monolingual_lids
    assert monolingual_lids(["SW", "EN", "INDEPENDENT", "OTHER"], "sw") == ["SW", "SW", "INDEPENDENT", "SW"]


def test_recode_row_instance_monolingual_computes_metrics_as_monolingual():
    old_row = {"id": "x/3", "content": "<think>foo</think>answer"}
    lids = ["SW", "EN", "INDEPENDENT", "SW"]
    new_row = recode_row(old_row, lids, instance_lid=["sw"], language="sw", framing="native")
    assert new_row["cmi"] == 0
    assert new_row["m_index"] == 0
    assert new_row["i_index"] == 0
    assert math.isnan(new_row["burstiness"])
    assert math.isnan(new_row["memory"])
    assert new_row["matrix"] == {"top_languages": ["SW"], "max_count": 3}


def test_recode_row_instance_monolingual_boundary_fields_use_corrected_lids():
    old_row = {"id": "x/4", "content": "<think>foo</think>answer"}
    lids = ["EN", "SW", "EN", "INDEPENDENT"]
    new_row = recode_row(old_row, lids, instance_lid=["sw", "None"], language="sw", framing="native")
    assert new_row["word_lid_csw"] == 0
    assert new_row["n_intra_switches"] == 0
    assert new_row["memory_defined"] == 0
    assert new_row["word_lid_first_lang"] == "SW"
    assert new_row["word_lid_last_lang"] == "SW"
    assert new_row["intra_reasoning_csw"] == 0
    assert new_row["switch_prompt_reasoning"] == 0
    assert new_row["switch_reasoning_answer"] == 0


def test_recode_row_instance_multilingual_leaves_word_lids_untouched():
    from get_csw_metrics import cmi, m_index, i_index
    old_row = {"id": "x/5", "content": "<think>foo</think>answer"}
    lids = ["EN", "EN", "SW", "SW", "EN"]
    new_row = recode_row(old_row, lids, instance_lid=["en", "sw"], language="sw", framing="native")
    assert new_row["cmi"] == cmi(lids)
    assert new_row["m_index"] == m_index(lids)
    assert new_row["i_index"] == i_index(lids)
    assert new_row["burstiness"] == burstiness(lids)
    assert new_row["word_lid_first_lang"] == "EN"
    assert new_row["n_intra_switches"] == 2


def test_recode_row_instance_monolingual_still_raises_on_missing_signal():
    with pytest.raises(MissingInstanceLidError):
        recode_row({"id": "x/6"}, ["EN", "SW"], instance_lid=["None"], language="sw", framing="native")


_LAUNCHER_FIXTURE = """\
export HF_HOME=${HF_HOME}

# Base
python scripts/prep_lmer_data.py \\
    ${CSR_WORK}/data/base-sw-model-test.jsonl \\
    postprocessed-results-global-piqa-nonparallel/base-sw-model-test-post.jsonl \\
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \\
    --condition "Base reasoning model" \\
    --language sw \\
    --word_lid ${CSR_WORK}/data/word-lid-global-piqa-nonparallel.jsonl \\
    --mt 59.13 \\
    --train_exs 0 \\
    --accuracy_ratings ${CSR_WORK}/data/accuracy-outputs.jsonl \\
    --fluency_ratings ${CSR_WORK}/data/fluency-outputs.jsonl

python scripts/prep_lmer_data.py \\
    ${CSR_WORK}/data/base-ms-model-test.jsonl \\
    postprocessed-results-global-piqa-nonparallel/base-ms-model-test-post.jsonl \\
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \\
    --condition "Base reasoning model" \\
    --language ms \\
    --word_lid ${CSR_WORK}/data/ms/word-lid-global-piqa-nonparallel.jsonl \\
    --mt 66.3
"""


def test_parse_prep_lmer_calls_extracts_model_too(tmp_path):
    sh = tmp_path / "base.sh"
    sh.write_text(_LAUNCHER_FIXTURE)

    calls = parse_prep_lmer_calls(str(sh))

    assert len(calls) == 2
    assert calls[0]["model"] == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    assert calls[0]["output_file"] == "postprocessed-results-global-piqa-nonparallel/base-sw-model-test-post.jsonl"
    assert calls[0]["language"] == "sw"
    assert calls[0]["word_lid"] == "${CSR_WORK}/data/word-lid-global-piqa-nonparallel.jsonl"
    assert calls[0]["input_file"] == "${CSR_WORK}/data/base-sw-model-test.jsonl"


_INSTANCE_LID_SHAPE_A = """\
#!/bin/bash
python scripts/lid.py \\
  ${CSR_WORK}/x/base-sw-Phi-4-reasoning.jsonl \\
  --model Qwen/Qwen3-Next-80B-A3B-Instruct \\
  --generator microsoft/Phi-4-reasoning \\
  --output_dir ${CSR_WORK}/x/output-lids \\
  --task lid
"""

_INSTANCE_LID_SHAPE_B = """\
#!/bin/bash
MANIFEST=shell/output-analysis/global-piqa-nonparallel/instance-lid/sw/qwen3-8b.txt
LID_DIR=${CSR_WORK}/y/instance-lid/global-piqa-nonparallel/sw/Qwen/Qwen3-8B

python scripts/concat_input_jsonl.py "$MANIFEST" \\
    --output "$LID_DIR/inputs.jsonl"

python scripts/lid.py \\
    "$LID_DIR/inputs.jsonl" \\
    --model Qwen/Qwen3.5-27B \\
    --generator Qwen/Qwen3-8B \\
    --output_dir "$LID_DIR" \\
    --task lid

python scripts/postprocess_lid.py \\
    "$LID_DIR/lid-outputs.jsonl" \\
    "$LID_DIR/lid-outputs-post.jsonl" \\
    --piqa
"""


def test_parse_instance_lid_launcher_shape_a_literal_output_dir(tmp_path):
    sh = tmp_path / "phi4-base.sh"
    sh.write_text(_INSTANCE_LID_SHAPE_A)

    calls = parse_instance_lid_launcher(str(sh))

    assert len(calls) == 1
    assert calls[0]["generator"] == "microsoft/Phi-4-reasoning"
    assert calls[0]["output_dir"] == "${CSR_WORK}/x/output-lids"


def test_parse_instance_lid_launcher_shape_b_resolves_lid_dir_variable(tmp_path):
    sh = tmp_path / "qwen3-8b.sh"
    sh.write_text(_INSTANCE_LID_SHAPE_B)

    calls = parse_instance_lid_launcher(str(sh))

    assert len(calls) == 1
    assert calls[0]["generator"] == "Qwen/Qwen3-8B"
    assert calls[0]["output_dir"] == "${CSR_WORK}/y/instance-lid/global-piqa-nonparallel/sw/Qwen/Qwen3-8B"


def _write_launcher(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_index_keys_rows_by_source_file_from_the_postprocess_output(tmp_path):
    out = tmp_path / "lid" / "sw" / "qwen"
    _write_jsonl(str(out / "lid-outputs-post.jsonl"), [
        {"sample_id": "a", "predicted_lid": ["en"], "source_file": "base-sw-Qwen3-8B-test-v13.jsonl"},
        {"sample_id": "a", "predicted_lid": ["en", "sw"], "source_file": "mt-sw-Qwen3-8B-test-v13.jsonl"},
    ])
    _write_launcher(tmp_path / "instance-lid" / "sw" / "qwen.sh",
        "LID_DIR={out}\n"
        "python scripts/lid.py \"$LID_DIR/inputs.jsonl\" --generator Qwen/Qwen3-8B --output_dir \"$LID_DIR\" --task lid\n"
        "python scripts/postprocess_lid.py \"$LID_DIR/lid-outputs.jsonl\" \"$LID_DIR/lid-outputs-post.jsonl\" --piqa\n"
        .format(out=out))

    index = build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))

    assert resolve_instance_lid(index, "base-sw-Qwen3-8B-test-v13.jsonl", "Qwen/Qwen3-8B") == {"a": ["en"]}
    assert resolve_instance_lid(index, "mt-sw-Qwen3-8B-test-v13.jsonl", "Qwen/Qwen3-8B") == {"a": ["en", "sw"]}


def test_index_uses_the_postprocess_output_path_whatever_it_is_named(tmp_path):
    out = tmp_path / "lid" / "am"
    _write_jsonl(str(out / "lid-outputs-gathered.jsonl"),
                 [{"sample_id": "a", "predicted_lid": ["am"], "source_file": "base-am-x.jsonl"}])
    _write_launcher(tmp_path / "instance-lid" / "am" / "q.sh",
        "python scripts/lid.py in.jsonl --generator Qwen/Qwen3-8B --output_dir {out} --task lid\n"
        "python scripts/postprocess_lid.py {out}/lid-outputs.jsonl {out}/lid-outputs-gathered.jsonl\n".format(out=out))

    index = build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))

    assert resolve_instance_lid(index, "base-am-x.jsonl", "Qwen/Qwen3-8B") == {"a": ["am"]}


def test_index_falls_back_to_known_filenames_when_no_postprocess_call(tmp_path):
    out = tmp_path / "lid" / "ig" / "phi"
    _write_jsonl(str(out / "lid-outputs-processed.jsonl"),
                 [{"sample_id": "a", "predicted_lid": ["ig", "en"], "source_file": "base-ig-phi.jsonl"}])
    _write_launcher(tmp_path / "instance-lid" / "ig" / "phi.sh",
        "python scripts/lid.py in.jsonl --generator microsoft/Phi-4-reasoning --output_dir {} --task lid\n".format(out))

    index = build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))

    assert resolve_instance_lid(index, "base-ig-phi.jsonl", "microsoft/Phi-4-reasoning") == {"a": ["ig", "en"]}


def test_rows_without_source_file_are_keyed_by_the_lid_py_input_basename(tmp_path):
    out = tmp_path / "lid" / "hi" / "llama" / "strategic"
    _write_jsonl(str(out / "lid-outputs-postprocessed.jsonl"),
                 [{"sample_id": "a", "predicted_lid": ["hi", "en"], "source_file": None}])
    _write_launcher(tmp_path / "instance-lid" / "hi" / "llama-strategic.sh",
        "python scripts/lid.py /data/strategic-csw-hi-llama-test-v13.jsonl --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B "
        "--output_dir {out} --task lid\n"
        "python scripts/postprocess_lid.py {out}/lid-outputs.jsonl {out}/lid-outputs-postprocessed.jsonl\n".format(out=out))

    index = build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))

    assert resolve_instance_lid(index, "strategic-csw-hi-llama-test-v13.jsonl",
                                "deepseek-ai/DeepSeek-R1-Distill-Llama-8B") == {"a": ["hi", "en"]}


def _placeholder_rows(n_blocks, ids):
    return [{"sample_id": i, "predicted_lid": ["am", "en"] if b % 2 else ["am"], "source_file": "input_path"}
            for b in range(n_blocks) for i in ids]


def test_placeholder_source_file_is_split_by_id_restarts_in_manifest_order(tmp_path):
    out = tmp_path / "lid" / "am" / "phi"
    _write_jsonl(str(out / "lid-outputs-post.jsonl"), _placeholder_rows(2, ["q1", "q2"]))
    (out / "phi-all.txt").write_text("/d/base-am-phi-test-v13.jsonl\n/d/mt-am-phi-test-v13.jsonl\n")
    _write_launcher(tmp_path / "instance-lid" / "am" / "phi-all.sh",
        "# python scripts/concat_input_jsonl.py {out}/phi-all.txt \\\n"
        "#     --output {out}/phi-am.jsonl\n"
        "python scripts/lid.py {out}/phi-am.jsonl --generator Qwen/Qwen3-8B --output_dir {out} --task lid\n"
        "python scripts/postprocess_lid.py {out}/lid-outputs.jsonl {out}/lid-outputs-post.jsonl\n".format(out=out))

    index = build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))

    assert resolve_instance_lid(index, "base-am-phi-test-v13.jsonl", "microsoft/Phi-4-reasoning") == \
        {"q1": ["am"], "q2": ["am"]}
    assert resolve_instance_lid(index, "mt-am-phi-test-v13.jsonl", "microsoft/Phi-4-reasoning") == \
        {"q1": ["am", "en"], "q2": ["am", "en"]}


def test_placeholder_manifest_falls_back_to_the_txt_next_to_the_lid_input(tmp_path):
    out = tmp_path / "lid" / "am"
    _write_jsonl(str(out / "lid-outputs-gathered.jsonl"), _placeholder_rows(2, ["q1"]))
    (out / "qwen-am.txt").write_text("/d/base-am-Qwen3-8B-test-v13.jsonl\n/d/mt-am-Qwen3-8B-test-v13.jsonl")
    _write_launcher(tmp_path / "instance-lid" / "am" / "qwen-all.sh",
        "python scripts/lid.py {out}/qwen-am.jsonl --generator Qwen/Qwen3-8B --output_dir {out} --task lid\n"
        "python scripts/postprocess_lid.py {out}/lid-outputs.jsonl {out}/lid-outputs-gathered.jsonl\n".format(out=out))

    index = build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))

    assert resolve_instance_lid(index, "mt-am-Qwen3-8B-test-v13.jsonl", "Qwen/Qwen3-8B") == {"q1": ["am", "en"]}


def test_placeholder_block_count_not_matching_manifest_raises(tmp_path):
    out = tmp_path / "lid" / "am"
    _write_jsonl(str(out / "lid-outputs-post.jsonl"), _placeholder_rows(3, ["q1"]))
    (out / "x.txt").write_text("/d/a.jsonl\n/d/b.jsonl\n")
    _write_launcher(tmp_path / "instance-lid" / "am" / "x.sh",
        "python scripts/lid.py {out}/x.jsonl --generator Qwen/Qwen3-8B --output_dir {out} --task lid\n"
        "python scripts/postprocess_lid.py {out}/lid-outputs.jsonl {out}/lid-outputs-post.jsonl\n".format(out=out))

    with pytest.raises(ValueError, match="3 blocks"):
        build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))


def _two_files_labelling(tmp_path, source, generators):
    for i, gen in enumerate(generators):
        out = tmp_path / "lid" / "hi" / "m{}".format(i)
        _write_jsonl(str(out / "lid-outputs-postprocessed.jsonl"),
                     [{"sample_id": "a", "predicted_lid": ["hi"] if i == 0 else ["hi", "en"], "source_file": source}])
        _write_launcher(tmp_path / "instance-lid" / "hi" / "m{}.sh".format(i),
            "python scripts/lid.py in.jsonl --generator {} --output_dir {} --task lid\n"
            "python scripts/postprocess_lid.py {o}/lid-outputs.jsonl {o}/lid-outputs-postprocessed.jsonl\n"
            .format(gen, out, o=out))
    return build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path))


def test_duplicate_source_is_broken_by_matching_generator(tmp_path):
    index = _two_files_labelling(tmp_path, "strategic-csw-hi-Qwen3-8B-test-v13.jsonl",
                                 ["deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Qwen/Qwen3-8B"])

    assert resolve_instance_lid(index, "strategic-csw-hi-Qwen3-8B-test-v13.jsonl", "Qwen/Qwen3-8B") == \
        {"a": ["hi", "en"]}


def test_duplicate_source_without_a_unique_generator_match_raises(tmp_path):
    index = _two_files_labelling(tmp_path, "x.jsonl", ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B"])

    with pytest.raises(AmbiguousInstanceLidError, match="x.jsonl"):
        resolve_instance_lid(index, "x.jsonl", "Qwen/Qwen3-8B")


def test_resolve_returns_none_for_an_unlabelled_source(tmp_path):
    assert resolve_instance_lid({}, "nothing.jsonl", "Qwen/Qwen3-8B") is None


def test_launcher_output_that_was_never_produced_is_skipped(tmp_path):
    _write_launcher(tmp_path / "instance-lid" / "sw" / "q.sh",
        "python scripts/lid.py in.jsonl --generator Qwen/Qwen3-8B --output_dir /no/such/dir --task lid\n"
        "python scripts/postprocess_lid.py /no/such/dir/lid-outputs.jsonl /no/such/dir/lid-outputs-post.jsonl\n")

    assert build_instance_lid_index(str(tmp_path / "instance-lid"), repo_root=str(tmp_path)) == {}


def test_is_truncated_generation_true_when_no_closing_think_tag():
    assert is_truncated_generation("<think>still reasoning, never finished") is True


def test_is_truncated_generation_true_when_neither_tag_present():
    assert is_truncated_generation("still reasoning, never finished, no tags at all") is True


def test_is_truncated_generation_false_when_closing_tag_present():
    assert is_truncated_generation("<think>foo</think>answer") is False


def test_is_truncated_generation_false_when_closing_tag_present_but_not_opening():
    assert is_truncated_generation("foo</think>The best answer is: A") is False


def test_is_truncated_generation_false_for_empty_reasoning_which_still_has_the_tag():
    assert is_truncated_generation("<think></think>answer") is False


def test_is_truncated_generation_true_for_none_or_empty_content():
    assert is_truncated_generation(None) is True
    assert is_truncated_generation("") is True


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_recode_file_end_to_end(tmp_path):
    post_path = tmp_path / "post.jsonl"
    _write_jsonl(str(post_path), [
        {"id": "row-1", "content": "<think>foo</think>answer", "language": "sw"},
    ])
    word_lid_path = tmp_path / "word-lid.jsonl"
    _write_jsonl(str(word_lid_path), [{"id": "row-1", "word_lids": ["EN", "EN", "SW"]}])
    instance_lid_map = {"row-1": ["en", "sw"]}
    dest_path = tmp_path / "out" / "post-recoded.jsonl"

    n_written = recode_file(str(post_path), str(word_lid_path), instance_lid_map,
                             language="sw", framing="native", dest_path=str(dest_path))

    assert n_written == 1
    assert dest_path.exists()
    row = json.loads(dest_path.read_text().splitlines()[0])
    assert row["intra_reasoning_csw"] == 1


def test_recode_file_raises_and_writes_nothing_on_missing_instance_lid_signal(tmp_path):
    post_path = tmp_path / "post.jsonl"
    _write_jsonl(str(post_path), [
        {"id": "row-1", "content": "<think>foo bar</think>answer", "language": "sw"},
    ])
    word_lid_path = tmp_path / "word-lid.jsonl"
    _write_jsonl(str(word_lid_path), [{"id": "row-1", "word_lids": ["EN", "EN"]}])
    dest_path = tmp_path / "out" / "post-recoded.jsonl"

    with pytest.raises(MissingInstanceLidError, match="row-1"):
        recode_file(str(post_path), str(word_lid_path), instance_lid_map={},
                    language="sw", framing="native", dest_path=str(dest_path))

    assert not dest_path.exists()
    assert not (tmp_path / "out" / "post-recoded.jsonl.tmp").exists()


def test_recode_file_drops_truncated_generation_rows_without_raising(tmp_path):
    post_path = tmp_path / "post.jsonl"
    _write_jsonl(str(post_path), [
        {"id": "row-1", "content": "<think>never finished", "language": "sw"},
        {"id": "row-2", "content": "<think>foo</think>answer", "language": "sw"},
    ])
    word_lid_path = tmp_path / "word-lid.jsonl"
    _write_jsonl(str(word_lid_path), [
        {"id": "row-1", "word_lids": ["EN", "EN", "EN"]},
        {"id": "row-2", "word_lids": ["EN"]},
    ])
    instance_lid_map = {"row-2": ["en"]}
    dest_path = tmp_path / "out" / "post-recoded.jsonl"

    n_written = recode_file(str(post_path), str(word_lid_path), instance_lid_map,
                             language="sw", framing="native", dest_path=str(dest_path))

    assert n_written == 1
    rows = [json.loads(line) for line in dest_path.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["row-2"]


def test_recode_file_all_truncated_rows_writes_zero_and_does_not_error(tmp_path):
    post_path = tmp_path / "post.jsonl"
    _write_jsonl(str(post_path), [{"id": "row-1", "content": "<think>never finished", "language": "sw"}])
    word_lid_path = tmp_path / "word-lid.jsonl"
    _write_jsonl(str(word_lid_path), [{"id": "row-1", "word_lids": ["EN"]}])
    dest_path = tmp_path / "out" / "post-recoded.jsonl"

    n_written = recode_file(str(post_path), str(word_lid_path), instance_lid_map={},
                             language="sw", framing="native", dest_path=str(dest_path))

    assert n_written == 0
    assert dest_path.exists()
    assert dest_path.read_text() == ""


def test_recode_directory_end_to_end(tmp_path):
    repo = tmp_path
    prep_lmer_dir = repo / "shell" / "output-analysis" / "prep-lmer"
    prep_lmer_dir.mkdir(parents=True)
    instance_lid_dir = repo / "shell" / "output-analysis" / "instance-lid" / "sw" / "qwen"
    instance_lid_dir.mkdir(parents=True)

    post_dir = repo / "postprocessed-results-global-piqa-nonparallel"
    post_dir.mkdir()
    _write_jsonl(str(post_dir / "base-sw-model-test-post.jsonl"),
                 [{"id": "row-1", "content": "<think>foo</think>answer", "language": "sw"}])

    word_lid_dir = repo / "shared-data"
    word_lid_dir.mkdir()
    _write_jsonl(str(word_lid_dir / "word-lid.jsonl"), [{"id": "row-1", "word_lids": ["EN", "EN", "SW"]}])

    _write_jsonl(
        str(instance_lid_dir / "lid-outputs-post.jsonl"),
        [{"sample_id": "row-1", "predicted_lid": ["en", "sw"], "source_file": "base-sw-model.jsonl"}],
    )

    (prep_lmer_dir / "base.sh").write_text(
        "python scripts/prep_lmer_data.py \\\n"
        "    /some/scored/base-sw-model.jsonl \\\n"
        "    postprocessed-results-global-piqa-nonparallel/base-sw-model-test-post.jsonl \\\n"
        "    --model Qwen/Qwen3-8B \\\n"
        "    --language sw \\\n"
        "    --word_lid {}/word-lid.jsonl\n".format(word_lid_dir)
    )
    (instance_lid_dir / "qwen.sh").write_text(
        "python scripts/lid.py in.jsonl --generator Qwen/Qwen3-8B "
        "--output_dir {} --task lid\n".format(instance_lid_dir)
    )

    out_dir = repo / "postprocessed-results-global-piqa-nonparallel-recoded"

    n_written = recode_directory(
        str(prep_lmer_dir), str(repo / "shell" / "output-analysis" / "instance-lid"),
        out_dir=str(out_dir), framing="native", repo_root=str(repo),
    )
    assert n_written == 1

    out_file = out_dir / "base-sw-model-test-post.jsonl"
    row = json.loads(out_file.read_text().splitlines()[0])
    assert row["intra_reasoning_csw"] == 1

    mtime_before = out_file.stat().st_mtime
    n_written_again = recode_directory(
        str(prep_lmer_dir), str(repo / "shell" / "output-analysis" / "instance-lid"),
        out_dir=str(out_dir), framing="native", repo_root=str(repo),
    )
    assert n_written_again == 0
    assert out_file.stat().st_mtime == mtime_before


def test_recode_directory_skips_cell_with_no_instance_lid_file_found(tmp_path):
    repo = tmp_path
    prep_lmer_dir = repo / "shell" / "output-analysis" / "prep-lmer"
    prep_lmer_dir.mkdir(parents=True)
    instance_lid_root = repo / "shell" / "output-analysis" / "instance-lid"
    instance_lid_root.mkdir(parents=True)

    post_dir = repo / "postprocessed-results-global-piqa-nonparallel"
    post_dir.mkdir()
    _write_jsonl(str(post_dir / "base-sw-model-test-post.jsonl"),
                 [{"id": "row-1", "content": "<think>foo</think>answer", "language": "sw"}])
    word_lid_dir = repo / "shared-data"
    word_lid_dir.mkdir()
    _write_jsonl(str(word_lid_dir / "word-lid.jsonl"), [{"id": "row-1", "word_lids": ["EN"]}])

    (prep_lmer_dir / "base.sh").write_text(
        "python scripts/prep_lmer_data.py \\\n"
        "    /some/scored/base-sw-model.jsonl \\\n"
        "    postprocessed-results-global-piqa-nonparallel/base-sw-model-test-post.jsonl \\\n"
        "    --model Qwen/Qwen3-8B \\\n"
        "    --language sw \\\n"
        "    --word_lid {}/word-lid.jsonl\n".format(word_lid_dir)
    )

    out_dir = repo / "out"
    n_written = recode_directory(
        str(prep_lmer_dir), str(instance_lid_root), out_dir=str(out_dir),
        framing="native", repo_root=str(repo),
    )
    assert n_written == 0
    assert not (out_dir / "base-sw-model-test-post.jsonl").exists()
