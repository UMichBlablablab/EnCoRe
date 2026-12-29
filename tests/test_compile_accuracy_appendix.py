# scripts/compile_accuracy_appendix.py compiles strict accuracy (unparseable answers scored
# incorrect) across Global MMLU and both Global PIQA prompt variants (English-framed and
# translated-instructions) into one LaTeX longtable for the paper appendix.
import json
import math
import os

import pandas as pd
import pytest

import compile_accuracy_appendix as caa
import compile_global_piqa_accuracy as cga


def _write_cell(dir_path, model, condition_label, language, corrects):
    """Write one postprocessed-style jsonl file: one row per item, matching the schema
    prep_lmer_data.py produces (only the fields load_cells() reads)."""
    os.makedirs(dir_path, exist_ok=True)
    path = os.path.join(dir_path, f"{model.replace('/', '-')}-{language}-{condition_label}.jsonl")
    with open(path, "w") as f:
        for i, correct in enumerate(corrects):
            f.write(json.dumps(dict(
                model=model, condition=condition_label, language=language,
                id=f"item{i}", correct=correct,
            )) + "\n")
    return path


def _mmlu_tree(tmp_path, n=500):
    d = tmp_path / "postprocessed-results-test"
    corrects = [True] * (n // 2) + [False] * (n - n // 2)
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "hi", corrects)
    return str(d)


def _piqa_tree(tmp_path, n=100):
    d = tmp_path / "postprocessed-results-global-piqa-nonparallel"
    corrects = [True] * (n // 2) + [False] * (n - n // 2)
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "hi", corrects)
    return str(d)


def test_load_cells_tags_every_row_with_its_dataset_key(tmp_path):
    dirs = {
        "global-mmlu": _mmlu_tree(tmp_path, n=4),
        "global-piqa-translated-instructions": _piqa_tree(tmp_path, n=2),
    }

    df = caa.load_cells(dirs)

    assert set(df["dataset"]) == {"global-mmlu", "global-piqa-translated-instructions"}
    assert len(df[df["dataset"] == "global-mmlu"]) == 4
    assert len(df[df["dataset"] == "global-piqa-translated-instructions"]) == 2


def test_load_cells_skips_a_dataset_directory_that_does_not_exist_yet(tmp_path):
    dirs = {
        "global-mmlu": _mmlu_tree(tmp_path, n=2),
        "global-piqa-translated-instructions": str(tmp_path / "does-not-exist-yet"),
    }

    df = caa.load_cells(dirs)

    assert set(df["dataset"]) == {"global-mmlu"}


def test_summarize_computes_strict_accuracy_and_wilson_ci(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=4)}
    df = caa.load_cells(dirs)

    summary = caa.summarize(df)

    row = summary.iloc[0]
    assert row["n"] == 4
    assert row["n_correct"] == 2
    assert row["acc_strict"] == pytest.approx(0.5)
    expected_lo, expected_hi = cga.wilson_ci(2, 4)
    assert row["acc_lo"] == pytest.approx(expected_lo)
    assert row["acc_hi"] == pytest.approx(expected_hi)


def test_summarize_condition_label_and_dataset_are_carried_through(tmp_path):
    dirs = {"global-piqa-translated-instructions": _piqa_tree(tmp_path, n=2)}
    df = caa.load_cells(dirs)

    summary = caa.summarize(df)

    row = summary.iloc[0]
    assert row["dataset"] == "global-piqa-translated-instructions"
    assert row["condition"] == "baseline"
    assert row["condition_label"] == "Base reasoning model"
    assert row["model"] == "Qwen3-8B"
    assert row["language"] == "hi"


def test_full_hf_model_paths_collapse_to_short_labels(tmp_path):
    d = tmp_path / "postprocessed-results-test"
    _write_cell(str(d), "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Base reasoning model", "sw", [True, False])

    df = caa.load_cells({"global-mmlu": str(d)})

    assert df["model"].unique().tolist() == ["DeepSeek-R1-Distill-Llama-8B"]


def test_summary_rows_are_ordered_by_dataset_model_condition_language(tmp_path):
    d = tmp_path / "postprocessed-results-test"
    _write_cell(str(d), "Qwen/Qwen3-8B", "Fine-tune for reasoning in English", "yo", [True])
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "am", [True])
    _write_cell(str(d), "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Base reasoning model", "hi", [True])

    df = caa.load_cells({"global-mmlu": str(d)})
    summary = caa.summarize(df)

    pairs = list(zip(summary["model"], summary["condition"], summary["language"]))
    assert pairs == [
        ("DeepSeek-R1-Distill-Llama-8B", "baseline", "hi"),
        ("Qwen3-8B", "baseline", "am"),
        ("Qwen3-8B", "langbridge", "yo"),
    ]


def test_write_latex_table_has_one_longtable_and_dashes_for_missing_cells(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=2)}
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert text.count("\\begin{longtable}") == 1
    assert text.count("\\end{longtable}") == 1
    assert "--" in text


def test_write_latex_table_blocks_are_ordered_benchmark_then_model(tmp_path):
    dirs = {
        "global-mmlu": _mmlu_tree(tmp_path, n=2),
        "global-piqa-translated-instructions": _piqa_tree(tmp_path, n=2),
    }
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    mmlu_pos = text.index("\\textit{Global MMLU}")
    piqa_pos = text.index("\\textit{Global PIQA}")
    assert mmlu_pos < piqa_pos


def test_write_latex_table_omits_a_dataset_with_no_rows_entirely(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=2)}
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert "\\textit{Global PIQA" not in text


def test_block_header_states_the_uniform_n(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=500)}
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert "$n=500$" in text
    assert "\\dagger" not in text


def _variable_n_summary(tmp_path):
    d = tmp_path / "postprocessed-results-test"
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "hi", [True] * 500)
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "sw", [True] * 400)
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "yo", [True] * 36)
    return caa.summarize(caa.load_cells({"global-mmlu": str(d)}))


def test_non_uniform_n_header_states_the_range_per_model(tmp_path):
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(_variable_n_summary(tmp_path), str(out_path))
    text = out_path.read_text()

    assert "$n=36$--$500$ per cell" in text


def test_cells_below_small_n_get_a_dagger_and_others_do_not(tmp_path):
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(_variable_n_summary(tmp_path), str(out_path))
    row = next(l for l in out_path.read_text().splitlines() if l.startswith("Base &"))
    cells = [c.strip().rstrip("\\").strip() for c in row.split("&")[1:]]

    assert caa.SMALL_N == 50
    assert [("\\dagger" in c) for c in cells] == [False, False, True]
    assert cells[2].startswith("$1.00^{\\dagger}_{[")


def test_dagger_is_explained_in_the_caption_only_when_used(tmp_path):
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(_variable_n_summary(tmp_path), str(out_path))
    caption = next(l for l in out_path.read_text().splitlines() if l.startswith("\\caption"))

    assert "$^{\\dagger}$ $n<50$" in caption


def test_format_cell_strips_leading_zero_only_inside_the_ci():
    cell = caa.format_cell(0.74, 0.70, 0.78)

    assert cell == "$0.74_{[.70,.78]}$"


def test_format_cell_keeps_the_dollar_sign_and_braces_structure():
    cell = caa.format_cell(1.0, 0.95, 1.0)

    assert cell.startswith("$1.00_{[")
    assert cell.endswith("]}$")


def test_main_writes_only_under_results_dir(tmp_path, monkeypatch):
    mmlu = _mmlu_tree(tmp_path, n=2)
    piqa = _piqa_tree(tmp_path, n=2)
    results_dir = tmp_path / "results"

    monkeypatch.setattr("sys.argv", [
        "compile_accuracy_appendix",
        "--mmlu-postprocessed", mmlu,
        "--piqa-translated-postprocessed", piqa,
        "--results-dir", str(results_dir),
    ])

    caa.main()

    assert (results_dir / "accuracy_by_cell.csv").exists()
    assert (results_dir / "accuracy_appendix.tex").exists()


def test_main_exits_when_no_dataset_directory_exists(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "compile_accuracy_appendix",
        "--mmlu-postprocessed", str(tmp_path / "a"),
        "--piqa-translated-postprocessed", str(tmp_path / "c"),
        "--results-dir", str(tmp_path / "results"),
    ])

    with pytest.raises(SystemExit):
        caa.main()


def test_parser_defaults_point_at_the_repo_paths():
    args = caa.build_parser().parse_args([])

    assert args.mmlu_postprocessed == os.path.join(caa.REPO_ROOT, "postprocessed-results-test-recoded-v2")
    assert args.piqa_translated_postprocessed == os.path.join(
        caa.REPO_ROOT, "postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2")
    assert args.results_dir == os.path.join(caa.REPO_ROOT, "results", "accuracy-appendix")
