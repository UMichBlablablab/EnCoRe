# test_compile_accuracy_appendix.py
#
# scripts/compile_accuracy_appendix.py compiles strict accuracy (unparseable answers
# scored incorrect) across Global MMLU and both Global PIQA prompt variants
# (English-framed and translated-instructions) into one LaTeX longtable for the paper
# appendix. It reuses scripts/compile_global_piqa_accuracy.py's condition/model/
# language constants and Wilson CI helper so the two tables can never drift.
#
# The translated-instructions dataset has no postprocessed data yet (its Slurm
# pipeline has not been run -- see README "Global PIQA with translated instructions"),
# so the loader must treat a missing dataset directory as "no cells yet", not an error.
import json
import math
import os

import pandas as pd
import pytest

import compile_accuracy_appendix as caa
import compile_global_piqa_accuracy as cga


def _write_cell(dir_path, model, condition_label, language, corrects):
    """Write one postprocessed-style jsonl file: one row per item, matching the
    schema prep_lmer_data.py produces (only the fields load_cells() reads)."""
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


# 1. load_cells() reads both dirs and tags every row with its dataset key.
def test_load_cells_tags_every_row_with_its_dataset_key(tmp_path):
    dirs = {
        "global-mmlu": _mmlu_tree(tmp_path, n=4),
        "global-piqa": _piqa_tree(tmp_path, n=2),
    }

    df = caa.load_cells(dirs)

    assert set(df["dataset"]) == {"global-mmlu", "global-piqa"}
    assert len(df[df["dataset"] == "global-mmlu"]) == 4
    assert len(df[df["dataset"] == "global-piqa"]) == 2


def test_load_cells_skips_a_dataset_directory_that_does_not_exist_yet(tmp_path):
    dirs = {
        "global-mmlu": _mmlu_tree(tmp_path, n=2),
        "global-piqa-translated-instructions": str(tmp_path / "does-not-exist-yet"),
    }

    df = caa.load_cells(dirs)

    assert set(df["dataset"]) == {"global-mmlu"}


# 2. summarize() gives n, n_correct, acc_strict, and Wilson CI per cell.
def test_summarize_computes_strict_accuracy_and_wilson_ci(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=4)}  # 2 correct, 2 incorrect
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
    dirs = {"global-piqa": _piqa_tree(tmp_path, n=2)}
    df = caa.load_cells(dirs)

    summary = caa.summarize(df)

    row = summary.iloc[0]
    assert row["dataset"] == "global-piqa"
    assert row["condition"] == "baseline"
    assert row["condition_label"] == "Base reasoning model"
    assert row["model"] == "Qwen3-8B"
    assert row["language"] == "hi"


# 3. Full HF model paths collapse to short labels; rows come back ordered.
def test_full_hf_model_paths_collapse_to_short_labels(tmp_path):
    d = tmp_path / "postprocessed-results-test"
    _write_cell(str(d), "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Base reasoning model", "sw", [True, False])

    df = caa.load_cells({"global-mmlu": str(d)})

    assert df["model"].unique().tolist() == ["DeepSeek-R1-Distill-Llama-8B"]


def test_summary_rows_are_ordered_by_dataset_model_condition_language(tmp_path):
    d = tmp_path / "postprocessed-results-test"
    # Written out of order on purpose.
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


# 4. write_latex_table() emits one longtable with block headers, "--" for absent cells.
def test_write_latex_table_has_one_longtable_and_dashes_for_missing_cells(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=2)}
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert text.count("\\begin{longtable}") == 1
    assert text.count("\\end{longtable}") == 1
    # Only "hi" was written for global-mmlu; every other condition's row for "hi" model
    # should still appear (with "--") since CONDITION_ORDER always emits all 7 rows.
    assert "--" in text


def test_write_latex_table_blocks_are_ordered_benchmark_then_model(tmp_path):
    dirs = {
        "global-mmlu": _mmlu_tree(tmp_path, n=2),
        "global-piqa": _piqa_tree(tmp_path, n=2),
    }
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    mmlu_pos = text.index("Global MMLU")
    piqa_pos = text.index("Global PIQA (English-framed prompts)")
    assert mmlu_pos < piqa_pos


def test_write_latex_table_omits_a_dataset_with_no_rows_entirely(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=2)}
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    # The caption's general scope description may still mention "Global PIQA"; what
    # must be absent is an actual block header (\multicolumn{...}{l}{...}) for it.
    assert "\\textit{Global PIQA" not in text


# 5. Block header states the uniform n; non-uniform n within a dataset raises.
def test_block_header_states_the_uniform_n(tmp_path):
    dirs = {"global-mmlu": _mmlu_tree(tmp_path, n=500)}
    summary = caa.summarize(caa.load_cells(dirs))
    out_path = tmp_path / "out.tex"

    caa.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert "$n=500$" in text


def test_non_uniform_n_within_a_dataset_raises(tmp_path):
    d = tmp_path / "postprocessed-results-test"
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "hi", [True] * 500)
    _write_cell(str(d), "Qwen/Qwen3-8B", "Base reasoning model", "sw", [True] * 400)
    summary = caa.summarize(caa.load_cells({"global-mmlu": str(d)}))

    with pytest.raises(ValueError):
        caa.write_latex_table(summary, str(tmp_path / "out.tex"))


# 6. Cell formatting: two decimals, leading zero stripped inside the CI only.
def test_format_cell_strips_leading_zero_only_inside_the_ci():
    cell = caa.format_cell(0.74, 0.70, 0.78)

    assert cell == "$0.74_{[.70,.78]}$"


def test_format_cell_keeps_the_dollar_sign_and_braces_structure():
    cell = caa.format_cell(1.0, 0.95, 1.0)

    assert cell.startswith("$1.00_{[")
    assert cell.endswith("]}$")


# 7. main() writes both files under --results-dir and creates nothing outside it.
def test_main_writes_only_under_results_dir(tmp_path, monkeypatch):
    mmlu = _mmlu_tree(tmp_path, n=2)
    piqa = _piqa_tree(tmp_path, n=2)
    results_dir = tmp_path / "results"

    monkeypatch.setattr("sys.argv", [
        "compile_accuracy_appendix",
        "--mmlu-postprocessed", mmlu,
        "--piqa-postprocessed", piqa,
        "--piqa-translated-postprocessed", str(tmp_path / "does-not-exist"),
        "--results-dir", str(results_dir),
    ])

    caa.main()

    assert (results_dir / "accuracy_by_cell.csv").exists()
    assert (results_dir / "accuracy_appendix.tex").exists()


def test_main_exits_when_no_dataset_directory_exists(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "compile_accuracy_appendix",
        "--mmlu-postprocessed", str(tmp_path / "a"),
        "--piqa-postprocessed", str(tmp_path / "b"),
        "--piqa-translated-postprocessed", str(tmp_path / "c"),
        "--results-dir", str(tmp_path / "results"),
    ])

    with pytest.raises(SystemExit):
        caa.main()


# 8. Parser defaults point at the two known postprocessed dirs and results/accuracy-appendix.
def test_parser_defaults_point_at_the_repo_paths():
    args = caa.build_parser().parse_args([])

    assert args.mmlu_postprocessed == os.path.join(caa.REPO_ROOT, "postprocessed-results-test")
    assert args.piqa_postprocessed == os.path.join(
        caa.REPO_ROOT, "postprocessed-results-global-piqa-nonparallel")
    assert args.piqa_translated_postprocessed == os.path.join(
        caa.REPO_ROOT, "postprocessed-results-global-piqa-nonparallel-translated-instructions")
    assert args.results_dir == os.path.join(caa.REPO_ROOT, "results", "accuracy-appendix")
