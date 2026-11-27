# test_compile_english_appendix.py
#
# scripts/compile_english_appendix.py compiles strict accuracy for English on the
# No-SFT baseline only -- English evals exist only for the base reasoning models, not
# for any fine-tuned condition (see README "Compiling an English Appendix Table").
# It reads directly from the raw /shared eval outputs (no postprocessed tree exists
# for English) and reuses compile_global_piqa_accuracy.wilson_ci and
# compile_accuracy_appendix.format_cell so formatting can never drift from the main
# appendix table.
#
# Global PIQA and Global PIQA native use identical prompts for English (there is no
# translation to do), so they are a single run and a single merged table column.
import json
import os

import pytest

import compile_english_appendix as cea
import compile_global_piqa_accuracy as cga


def _write_jsonl(path, corrects):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for i, correct in enumerate(corrects):
            f.write(json.dumps(dict(id=f"item{i}", correct=correct)) + "\n")


def _english_root(tmp_path, models=("Qwen/Qwen3-8B",), n_mmlu=4, n_piqa=2):
    root = tmp_path / "baseline_eval" / "en"
    for model_dir, mmlu_name, piqa_name in [
        (models[0], cea.ENGLISH_FILES[models[0]][0], cea.ENGLISH_FILES[models[0]][1]),
    ]:
        mmlu_corrects = [True] * (n_mmlu // 2) + [False] * (n_mmlu - n_mmlu // 2)
        piqa_corrects = [True] * (n_piqa // 2) + [False] * (n_piqa - n_piqa // 2)
        _write_jsonl(str(root / model_dir / mmlu_name), mmlu_corrects)
        _write_jsonl(str(root / model_dir / piqa_name), piqa_corrects)
    return str(root)


# 1. load_english_cells() reads both datasets for a model and counts only
# `correct: True` (a null/None counts as incorrect, matching strict accuracy
# elsewhere in the codebase).
def test_load_english_cells_reads_both_datasets_for_a_model(tmp_path):
    root = _english_root(tmp_path, n_mmlu=4, n_piqa=2)

    df = cea.load_english_cells(root)

    assert set(df["dataset"]) == {"global-mmlu", "global-piqa"}
    assert len(df[(df["dataset"] == "global-mmlu") & (df["model"] == "Qwen3-8B")]) == 4
    assert len(df[(df["dataset"] == "global-piqa") & (df["model"] == "Qwen3-8B")]) == 2


def test_load_english_cells_counts_null_correct_as_incorrect(tmp_path):
    root = tmp_path / "baseline_eval" / "en"
    model_dir, mmlu_name, piqa_name = "Qwen/Qwen3-8B", *cea.ENGLISH_FILES["Qwen/Qwen3-8B"]
    _write_jsonl(str(root / model_dir / mmlu_name), [True, None, False])
    _write_jsonl(str(root / model_dir / piqa_name), [True])

    df = cea.load_english_cells(str(root))

    mmlu_rows = df[df["dataset"] == "global-mmlu"]
    assert mmlu_rows["correct"].sum() == 1
    assert len(mmlu_rows) == 3


# 2. A missing file for a model is skipped with a warning, not a crash.
def test_load_english_cells_skips_a_missing_file_without_crashing(tmp_path, capsys):
    root = tmp_path / "baseline_eval" / "en"
    # Only write the MMLU file; the PIQA file is missing entirely.
    model_dir, mmlu_name, _ = "Qwen/Qwen3-8B", *cea.ENGLISH_FILES["Qwen/Qwen3-8B"]
    _write_jsonl(str(root / model_dir / mmlu_name), [True, False])

    df = cea.load_english_cells(str(root))

    assert set(df["dataset"]) == {"global-mmlu"}
    assert "Qwen3-8B" not in df[df["dataset"] == "global-piqa"]["model"].tolist()


def test_load_english_cells_returns_empty_df_when_root_does_not_exist(tmp_path):
    df = cea.load_english_cells(str(tmp_path / "does-not-exist"))

    assert df.empty


# 3. summarize() gives n, n_correct, acc_strict, and a Wilson CI matching cga.wilson_ci.
def test_summarize_computes_strict_accuracy_and_wilson_ci(tmp_path):
    root = _english_root(tmp_path, n_mmlu=4, n_piqa=2)  # 2/4 mmlu correct, 1/2 piqa correct
    df = cea.load_english_cells(root)

    summary = cea.summarize(df)

    mmlu_row = summary[(summary["dataset"] == "global-mmlu") & (summary["model"] == "Qwen3-8B")].iloc[0]
    assert mmlu_row["n"] == 4
    assert mmlu_row["n_correct"] == 2
    assert mmlu_row["acc_strict"] == pytest.approx(0.5)
    expected_lo, expected_hi = cga.wilson_ci(2, 4)
    assert mmlu_row["acc_lo"] == pytest.approx(expected_lo)
    assert mmlu_row["acc_hi"] == pytest.approx(expected_hi)


def test_summarize_covers_all_three_models(tmp_path):
    root = tmp_path / "baseline_eval" / "en"
    for model_dir in cea.ENGLISH_FILES:
        mmlu_name, piqa_name = cea.ENGLISH_FILES[model_dir]
        _write_jsonl(str(root / model_dir / mmlu_name), [True, False])
        _write_jsonl(str(root / model_dir / piqa_name), [True])

    summary = cea.summarize(cea.load_english_cells(str(root)))

    assert set(summary["model"]) == {"DeepSeek-R1-Distill-Llama-8B", "Phi-4-reasoning", "Qwen3-8B"}


# 4. write_latex_table() has one merged Global PIQA column with a footnote, and states
# that every row is the No-SFT baseline.
def test_write_latex_table_has_a_single_merged_piqa_column_and_footnote(tmp_path):
    root = _english_root(tmp_path, n_mmlu=2, n_piqa=2)
    summary = cea.summarize(cea.load_english_cells(root))
    out_path = tmp_path / "out.tex"

    cea.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert text.count("Global PIQA") == 1 or "Global PIQA" in text
    assert "native" in text.lower()
    assert "identical" in text.lower()
    assert "No-SFT baseline" in text


def test_write_latex_table_formats_cells_like_the_main_appendix_table(tmp_path):
    root = _english_root(tmp_path, n_mmlu=4, n_piqa=2)
    summary = cea.summarize(cea.load_english_cells(root))
    out_path = tmp_path / "out.tex"

    cea.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert "$0.50_{[" in text  # Qwen3-8B mmlu cell: 2/4 correct


def test_write_latex_table_uses_dashes_for_a_model_with_no_data(tmp_path):
    root = tmp_path / "baseline_eval" / "en"
    model_dir, mmlu_name, piqa_name = "Qwen/Qwen3-8B", *cea.ENGLISH_FILES["Qwen/Qwen3-8B"]
    _write_jsonl(str(root / model_dir / mmlu_name), [True, False])
    _write_jsonl(str(root / model_dir / piqa_name), [True])
    summary = cea.summarize(cea.load_english_cells(str(root)))
    out_path = tmp_path / "out.tex"

    cea.write_latex_table(summary, str(out_path))
    text = out_path.read_text()

    assert "--" in text  # Phi-4-reasoning and DeepSeek-R1-Distill-Llama-8B are missing


# 5. main() writes both output files under --results-dir.
def test_main_writes_both_files_under_results_dir(tmp_path, monkeypatch):
    root = _english_root(tmp_path, n_mmlu=2, n_piqa=2)
    results_dir = tmp_path / "results"

    monkeypatch.setattr("sys.argv", [
        "compile_english_appendix",
        "--root", root,
        "--results-dir", str(results_dir),
    ])

    cea.main()

    assert (results_dir / "english_accuracy_by_cell.csv").exists()
    assert (results_dir / "english_accuracy_appendix.tex").exists()


def test_parser_defaults_point_at_the_repo_paths():
    args = cea.build_parser().parse_args([])

    assert args.root == cea.DEFAULT_ROOT
    assert args.results_dir == os.path.join(cea.REPO_ROOT, "results", "accuracy-appendix")


# 6. Strict accuracy: only a real `true` is correct. bool(float("nan")) and
# bool("False") are both True in Python, so the unparsed NaN that compute_metrics.py
# writes (and the "True"/"False"/"nan" strings some scored files hold) need an explicit rule.
def test_load_english_cells_counts_nan_and_strings_strictly(tmp_path):
    root = tmp_path / "baseline_eval" / "en"
    model_dir, mmlu_name, piqa_name = "Qwen/Qwen3-8B", *cea.ENGLISH_FILES["Qwen/Qwen3-8B"]
    _write_jsonl(str(root / model_dir / mmlu_name), [True, float("nan"), "nan", "False", "True", False])
    _write_jsonl(str(root / model_dir / piqa_name), [True])

    df = cea.load_english_cells(str(root))

    mmlu_rows = df[df["dataset"] == "global-mmlu"]
    assert list(mmlu_rows["correct"]) == [True, False, False, False, True, False]


# 7. --suffix reads the re-scored Global MMLU files (scripts/rescore_global_mmlu.py
# --english writes <name>-rescored.jsonl beside each); Global PIQA is not re-scored
# and keeps its file.
def test_load_english_cells_suffix_selects_rescored_mmlu_files(tmp_path):
    root = tmp_path / "baseline_eval" / "en"
    model_dir, mmlu_name, piqa_name = "Qwen/Qwen3-8B", *cea.ENGLISH_FILES["Qwen/Qwen3-8B"]
    _write_jsonl(str(root / model_dir / mmlu_name), [False, False])
    _write_jsonl(str(root / model_dir / mmlu_name.replace(".jsonl", "-rescored.jsonl")), [True, True])
    _write_jsonl(str(root / model_dir / piqa_name), [True])

    plain = cea.load_english_cells(str(root))
    rescored = cea.load_english_cells(str(root), mmlu_suffix="rescored")

    assert plain[plain["dataset"] == "global-mmlu"]["correct"].sum() == 0
    assert rescored[rescored["dataset"] == "global-mmlu"]["correct"].sum() == 2
    assert rescored[rescored["dataset"] == "global-piqa"]["correct"].sum() == 1


def test_suffix_flag_defaults_to_empty_and_reaches_main(tmp_path, monkeypatch):
    assert cea.build_parser().parse_args([]).suffix == ""
    root = tmp_path / "baseline_eval" / "en"
    model_dir, mmlu_name, piqa_name = "Qwen/Qwen3-8B", *cea.ENGLISH_FILES["Qwen/Qwen3-8B"]
    _write_jsonl(str(root / model_dir / mmlu_name), [False, False])
    _write_jsonl(str(root / model_dir / mmlu_name.replace(".jsonl", "-rescored.jsonl")), [True, True])
    _write_jsonl(str(root / model_dir / piqa_name), [True])
    results_dir = tmp_path / "results"
    monkeypatch.setattr("sys.argv", ["compile_english_appendix", "--root", str(root),
                                     "--results-dir", str(results_dir), "--suffix", "rescored"])

    cea.main()

    text = (results_dir / "english_accuracy_by_cell.csv").read_text()
    assert "global-mmlu,Qwen3-8B,2,2," in text
