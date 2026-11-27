# test_analyze_fluency_validation.py
#
# scripts/analyze_fluency_validation.py joins the fluency judge's raw outputs
# (fluency-outputs.jsonl from `scripts/lid.py --task fluency`) to the reference
# scores kept by scripts/prep_fluency_validation.py and reports rank correlations
# (Spearman rho, Kendall tau-b) per language and pooled.
#
# Judge outputs are parsed with the paper's own prep_lmer_data.parse_score, but an
# unparseable output is counted and excluded here instead of raising.
import json
import math

import pandas as pd
import pytest

import analyze_fluency_validation as afv


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return str(path)


def _inputs(specs):
    """specs: list of (id, language, reference_score)."""
    return [{"id": i, "thinking": "texto with English", "language": lang, "reference_score": ref,
             "reference_source": "switchlingua", "source_file": "x.csv"} for i, lang, ref in specs]


def _outputs(specs):
    """specs: list of (sample_id, raw judge output)."""
    return [{"sample_id": i, "fluency_prompt": "p", "fluency_output": out, "source_file": "in.jsonl"}
            for i, out in specs]


# 1. Parsing judge outputs.
@pytest.mark.parametrize("raw, expected", [("3", 3), ("<2>", 2), ("<score>1</score>", 1), (" 2 \n", 2)])
def test_safe_parse_score_accepts_the_paper_formats(raw, expected):
    assert afv.safe_parse_score(raw) == expected


@pytest.mark.parametrize("raw", ["", "4", "The text is fluent.", "<score>five</score>", None])
def test_safe_parse_score_returns_none_instead_of_raising(raw):
    assert afv.safe_parse_score(raw) is None


# 2. Joining judge outputs to reference scores.
def test_merge_joins_on_sample_id_and_parses_scores():
    inputs = _inputs([("a", "es", 9.0), ("b", "es", 7.0)])
    outputs = _outputs([("b", "1"), ("a", "<3>")])

    df = afv.merge(inputs, outputs)

    assert df.set_index("id")["judge_score"].to_dict() == {"a": 3, "b": 1}
    assert df.set_index("id")["reference_score"].to_dict() == {"a": 9.0, "b": 7.0}


def test_merge_keeps_unparseable_and_unjudged_rows_with_missing_scores():
    inputs = _inputs([("a", "es", 9.0), ("b", "es", 7.0), ("c", "es", 8.0)])
    outputs = _outputs([("a", "3"), ("b", "no idea")])

    df = afv.merge(inputs, outputs).set_index("id")

    assert df.loc["a", "status"] == "scored"
    assert df.loc["b", "status"] == "unparseable"
    assert df.loc["c", "status"] == "not_judged"
    assert pd.isna(df.loc["b", "judge_score"]) and pd.isna(df.loc["c", "judge_score"])


def test_merge_rejects_duplicate_judge_rows():
    inputs = _inputs([("a", "es", 9.0)])
    outputs = _outputs([("a", "3"), ("a", "2")])

    with pytest.raises(ValueError, match="duplicate"):
        afv.merge(inputs, outputs)


# 3. Correlations.
def test_correlate_known_answers():
    perfect = afv.correlate([1, 2, 3, 1, 2, 3], [7, 8, 9, 7, 8, 9], n_boot=0)
    inverse = afv.correlate([1, 2, 3], [9, 8, 7], n_boot=0)

    assert perfect["n"] == 6
    assert perfect["spearman"] == pytest.approx(1.0)
    assert perfect["kendall"] == pytest.approx(1.0)
    assert inverse["spearman"] == pytest.approx(-1.0)
    assert inverse["kendall"] == pytest.approx(-1.0)


def test_correlate_matches_scipy_with_ties():
    from scipy import stats

    judge = [3, 3, 2, 3, 1, 2, 3, 3]
    reference = [9, 8, 8, 10, 7, 9, 9, 8.5]

    result = afv.correlate(judge, reference, n_boot=0)

    assert result["spearman"] == pytest.approx(stats.spearmanr(judge, reference).statistic)
    assert result["kendall"] == pytest.approx(stats.kendalltau(judge, reference).statistic)  # tau-b


def test_correlate_is_nan_when_the_judge_gives_a_single_score():
    # A constant judge has no rank information; report NaN, not 0 or an error.
    result = afv.correlate([3, 3, 3, 3], [7, 8, 9, 10], n_boot=50)

    assert math.isnan(result["spearman"]) and math.isnan(result["kendall"])
    assert math.isnan(result["spearman_lo"]) and math.isnan(result["spearman_hi"])


def test_correlate_bootstrap_interval_brackets_the_estimate_and_is_seeded():
    judge = [1, 1, 2, 2, 3, 3, 3, 2, 1, 3, 2, 3] * 5
    reference = [6, 7, 8, 7, 9, 10, 9, 9, 7, 8, 8, 10] * 5

    a = afv.correlate(judge, reference, n_boot=200, seed=0)
    b = afv.correlate(judge, reference, n_boot=200, seed=0)

    assert a == b
    assert a["spearman_lo"] <= a["spearman"] <= a["spearman_hi"]
    assert a["kendall_lo"] <= a["kendall"] <= a["kendall_hi"]
    assert a["spearman_lo"] > 0


# 3b. P-values (two-sided, scipy's asymptotic defaults).
def test_correlate_reports_scipy_p_values():
    from scipy import stats

    judge = [3, 3, 2, 3, 1, 2, 3, 3]
    reference = [9, 8, 8, 10, 7, 9, 9, 8.5]

    result = afv.correlate(judge, reference, n_boot=0)

    assert result["spearman_p"] == pytest.approx(stats.spearmanr(judge, reference).pvalue)
    assert result["kendall_p"] == pytest.approx(stats.kendalltau(judge, reference).pvalue)
    assert 0 < result["spearman_p"] < 1


def test_correlate_p_values_are_nan_when_the_correlation_is_undefined():
    result = afv.correlate([3, 3, 3, 3], [7, 8, 9, 10], n_boot=50)

    assert math.isnan(result["spearman_p"]) and math.isnan(result["kendall_p"])


def test_correlate_p_values_do_not_change_the_bootstrap_interval():
    judge = [1, 1, 2, 2, 3, 3, 3, 2, 1, 3, 2, 3] * 5
    reference = [6, 7, 8, 7, 9, 10, 9, 9, 7, 8, 8, 10] * 5

    result = afv.correlate(judge, reference, n_boot=200, seed=0)

    # Pinned from the implementation before p-values were added.
    assert result["spearman_lo"] == pytest.approx(0.7395113804934845)
    assert result["spearman_hi"] == pytest.approx(0.898882958329548)
    assert result["spearman_p"] < 0.001


def test_summarize_carries_p_values_per_language_and_pooled():
    summary = afv.summarize(_merged(), n_boot=0).set_index("language")

    assert {"spearman_p", "kendall_p"} <= set(summary.columns)
    assert 0 <= summary.loc["es", "spearman_p"] <= 1
    assert 0 <= summary.loc["all", "kendall_p"] <= 1


@pytest.mark.parametrize("value, expected", [(0.0421, "0.042"), (1e-30, "<0.001"), (float("nan"), "n/a")])
def test_fmt_p(value, expected):
    assert afv._fmt_p(value) == expected


# 4. Summary table.
def _merged():
    inputs = _inputs(
        [(f"es{i}", "es", ref) for i, ref in enumerate([7, 8, 9, 10])]
        + [(f"hi{i}", "hi", ref) for i, ref in enumerate([7, 8, 9, 10, 9])]
    )
    outputs = _outputs(
        [("es0", "1"), ("es1", "2"), ("es2", "3"), ("es3", "3")]
        + [("hi0", "3"), ("hi1", "2"), ("hi2", "1"), ("hi3", "garbage")]   # hi4 never judged
    )
    return afv.merge(inputs, outputs)


def test_summarize_has_one_row_per_language_plus_pooled():
    summary = afv.summarize(_merged(), n_boot=0).set_index("language")

    assert list(summary.index) == ["es", "hi", "all"]
    assert summary.loc["es", "n"] == 4
    assert summary.loc["hi", "n"] == 3
    assert summary.loc["all", "n"] == 7
    assert summary.loc["es", "spearman"] > 0.9
    assert summary.loc["hi", "spearman"] == pytest.approx(-1.0)


def test_summarize_counts_unparseable_and_unjudged_rows():
    summary = afv.summarize(_merged(), n_boot=0).set_index("language")

    assert summary.loc["hi", "n_unparseable"] == 1
    assert summary.loc["hi", "n_not_judged"] == 1
    assert summary.loc["es", "n_unparseable"] == 0
    assert summary.loc["all", "n_unparseable"] == 1
    assert summary.loc["all", "n_not_judged"] == 1


def test_crosstab_counts_judge_by_reference_score():
    table = afv.crosstab(_merged())

    assert table.loc[3, 9.0] == 1      # es2
    assert table.loc[1, 7.0] == 1      # es0
    assert table.loc[1, 9.0] == 1      # hi2
    assert table.to_numpy().sum() == 7


# 5. End to end.
def _run_files(tmp_path):
    inputs = _write_jsonl(tmp_path / "judge-input.jsonl", _inputs(
        [(f"es{i}", "es", ref) for i, ref in enumerate([7, 8, 9, 10])]))
    outputs = _write_jsonl(tmp_path / "fluency-outputs.jsonl", _outputs(
        [("es0", "1"), ("es1", "2"), ("es2", "3"), ("es3", "3")]))
    return inputs, outputs


def test_main_writes_the_three_reports(tmp_path):
    inputs, outputs = _run_files(tmp_path)
    out_dir = tmp_path / "analysis"

    afv.main(["--input", inputs, "--judge-outputs", outputs, "--output-dir", str(out_dir), "--n-boot", "20"])

    correlations = pd.read_csv(out_dir / "correlations.csv")
    assert list(correlations["language"]) == ["es", "all"]
    assert {"n", "n_unparseable", "n_not_judged", "spearman", "spearman_lo", "spearman_hi",
            "kendall", "kendall_lo", "kendall_hi"} <= set(correlations.columns)
    assert {"spearman_p", "kendall_p"} <= set(correlations.columns)
    assert (out_dir / "crosstab.csv").exists()
    summary_md = (out_dir / "summary.md").read_text()
    assert "Spearman" in summary_md
    assert "p=" in summary_md


def test_main_refuses_to_overwrite_without_force(tmp_path):
    inputs, outputs = _run_files(tmp_path)
    out_dir = tmp_path / "analysis"
    out_dir.mkdir()
    (out_dir / "correlations.csv").write_text("precious\n")

    with pytest.raises(SystemExit) as excinfo:
        afv.main(["--input", inputs, "--judge-outputs", outputs, "--output-dir", str(out_dir), "--n-boot", "0"])

    assert "Refusing to overwrite" in str(excinfo.value)
    assert (out_dir / "correlations.csv").read_text() == "precious\n"

    afv.main(["--input", inputs, "--judge-outputs", outputs, "--output-dir", str(out_dir), "--n-boot", "0",
              "--force"])
    assert "spearman" in (out_dir / "correlations.csv").read_text()
