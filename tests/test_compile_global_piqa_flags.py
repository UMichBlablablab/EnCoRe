# test_compile_global_piqa_flags.py
#
# scripts/compile_global_piqa_accuracy.py gained --raw-glob-suffix, --results-dir and
# --figures-dir so the translated-instructions variant can be compiled without touching
# the committed paper outputs (results/global-piqa/, figures/global-piqa-interventions/)
# and without its raw files colliding with the existing (condition, language, model)
# cells. All three default to the old behavior.
import json
import os

import compile_global_piqa_accuracy as cga

LEGACY = "base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel.jsonl"
VARIANT = "base-sw-Qwen3-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"


def _raw_tree(tmp_path):
    model_dir = tmp_path / "baseline_eval" / "sw" / "Qwen" / "Qwen3-8B"
    model_dir.mkdir(parents=True)
    (model_dir / LEGACY).write_text("")
    (model_dir / VARIANT).write_text("")
    return tmp_path


def _names(found):
    return sorted(os.path.basename(p) for p in found.values())


def test_raw_glob_defaults_to_the_legacy_files_only(tmp_path):
    assert _names(cga.find_raw_result_files(str(_raw_tree(tmp_path)))) == [LEGACY]


def test_raw_glob_suffix_selects_the_variant_files_only(tmp_path):
    found = cga.find_raw_result_files(str(_raw_tree(tmp_path)), "global-piqa-nonparallel-translated-instructions.jsonl")

    assert _names(found) == [VARIANT]


def test_parser_defaults_are_the_paper_locations_and_legacy_suffix():
    args = cga.build_parser().parse_args([])

    assert args.raw_glob_suffix == "global-piqa-nonparallel.jsonl"
    assert args.results_dir == os.path.join(cga.REPO_ROOT, "results", "global-piqa")
    assert args.figures_dir == os.path.join(cga.REPO_ROOT, "figures", "global-piqa-interventions")


def test_parser_accepts_the_variant_flags():
    args = cga.build_parser().parse_args(
        ["--raw-glob-suffix", "x.jsonl", "--results-dir", "r", "--figures-dir", "f"])

    assert (args.raw_glob_suffix, args.results_dir, args.figures_dir) == ("x.jsonl", "r", "f")


def test_main_writes_only_under_the_given_dirs(tmp_path, monkeypatch):
    post = tmp_path / "post"
    post.mkdir()
    rows = [{"id": str(i), "condition": "Base reasoning model", "language": "sw",
             "model": "Qwen/Qwen3-8B", "correct": i % 2 == 0} for i in range(4)]
    (post / "base-sw-post.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    results, figures = tmp_path / "results", tmp_path / "figures"
    monkeypatch.setattr("sys.argv", ["compile", "--postprocessed", str(post), "--no-root",
                                     "--results-dir", str(results), "--figures-dir", str(figures)])

    cga.main()

    assert (results / "global_piqa_items.csv").exists()
    assert (results / "global_piqa_accuracy.csv").exists()
    assert (results / "global_piqa_accuracy.tex").exists()
    assert list(figures.glob("*.pdf"))


# --- Guard: the raw files joined for parse rate must belong to the postprocessed variant ---
#
# Both prompt variants share item ids and their postprocessed files share a filename
# ending, so pointing --postprocessed at one variant while --raw-glob-suffix selects the
# other joins silently. prep_lmer_data.py folds an unparseable answer into
# correct=False, so "unparsed in raw, correct in postprocessed" proves a wrong pairing.

def _variant_run(tmp_path, monkeypatch, raw_correct, post_correct):
    """One baseline sw Qwen3-8B cell with a single item; returns (results, figures)."""
    model_dir = tmp_path / "root" / "baseline_eval" / "sw" / "Qwen" / "Qwen3-8B"
    model_dir.mkdir(parents=True)
    # Bare NaN literal, exactly as the eval scripts write an unparseable answer.
    (model_dir / LEGACY).write_text('{"id": "item-0", "correct": %s}\n' % raw_correct)
    post = tmp_path / "post"
    post.mkdir()
    row = {"id": "item-0", "condition": "Base reasoning model", "language": "sw",
           "model": "Qwen/Qwen3-8B", "correct": post_correct}
    (post / "base-sw-post.jsonl").write_text(json.dumps(row) + "\n")
    results, figures = tmp_path / "results", tmp_path / "figures"
    monkeypatch.setattr("sys.argv", ["compile", "--postprocessed", str(post),
                                     "--root", str(tmp_path / "root"),
                                     "--results-dir", str(results), "--figures-dir", str(figures)])
    return results, figures


def test_main_exits_when_raw_files_do_not_match_the_postprocessed_variant(tmp_path, monkeypatch):
    import pytest

    results, _ = _variant_run(tmp_path, monkeypatch, raw_correct="NaN", post_correct=True)

    with pytest.raises(SystemExit) as excinfo:
        cga.main()

    assert "--raw-glob-suffix" in str(excinfo.value)
    assert not (results / "global_piqa_items.csv").exists()
    assert not (results / "global_piqa_accuracy.csv").exists()


def test_main_keeps_an_unparsed_item_from_the_matching_raw_file(tmp_path, monkeypatch):
    import csv

    results, _ = _variant_run(tmp_path, monkeypatch, raw_correct="NaN", post_correct=False)

    cga.main()

    with open(results / "global_piqa_items.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["item_id"], r["parsed"], r["correct_strict"]) for r in rows] == [("item-0", "False", "False")]
