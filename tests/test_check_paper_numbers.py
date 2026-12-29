import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_paper_numbers.py"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def test_shipped_results_match_the_paper():
    res = run()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Table 8: 282/282" in res.stdout


def test_a_changed_result_is_reported(tmp_path):
    results = tmp_path / "results"
    shutil.copytree(REPO / "results", results)
    path = results / "token-usage" / "token_fits_valid.csv"
    fits = pd.read_csv(path)
    fits["pct_change"] += 1
    fits.to_csv(path, index=False)
    res = run("--results-dir", results)
    assert res.returncode == 1
    assert "MISMATCH" in res.stdout and "tokens" in res.stdout


def test_a_rebuilt_accuracy_table_can_be_checked(tmp_path):
    table = pd.read_csv(REPO / "results" / "accuracy-appendix" / "accuracy_by_cell.csv")
    path = tmp_path / "cells.csv"
    table.iloc[1:].to_csv(path, index=False)
    res = run("--accuracy-csv", path)
    assert res.returncode == 1
    assert "Table 8: 281/282" in res.stdout
