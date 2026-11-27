#!/usr/bin/env bash
# Run all tests under tests/: the R (testthat) tests using the conda `r` env's
# Rscript (R is not on PATH in this environment -- see notebooks/pooled-lmer.R's
# header comment), and the Python (pytest) tests. testthat::test_dir only globs
# test*.R, so the two runners never pick up each other's files.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# The R helpers are sourced relative to the repository root.
export CSR_ROOT="${CSR_ROOT:-$(cd .. && pwd)}"
Rscript -e 'testthat::test_dir(".", reporter = "summary")'
python -m pytest . -q
