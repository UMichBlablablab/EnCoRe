# Unit tests for notebooks/paper-effect-mediation-helpers.R -- the pure data-shaping helpers
# behind notebooks/paper-effect-mediation-4panel.R (the paper's four-panel figure: Low -
# High/Mid difference in gains and ACME by SFT task; MT gain and ACME by language).
# In-memory fixtures only, no CSVs, no plotting.
#
# Run all tests in this directory with: bash tests/run-tests.sh
# The helpers are sourced relative to tests/ (run-tests.sh cd's there) so a worktree's
# tests exercise that worktree's copy.

library(testthat)

source(file.path("..", "notebooks", "paper-heatmap-helpers.R"))  # paper_condition_short()
source(file.path("..", "notebooks", "paper-effect-mediation-helpers.R"))

# --- fixtures ------------------------------------------------------------------

TASKS <- c("Fine-tune to perform machine translation",
           "Fine-tune for reasoning in English",
           "Fine-tune to perform strategically code-switched reasoning")
TERMS <- paste0("condition", TASKS)

# pooled_glmer_resource_contrasts_<tag>.csv shape (subset of columns).
make_contrasts <- function() {
  est <- c(0.0334, -0.0054, 0.0094)
  one <- function(scope, analysis, scale, shift = 0) {
    data.frame(scope = scope, analysis = analysis, scale = scale, term = TERMS,
               estimate = est + shift, conf.low = est + shift - 0.02, conf.high = est + shift + 0.02,
               stringsAsFactors = FALSE)
  }
  joint <- data.frame(scope = "pooled", analysis = "interaction", scale = "accuracy", term = "(joint)",
                      estimate = NA, conf.low = NA, conf.high = NA, stringsAsFactors = FALSE)
  rbind(one("pooled", "interaction", "accuracy"), joint,
        one("pooled", "interaction", "logit", shift = 0.3),
        one("pooled", "unadjusted", "accuracy", shift = 0.5),
        one("global-mmlu", "interaction", "accuracy", shift = 0.1))
}

# --- paper_resource_contrast_by_task ------------------------------------------------

test_that("contrast rows are one scope/analysis on the accuracy scale, without the joint row, in pp", {
  d <- paper_resource_contrast_by_task(make_contrasts())
  expect_equal(d$term, TERMS)
  expect_equal(d$task, c("Machine translation", "English reasoning", "Strategic CSW"))
  expect_equal(d$estimate, c(3.34, -0.54, 0.94))
  expect_equal(d$conf.low, c(1.34, -2.54, -1.06))
  expect_equal(d$conf.high, c(5.34, 1.46, 2.94))
  expect_equal(d$sig, c(TRUE, FALSE, FALSE))
  expect_equal(paper_resource_contrast_by_task(make_contrasts(), scope = "global-mmlu")$estimate, d$estimate + 10)
  expect_error(paper_resource_contrast_by_task(make_contrasts(), scope = "nope"), "No rows")
})

# --- paper_acme ---------------------------------------------------------------------

# pooled_glmer_mediation_<tag>.csv shape (subset of columns).
make_mediation <- function(boot = TRUE) {
  block <- function(by, by_level, term, est) {
    d <- data.frame(scope = "pooled", by = by, by_level = by_level, term = term,
                    effect = rep(c("ACME", "ADE"), each = length(est)),
                    estimate = c(est, est - 1), stringsAsFactors = FALSE)
    d$conf.low <- d$estimate - 0.004
    d$conf.high <- d$estimate + 0.004
    d$boot.conf.low <- if (boot) d$estimate - 0.002 else NA_real_
    d$boot.conf.high <- if (boot) d$estimate + 0.003 else NA_real_
    d
  }
  rbind(block("(all)", "(all)", TERMS, c(0.0056, 0.0003, -0.0001)),
        block("language", c("am", "hi"), TERMS[1], c(0.013, -0.0061)),
        block("language", c("am", "hi"), TERMS[2], c(0.5, 0.5)),
        block("model", "Qwen", TERMS[1], 0.02))
}

test_that("overall ACME rows are one per task, in pp, with the bootstrap interval", {
  d <- paper_acme(make_mediation())
  expect_equal(d$term, TERMS)
  expect_equal(d$task, c("Machine translation", "English reasoning", "Strategic CSW"))
  expect_equal(d$estimate, c(0.56, 0.03, -0.01))
  expect_equal(d$conf.low, c(0.36, -0.17, -0.21))
  expect_equal(d$conf.high, c(0.86, 0.33, 0.29))
  expect_equal(d$sig, c(TRUE, FALSE, FALSE))
  expect_equal(unique(d$interval), "bootstrap")
})

test_that("by-language ACME rows are those of one task", {
  d <- paper_acme(make_mediation(), by = "language", term = TERMS[1])
  expect_equal(d$by_level, c("am", "hi"))
  expect_equal(d$estimate, c(1.3, -0.61))
  expect_equal(d$sig, c(TRUE, TRUE))
  expect_error(paper_acme(make_mediation(), by = "language"), "term")
  expect_error(paper_acme(make_mediation(), by = "nope", term = TERMS[1]), "No rows")
})

test_that("the delta-method interval is used when there is no bootstrap", {
  d <- paper_acme(make_mediation(boot = FALSE))
  expect_equal(d$conf.low, c(0.16, -0.37, -0.41))
  expect_equal(d$conf.high, c(0.96, 0.43, 0.39))
  expect_equal(unique(d$interval), "delta")
})

# --- paper_task_order ---------------------------------------------------------------

test_that("tasks are ordered by descending contrast estimate", {
  contrast <- paper_resource_contrast_by_task(make_contrasts())
  expect_equal(paper_task_order(contrast, paper_acme(make_mediation())),
               c("Machine translation", "Strategic CSW", "English reasoning"))
})

test_that("a task missing from one of the two sources is an error", {
  contrast <- paper_resource_contrast_by_task(make_contrasts())
  acme <- paper_acme(make_mediation())
  expect_error(paper_task_order(contrast, acme[-2, ]), "English reasoning")
})

# --- output name --------------------------------------------------------------------

test_that("the default output name carries both tags", {
  expect_equal(paper_effect_mediation_out_name("ames-resource", "mediation-boot500"),
               "effect-mediation-4panel_ames-resource_mediation-boot500.pdf")
})
