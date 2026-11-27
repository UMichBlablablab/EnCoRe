# Unit tests for notebooks/paper-forest-helpers.R -- the pure data-shaping helpers behind
# notebooks/paper-forest-3panel.R (the three-panel pooled / Global MMLU / Global PIQA
# forest figure for the paper). In-memory fixtures only, no CSVs, no plotting.
#
# Run all tests in this directory with: bash tests/run-tests.sh
# The helper is sourced relative to tests/ (run-tests.sh cd's there) so a worktree's
# tests exercise that worktree's copy.

library(testthat)

source(file.path("..", "notebooks", "paper-forest-helpers.R"))

# --- fixtures ------------------------------------------------------------------

SHOWN <- c(
  "accuracy_w", "switch_reasoning_answer", "m_index_w", "memory_w", "burstiness_w",
  "fluency_w", "i_index_w", "switch_prompt_reasoning", "intra_reasoning_csw",
  "matrix_langMatrix language English", "matrix_langMatrix language other"
)
HIDDEN <- c("train_exs", "modelQwen/Qwen3-8B", "modelmicrosoft/Phi-4-reasoning", "mt")

make_coefs <- function() {
  one_scope <- function(scope, offset) {
    terms <- c(HIDDEN, SHOWN, if (scope == "pooled") "datasetglobal-piqa")
    est <- seq_along(terms) / 10 + offset
    data.frame(scope = scope, mt_variant = "en2xx", analysis = "adjusted_vif-dropped",
               effect = "fixed", term = terms, estimate = est,
               conf.low = est - 0.05, conf.high = est + 0.05, stringsAsFactors = FALSE)
  }
  other <- one_scope("pooled", 0)
  other$analysis <- "adjusted"
  other$estimate <- 99
  rbind(one_scope("pooled", 0), one_scope("global-mmlu", 1), one_scope("global-piqa", -1), other)
}

make_summary <- function() {
  data.frame(scope = c("pooled", "global-mmlu", "global-piqa", "pooled"),
             mt_variant = "en2xx",
             analysis = c(rep("adjusted_vif-dropped", 3), "adjusted"),
             n_obs = c(80532, 66706, 13826, 1), stringsAsFactors = FALSE)
}

# --- tests ---------------------------------------------------------------------

test_that("hidden covariates and dataset are dropped, shown terms relabelled", {
  d <- paper_forest_data(make_coefs(), make_summary())
  expect_setequal(unique(d$term), SHOWN)
  expect_false(any(d$term %in% c(HIDDEN, "datasetglobal-piqa")))
  expect_equal(nrow(d), 3 * length(SHOWN))
  lab <- setNames(as.character(d$label), d$term)
  expect_equal(unname(lab["accuracy_w"]), "Accuracy of code-switching")
  expect_equal(unname(lab["switch_prompt_reasoning"]),
               "Switches language between end of prompt and beginning of reasoning")
  expect_equal(unname(lab["switch_reasoning_answer"]),
               "Switches language between end of reasoning and beginning of final answer")
  expect_equal(unname(lab["intra_reasoning_csw"]),
               "Code-switching occurs within reasoning section of model response")
  expect_equal(unname(lab["m_index_w"]), "M-Index")
  expect_equal(unname(lab["i_index_w"]), "I-Index")
  expect_equal(unname(lab["fluency_w"]), "Fluency of code-switching")
  expect_equal(unname(lab["matrix_langMatrix language other"]), "Matrix language is other")
})

test_that("panels are Pooled, Global MMLU, Global PIQA with formatted n", {
  d <- paper_forest_data(make_coefs(), make_summary())
  expect_equal(levels(d$panel),
               c("Pooled (n = 80,532)", "Global MMLU (n = 66,706)", "Global PIQA (n = 13,826)"))
  expect_equal(as.character(d$panel[d$scope == "global-piqa"][1]), "Global PIQA (n = 13,826)")
})

test_that("row order is shared and set by the pooled estimate (largest first)", {
  coefs <- make_coefs()
  # Reverse the non-pooled scopes' ordering so a per-panel sort would disagree.
  np <- coefs$scope != "pooled"
  coefs$estimate[np] <- -coefs$estimate[np]
  d <- paper_forest_data(coefs, make_summary())
  pooled <- d[d$scope == "pooled", ]
  expected_top_first <- as.character(pooled$label[order(-pooled$estimate)])
  # Factor levels run bottom -> top on a ggplot discrete y-axis.
  expect_equal(rev(levels(d$label)), expected_top_first)
})

test_that("estimates and CIs pass through unchanged", {
  coefs <- make_coefs()
  d <- paper_forest_data(coefs, make_summary())
  src <- coefs[coefs$analysis == "adjusted_vif-dropped", ]
  m <- merge(d, src, by = c("scope", "term"), suffixes = c("", ".src"))
  expect_equal(nrow(m), nrow(d))
  expect_equal(m$estimate, m$estimate.src)
  expect_equal(m$conf.low, m$conf.low.src)
  expect_equal(m$conf.high, m$conf.high.src)
})

test_that("missing scope or shown term is an error", {
  coefs <- make_coefs()
  expect_error(paper_forest_data(coefs[coefs$scope != "global-piqa", ], make_summary()),
               "global-piqa")
  expect_error(paper_forest_data(coefs[coefs$term != "memory_w", ], make_summary()),
               "memory_w")
  expect_error(paper_forest_data(coefs, make_summary()[-2, ]), "global-mmlu")
})

relabel_analysis <- function(coefs, summary, analysis) {
  coefs <- coefs[coefs$analysis == "adjusted_vif-dropped", ]
  coefs$analysis <- analysis
  summary <- summary[summary$analysis == "adjusted_vif-dropped", ]
  summary$analysis <- analysis
  list(coefs = coefs, summary = summary)
}

test_that("analysis argument selects that fit's coefficients and n", {
  x <- relabel_analysis(make_coefs(), make_summary(), "adjusted")
  x$coefs$estimate <- x$coefs$estimate + 100
  d <- paper_forest_data(x$coefs, x$summary, analysis = "adjusted")
  expect_equal(nrow(d), 3 * length(SHOWN))
  expect_true(all(d$estimate > 90))
  expect_equal(levels(d$panel)[1], "Pooled (n = 80,532)")
})

test_that("allow_missing_terms skips absent terms with a warning, keeping the pooled order", {
  coefs <- make_coefs()
  gone <- "matrix_langMatrix language other"
  coefs <- coefs[!(coefs$term == gone), ]
  expect_error(paper_forest_data(coefs, make_summary()), gone)
  expect_warning(d <- paper_forest_data(coefs, make_summary(), allow_missing_terms = TRUE), gone)
  expect_false(gone %in% d$term)
  expect_equal(nrow(d), 3 * (length(SHOWN) - 1))
  pooled <- d[d$scope == "pooled", ]
  expect_equal(rev(levels(d$label)), as.character(pooled$label[order(-pooled$estimate)]))
})

test_that("a term absent from pooled only is kept and placed at the bottom", {
  coefs <- make_coefs()
  gone <- "matrix_langMatrix language English"
  coefs <- coefs[!(coefs$term == gone & coefs$scope == "pooled"), ]
  expect_warning(d <- paper_forest_data(coefs, make_summary(), allow_missing_terms = TRUE), "pooled")
  expect_equal(levels(d$label)[1], "Matrix language is English")
  expect_equal(sum(d$term == gone), 2)
  expect_setequal(unique(d$term), SHOWN)
})

test_that("missing scopes are still an error with allow_missing_terms", {
  coefs <- make_coefs()
  expect_error(paper_forest_data(coefs[coefs$scope != "global-piqa", ], make_summary(),
                                 allow_missing_terms = TRUE), "global-piqa")
})

test_that("default output name encodes analysis and tag, unchanged for the final figure", {
  expect_equal(paper_forest_out_name("adjusted_vif-dropped", "en2xx", "final"),
               "forest-3panel-adjusted_vif-dropped-en2xx_final.pdf")
  expect_equal(paper_forest_out_name("adjusted", "en2xx", "gemma"),
               "forest-3panel-adjusted-en2xx_gemma.pdf")
  expect_equal(paper_forest_out_name("adjusted", "en2xx", ""), "forest-3panel-adjusted-en2xx.pdf")
})

test_that("existing output is refused unless forced", {
  f <- tempfile(fileext = ".pdf")
  expect_silent(check_output_path(f, force = FALSE))
  file.create(f)
  expect_error(check_output_path(f, force = FALSE), "--force")
  expect_silent(check_output_path(f, force = TRUE))
  unlink(f)
})
