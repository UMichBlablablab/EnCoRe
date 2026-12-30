library(testthat)

source(file.path("..", "notebooks", "paper-effect-mediation-helpers.R"))

TASKS <- c("Fine-tune to perform machine translation",
           "Fine-tune for reasoning in English",
           "Fine-tune to perform strategically code-switched reasoning")
TERMS <- paste0("condition", TASKS)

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

make_tokens <- function() {
  data.frame(condition = TASKS, pct_change = c(-19.7, -0.3, -0.9), pct_lo = c(-21.4, -2.4, -2.9),
             pct_hi = c(-18, 1.8, 1.3), stringsAsFactors = FALSE)
}

test_that("overall ACME rows are one per task, in pp, with the bootstrap interval", {
  d <- paper_acme(make_mediation())
  expect_equal(d$term, TERMS)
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
  expect_equal(unique(d$interval), "delta")
})

test_that("token changes take the ACME rows' shape and flag intervals that exclude 0", {
  d <- paper_token_change(make_tokens())
  expect_equal(d$task, paper_acme(make_mediation())$task)
  expect_equal(d$estimate, c(-19.7, -0.3, -0.9))
  expect_equal(d$sig, c(TRUE, FALSE, FALSE))
})

test_that("tasks are ordered by descending ACME, and both panels need the same tasks", {
  acme <- paper_acme(make_mediation())
  tokens <- paper_token_change(make_tokens())
  expect_equal(paper_task_order(acme, tokens), acme$task)
  expect_equal(paper_task_order(acme[3:1, ], tokens), acme$task)
  expect_error(paper_task_order(acme, tokens[-2, ]), "Task")
})

test_that("languages are labeled and grouped by resource level", {
  expect_equal(paper_language_label(c("am", "hi")), c("Amharic", "Hindi"))
  expect_equal(as.character(paper_resource_group(c("yo", "ms", "hi"))), c("Low", "Mid", "High"))
  expect_error(paper_language_label("xx"), "Unknown language")
})
