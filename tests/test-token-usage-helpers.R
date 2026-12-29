library(testthat)
suppressPackageStartupMessages(library(lme4))

source(file.path("..", "notebooks", "token-usage-helpers.R"))

BASE <- "Base reasoning model"
MT <- "Fine-tune to perform machine translation"
EN <- "Fine-tune for reasoning in English"

sim_rows <- function(n_q = 150) {
  set.seed(1)
  g <- expand.grid(id = paste0("q", seq_len(n_q)), language = c("am", "sw", "hi", "ig"),
                   condition = c(MT, EN, BASE), model = c("A", "B"),
                   dataset = c("global-mmlu", "global-piqa"), stringsAsFactors = FALSE)
  g$gen_tokens <- round(exp(7 + ifelse(g$condition == MT, -0.3, 0) + rnorm(nrow(g), 0, 0.4)))
  g
}

test_that("the baseline is the reference level and question ids are unique per dataset", {
  d <- prep_token_data(sim_rows(5))
  expect_equal(levels(d$condition)[1], BASE)
  expect_equal(d$qid[1], "global-mmlu::q1")
  expect_equal(length(unique(d$qid)), 10)
})

test_that("rows without a token count are an error", {
  d <- sim_rows(5)
  d$gen_tokens[3] <- NA
  expect_error(prep_token_data(d), "gen_tokens")
  expect_error(prep_token_data(d[names(d) != "gen_tokens"]), "gen_tokens")
})

test_that("a 26% cut in tokens is recovered as a percent change", {
  out <- token_ratios(fit_token_model(prep_token_data(sim_rows())))
  expect_setequal(out$condition, c(MT, EN))
  mt <- out[out$condition == MT, ]
  expect_equal(mt$pct_change, 100 * (exp(-0.3) - 1), tolerance = 0.1)
  expect_true(mt$pct_lo < mt$pct_change && mt$pct_change < mt$pct_hi && mt$pct_hi < 0)
  en <- out[out$condition == EN, ]
  expect_true(en$pct_lo < 0 && en$pct_hi > 0)
})
