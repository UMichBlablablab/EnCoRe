# Unit tests for notebooks/paper-accuracy-by-language-helpers.R -- the pure data-shaping
# helpers behind notebooks/paper-accuracy-by-language.R (by-language MT accuracy, pooled
# over models: raw baseline/MT accuracy, the model-based MT gain, or both). In-memory
# fixtures only, no CSVs, no plotting.
#
# Run all tests in this directory with: bash tests/run-tests.sh
# The helper is sourced relative to tests/ (run-tests.sh cd's there) so a worktree's
# tests exercise that worktree's copy.

library(testthat)

source(file.path("..", "notebooks", "paper-accuracy-by-language-helpers.R"))

# --- fixtures ------------------------------------------------------------------

ALL_LANGS <- c("am", "ig", "sw", "yo", "hi", "id", "ms")

# accuracy_by_cell.csv shape: one row per dataset x condition x language x model.
make_acc <- function(languages = ALL_LANGS) {
  grid <- expand.grid(language = languages, model = c("A", "B", "C"),
                      condition = c("baseline", "mt", "langbridge"),
                      dataset = c("global-mmlu", "global-piqa"), stringsAsFactors = FALSE)
  grid$n <- ifelse(grid$dataset == "global-mmlu", 500, 100)
  # baseline 30%, mt 40%, langbridge 50% correct in every cell
  rate <- c(baseline = 0.3, mt = 0.4, langbridge = 0.5)[grid$condition]
  grid$n_correct <- unname(rate) * grid$n
  grid$acc_strict <- grid$n_correct / grid$n
  grid
}

# --- paper_accuracy_by_language ---------------------------------------------------

test_that("accuracy is pooled over models by summing n and n_correct", {
  d <- paper_accuracy_by_language(make_acc(), dataset = "global-mmlu")
  expect_equal(nrow(d), 2 * length(ALL_LANGS))
  am_base <- d[d$language == "am" & d$condition == "baseline", ]
  expect_equal(am_base$n, 1500)
  expect_equal(am_base$n_correct, 450)
  expect_equal(am_base$acc, 0.3)
  # Wilson 95% interval for 450/1500 (prop.test without continuity correction)
  ref <- prop.test(450, 1500, correct = FALSE)$conf.int
  expect_equal(am_base$acc_lo, ref[1], tolerance = 1e-6)
  expect_equal(am_base$acc_hi, ref[2], tolerance = 1e-6)
})

test_that("only the requested dataset and the baseline and MT conditions are kept", {
  d <- paper_accuracy_by_language(make_acc(), dataset = "global-piqa")
  expect_setequal(as.character(d$condition), c("baseline", "mt"))
  expect_equal(levels(d$condition), c("baseline", "mt"))
  expect_true(all(d$n == 300))
})

test_that("a missing dataset or a language without both conditions is an error", {
  expect_error(paper_accuracy_by_language(make_acc(), dataset = "nope"), "No rows")
  acc <- make_acc()
  acc <- acc[!(acc$language == "yo" & acc$condition == "mt"), ]
  expect_error(paper_accuracy_by_language(acc), "yo")
})

# --- paper_gain_by_language ---------------------------------------------------------

MT_TERM <- "conditionFine-tune to perform machine translation"

# pooled_glmer_ames_<tag>.csv shape (subset of columns).
make_ames <- function(languages = ALL_LANGS) {
  est <- setNames(c(0.01, 0.027, 0.034, -0.011, -0.017, -0.014, -0.018), ALL_LANGS)[languages]
  one <- function(scope, analysis, term, shift = 0) {
    data.frame(scope = scope, analysis = analysis, by = "language", by_level = languages,
               term = term, estimate = unname(est) + shift,
               conf.low = unname(est) + shift - 0.02, conf.high = unname(est) + shift + 0.02,
               stringsAsFactors = FALSE)
  }
  overall <- one("pooled", "interaction", MT_TERM)[1, ]
  overall$by <- "(all)"
  overall$by_level <- "(all)"
  rbind(one("pooled", "interaction", MT_TERM),
        one("pooled", "unadjusted", MT_TERM, shift = 0.5),
        one("global-mmlu", "interaction", MT_TERM, shift = 0.1),
        one("pooled", "interaction", "conditionFine-tune for reasoning in English", shift = 0.7),
        overall)
}

test_that("gain rows are the MT by-language AMEs of one scope and analysis, in pp", {
  d <- paper_gain_by_language(make_ames())
  expect_equal(nrow(d), length(ALL_LANGS))
  expect_setequal(d$language, ALL_LANGS)
  sw <- d[d$language == "sw", ]
  expect_equal(sw$estimate, 3.4)
  expect_equal(sw$conf.low, 1.4)
  expect_equal(sw$conf.high, 5.4)
  expect_equal(paper_gain_by_language(make_ames(), scope = "global-mmlu")$estimate, d$estimate + 10)
})

test_that("sig flags intervals that exclude zero", {
  d <- paper_gain_by_language(make_ames())
  expect_equal(d$sig[match(c("sw", "ig", "am", "yo"), d$language)], c(TRUE, TRUE, FALSE, FALSE))
})

test_that("no matching gain rows is an error", {
  expect_error(paper_gain_by_language(make_ames(), scope = "nope"), "No rows")
})

# --- paper_language_order / labels ---------------------------------------------------

test_that("languages are ordered Low then High/Mid, by descending gain within group", {
  gain <- c(am = 1.0, ig = 2.7, sw = 3.4, yo = -1.1, hi = -1.7, id = -1.4, ms = -1.8)
  expect_equal(paper_language_order(names(gain), gain), c("sw", "ig", "am", "yo", "id", "hi", "ms"))
  expect_equal(as.character(paper_resource_group(c("sw", "hi"))), c("Low", "High/Mid"))
  expect_equal(levels(paper_resource_group("sw")), c("Low", "High/Mid"))
  expect_error(paper_language_order(c("am", "zz"), c(1, 2)), "zz")
})

test_that("language codes get readable names", {
  expect_equal(paper_language_label(c("sw", "yo")), c("Swahili", "Yoruba"))
  expect_error(paper_language_label("zz"), "zz")
})

# --- output names -----------------------------------------------------------------

test_that("output names are distinct per variant and tag", {
  expect_equal(paper_accuracy_by_language_out_name("raw", "ames-resource"),
               "accuracy-by-language-raw_ames-resource.pdf")
  expect_equal(paper_accuracy_by_language_out_name("both", ""), "accuracy-by-language-both.pdf")
  expect_error(paper_accuracy_by_language_out_name("nope", "x"), "variant")
})
