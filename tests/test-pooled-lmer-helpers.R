# Unit tests for notebooks/pooled-lmer-helpers.R -- the pure (no lme4/data-loading)
# helpers factored out of notebooks/pooled-lmer.R so they can be tested without
# running the full 520 MB pooled analysis (pooled-lmer.R has no sourcing guard).
#
# Run all tests in this directory with: bash tests/run-tests.sh
# (uses the conda `r` env's Rscript + testthat, per notebooks/pooled-lmer.R's header.)

library(testthat)

# repo_root is only for real-data fixtures; the helper is sourced relative to tests/
# (run-tests.sh cd's there) so a worktree's tests exercise that worktree's copy.
repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path("..", "notebooks", "pooled-lmer-helpers.R"))

test_that("--mt-variant=none parses to c('none')", {
  args <- parse_args(c("--mt-variant=none"), DEFAULT_ARGS)
  expect_equal(args$mt_variant, "none")
})

test_that("--mt-variant=none,en2xx parses to both, in order", {
  args <- parse_args(c("--mt-variant=none,en2xx"), DEFAULT_ARGS)
  expect_equal(args$mt_variant, c("none", "en2xx"))
})

test_that("--mt-variant=all still expands to exactly the 3 numeric variants", {
  args <- parse_args(c("--mt-variant=all"), DEFAULT_ARGS)
  expect_equal(args$mt_variant, c("en2xx", "directional", "mean_both"))
  expect_false("none" %in% args$mt_variant)
})

test_that("an invalid --mt-variant value still errors, and the message mentions 'none'", {
  expect_error(
    parse_args(c("--mt-variant=bogus"), DEFAULT_ARGS),
    "none"
  )
})

test_that("DEFAULT_ARGS$mt_variant is unchanged (the 3 numeric variants, no 'none')", {
  expect_equal(DEFAULT_ARGS$mt_variant, c("en2xx", "directional", "mean_both"))
})

test_that("build_formula() omits mt from the formula when 'mt' is left out of candidate_fixed", {
  data <- data.frame(
    correct = rbinom(20, 1, 0.5),
    condition = rep(c("A", "B"), 10),
    train_exs = rnorm(20),
    language = rep(c("sw", "yo"), 10),
    id = as.character(1:20)
  )
  fi <- build_formula(
    dv = "correct",
    candidate_fixed = c("condition", "train_exs"),
    groups = c("language", "id"),
    data = data
  )
  expect_false(grepl("\\bmt\\b", fi$formula_str))
  expect_true(grepl("condition", fi$formula_str))
  expect_true(grepl("train_exs", fi$formula_str))
  expect_true(grepl("\\(1 \\| language\\)", fi$formula_str))
  expect_true(grepl("\\(1 \\| id\\)", fi$formula_str))
})

test_that("build_formula() keeps mt when it is present and varying", {
  data <- data.frame(
    correct = rbinom(20, 1, 0.5),
    condition = rep(c("A", "B"), 10),
    mt = rnorm(20),
    language = rep(c("sw", "yo"), 10),
    id = as.character(1:20)
  )
  fi <- build_formula(
    dv = "correct",
    candidate_fixed = c("condition", "mt"),
    groups = c("language", "id"),
    data = data
  )
  expect_true(grepl("\\bmt\\b", fi$formula_str))
  expect_true("mt" %in% fi$kept_fixed)
})

test_that("MT_APPLIED covers exactly CONDITION_LEVELS, TRUE for exactly the 3 MT-pipeline conditions", {
  expect_equal(sort(names(MT_APPLIED)), sort(CONDITION_LEVELS))
  expect_equal(
    sort(names(MT_APPLIED)[MT_APPLIED]),
    sort(c(
      "Fine-tune for reasoning in English",
      "Fine-tune to perform native-language reasoning",
      "Fine-tune to perform synthetically code-switched reasoning",
      "Fine-tune for reasoning in English (Gemma demonstrations)",
      "Fine-tune to perform native-language reasoning (Gemma demonstrations)",
      "Fine-tune to perform synthetically code-switched reasoning (Gemma demonstrations)"
    ))
  )
})

test_that("Gemma-teacher conditions are appended after the original 7 levels", {
  expect_equal(CONDITION_LEVELS[1:7], c(
    "Base reasoning model",
    "Fine-tune for reasoning in English",
    "Fine-tune to translate reasoning prompts into English",
    "Fine-tune to perform machine translation",
    "Fine-tune to perform native-language reasoning",
    "Fine-tune to perform strategically code-switched reasoning",
    "Fine-tune to perform synthetically code-switched reasoning"
  ))
  expect_equal(CONDITION_LEVELS[-(1:7)], c(
    "Fine-tune for reasoning in English (Gemma demonstrations)",
    "Fine-tune to perform native-language reasoning (Gemma demonstrations)",
    "Fine-tune to perform strategically code-switched reasoning (Gemma demonstrations)",
    "Fine-tune to perform synthetically code-switched reasoning (Gemma demonstrations)"
  ))
})

test_that("MT_VARIANT_COL has no 'none' entry; every numeric variant maps to an mt_quality.csv-derived column", {
  expect_false("none" %in% names(MT_VARIANT_COL))
  expect_equal(
    sort(names(MT_VARIANT_COL)),
    sort(c("en2xx", "directional", "mean_both"))
  )
  expect_true(all(grepl("^mt_", unname(MT_VARIANT_COL))))
})

test_that("other flags still parse correctly (backward-compat smoke)", {
  args <- parse_args(
    c("--include-matrix-lang", "--skip-dv-models", "--tag=x", "--train-exs=raw"),
    DEFAULT_ARGS
  )
  expect_true(args$include_matrix_lang)
  expect_true(args$skip_dv_models)
  expect_equal(args$tag, "x")
  expect_equal(args$train_exs, "raw")
  expect_false(args$skip_unadjusted)
})

test_that("an unknown flag still errors", {
  expect_error(parse_args(c("--not-a-real-flag=1"), DEFAULT_ARGS), "Unknown flag")
})

# --- 11. summarize_vif(): GVIF-adjusted vs plain-VIF comparison rule (stepVIF) -------
# https://search.r-project.org/CRAN/refmans/pedometrics/html/stepVIF.html: a plain VIF
# vector is compared to the cutoff directly, but car::vif()'s GVIF^(1/(2*Df)) column is
# already on a "per coefficient" scale comparable to sqrt(VIF), so it must be compared to
# sqrt(cutoff) instead. pooled-lmer.R historically compared the adjusted column to the raw
# cutoff -- the bug these tests pin down and fix.

test_that("summarize_vif() on a plain named-numeric VIF vector compares to the raw cutoff", {
  s <- summarize_vif(c(train_exs = 5, mt = 3), cutoff = 4)
  expect_equal(s$rule, "vif")
  expect_equal(s$threshold, 4)
  expect_equal(s$flagged, "train_exs")
  expect_equal(s$max_vif, 5)
})

test_that("summarize_vif() on a car::vif()-shaped matrix uses the GVIF^(1/(2*Df)) column and sqrt(cutoff)", {
  m <- matrix(
    c(1.2, 6.3, 2, 1, 1.09, 2.51),
    nrow = 2, dimnames = list(c("dataset", "condition"), c("GVIF", "Df", "GVIF^(1/(2*Df))"))
  )
  s <- summarize_vif(m, cutoff = 4)
  expect_equal(s$rule, "gvif_adjusted")
  expect_equal(s$threshold, sqrt(4))
  expect_equal(unname(s$values["condition"]), 2.51)
})

test_that("summarize_vif() flags a GVIF-adjusted value of 2.5 against cutoff=4 (regression guard for the old bug)", {
  m <- matrix(
    c(1, 1, 1, 1, 1.2, 2.5),
    nrow = 2, dimnames = list(c("mt", "condition"), c("GVIF", "Df", "GVIF^(1/(2*Df))"))
  )
  s <- summarize_vif(m, cutoff = 4)
  # Under the old (buggy) rule -- compare 2.5 to 4 -- this would NOT be flagged.
  expect_true("condition" %in% s$flagged)
})

test_that("summarize_vif() falls back to column 1 and the unadjusted rule when no adjusted column is present", {
  m <- matrix(c(5, 3), nrow = 2, dimnames = list(c("a", "b"), "GVIF"))
  s <- summarize_vif(m, cutoff = 4)
  expect_equal(s$rule, "vif")
  expect_equal(s$threshold, 4)
})

test_that("summarize_vif(NULL) degrades safely", {
  s <- summarize_vif(NULL, cutoff = 4)
  expect_null(s$values)
  expect_true(is.na(s$rule))
  expect_equal(s$flagged, character(0))
  expect_true(is.na(s$max_vif))
  expect_equal(s$flagged_str, "")
})

test_that("summarize_vif() honors a custom cutoff for the adjusted rule", {
  m <- matrix(c(1, 1, 1, 1, 1.5, 3.5), nrow = 2, dimnames = list(c("a", "b"), c("GVIF", "Df", "GVIF^(1/(2*Df))")))
  s <- summarize_vif(m, cutoff = 10)
  expect_equal(s$threshold, sqrt(10))
})

test_that("summarize_vif()'s flagged_str format matches pooled-lmer.R's original sprintf", {
  s <- summarize_vif(c(train_exs = 6.35, mt = 1.0), cutoff = 4)
  expect_equal(s$flagged_str, "train_exs=6.35")
})

test_that("summarize_vif() with all-NA values reports NA max_vif with no flags or warnings", {
  expect_silent(s <- summarize_vif(c(a = NA_real_, b = NA_real_), cutoff = 4))
  expect_true(is.na(s$max_vif))
  expect_equal(s$flagged, character(0))
})

# --- 12. choose_vif_drop_term() / format_vif_drops(): VIF drop preference order -------

test_that("choose_vif_drop_term() prefers train_exs over a higher-VIF non-preferred term", {
  vif_info <- summarize_vif(c(train_exs = 5, condition = 8), cutoff = 4)
  term <- choose_vif_drop_term(vif_info, kept_fixed = c("train_exs", "condition"))
  expect_equal(term, "train_exs")
})

test_that("choose_vif_drop_term() prefers mt when train_exs is absent from the flagged set", {
  vif_info <- summarize_vif(c(mt = 5, condition = 8), cutoff = 4)
  term <- choose_vif_drop_term(vif_info, kept_fixed = c("mt", "condition"))
  expect_equal(term, "mt")
})

test_that("choose_vif_drop_term() picks the single highest-VIF flagged term when none are preferred", {
  vif_info <- summarize_vif(c(model = 5, condition = 8), cutoff = 4)
  term <- choose_vif_drop_term(vif_info, kept_fixed = c("model", "condition"))
  expect_equal(term, "condition")
})

test_that("choose_vif_drop_term() returns NA when nothing is flagged, values is NULL, or dropping empties kept_fixed", {
  expect_true(is.na(choose_vif_drop_term(summarize_vif(c(a = 1), cutoff = 4), kept_fixed = c("a"))))
  expect_true(is.na(choose_vif_drop_term(summarize_vif(NULL, cutoff = 4), kept_fixed = c("a"))))
  vif_info <- summarize_vif(c(a = 10), cutoff = 4)
  expect_true(is.na(choose_vif_drop_term(vif_info, kept_fixed = c("a"))))
})

test_that("format_vif_drops() matches pooled-lmer.R's original '; '-joined sprintf format", {
  expect_equal(format_vif_drops(c("train_exs", "mt"), c(train_exs = 6.35, mt = 4.1)), "train_exs=6.35; mt=4.10")
})

# --- 13. parse_r2(): normalizing MuMIn::r.squaredGLMM()'s two possible shapes ---------

test_that("parse_r2() on a 2x2 glmer-shaped matrix (theoretical/delta rows) uses the delta row", {
  m <- matrix(c(0.1, 0.12, 0.3, 0.35), nrow = 2, dimnames = list(c("theoretical", "delta"), c("R2m", "R2c")))
  r <- parse_r2(m)
  expect_equal(r$R2m, 0.12)
  expect_equal(r$R2c, 0.35)
  expect_equal(r$r2_variant, "delta")
})

test_that("parse_r2() on a 1x2 lmer-shaped matrix uses the single row", {
  m <- matrix(c(0.2, 0.4), nrow = 1, dimnames = list(NULL, c("R2m", "R2c")))
  r <- parse_r2(m)
  expect_equal(r$R2m, 0.2)
  expect_equal(r$R2c, 0.4)
  expect_equal(r$r2_variant, "single")
})

test_that("parse_r2(NULL) degrades to NA with r2_variant 'unavailable'", {
  r <- parse_r2(NULL)
  expect_true(is.na(r$R2m))
  expect_true(is.na(r$R2c))
  expect_equal(r$r2_variant, "unavailable")
})

test_that("parse_r2() locates columns by name even if column order differs", {
  m <- matrix(c(0.4, 0.2), nrow = 1, dimnames = list(NULL, c("R2c", "R2m")))
  r <- parse_r2(m)
  expect_equal(r$R2m, 0.2)
  expect_equal(r$R2c, 0.4)
})

test_that("parse_r2() always returns a 3-element list of doubles/character with fixed names", {
  r <- parse_r2(NULL)
  expect_equal(names(r), c("R2m", "R2c", "r2_variant"))
  expect_true(is.double(r$R2m))
  expect_true(is.double(r$R2c))
})

# --- 14. resolve_predictors(): configurable predictor sets, order-preserving ---------

test_that("resolve_predictors() with no add/drop is identity (backward-compat pin)", {
  expect_equal(resolve_predictors(ADJUSTED_PREDICTORS), ADJUSTED_PREDICTORS)
})

test_that("ADJUSTED_PREDICTORS matches the exact literal order from pooled-lmer.R (not derived from CSW_DVS)", {
  expect_equal(
    ADJUSTED_PREDICTORS,
    c("dataset", "model", "condition", "train_exs",
      "cmi", "m_index", "i_index", "memory", "burstiness",
      "accuracy_rating", "fluency_rating")
  )
  expect_true(setequal(ADJUSTED_PREDICTORS[-(1:4)], CSW_DVS))
})

test_that("UNADJUSTED_PREDICTORS and DV_MODEL_PREDICTORS match pooled-lmer.R's literals", {
  expect_equal(UNADJUSTED_PREDICTORS, c("dataset", "model", "condition"))
  expect_equal(DV_MODEL_PREDICTORS, c("dataset", "model", "condition", "train_exs"))
})

test_that("resolve_predictors() appends 'add' terms not already present, in order, deduplicated", {
  out <- resolve_predictors(c("dataset", "model"), add = c("model", "matrix_lang"))
  expect_equal(out, c("dataset", "model", "matrix_lang"))
})

test_that("resolve_predictors() removes 'drop' terms", {
  out <- resolve_predictors(c("dataset", "model", "train_exs"), drop = "train_exs")
  expect_equal(out, c("dataset", "model"))
})

test_that("resolve_predictors() applies drop after add (a term can be added then dropped)", {
  out <- resolve_predictors(c("dataset"), add = "mt", drop = "mt")
  expect_equal(out, "dataset")
})

test_that("resolve_predictors() always excludes the dv from the predictor set", {
  out <- resolve_predictors(ADJUSTED_PREDICTORS, dv = "cmi")
  expect_false("cmi" %in% out)
})

test_that("resolve_predictors() dropping everything returns character(0) rather than erroring", {
  out <- resolve_predictors(c("a", "b"), drop = c("a", "b"))
  expect_equal(out, character(0))
})

# --- 15. normalize_predictors(): z-score numeric predictors, never the DV -----------

behaviors_fixture <- function() {
  data.frame(
    correct = rbinom(30, 1, 0.5),
    condition = rep(c("A", "B", "C"), 10),
    train_exs = rnorm(30, 100, 20),
    mt = rnorm(30, 50, 5),
    cmi = rnorm(30, 20, 5), m_index = rnorm(30), i_index = rnorm(30),
    memory = rnorm(30), burstiness = rnorm(30),
    accuracy_rating = sample(1:3, 30, replace = TRUE),
    fluency_rating = sample(1:3, 30, replace = TRUE),
    stringsAsFactors = FALSE
  )
}

test_that("normalize_predictors() z-scores numeric predictors, leaves the DV and factors untouched", {
  df <- behaviors_fixture()
  predictors <- c("condition", "train_exs", "mt", "cmi", "m_index", "i_index",
                   "memory", "burstiness", "accuracy_rating", "fluency_rating")
  out <- normalize_predictors(df, predictors, dv = "correct", mode = "auto")
  expect_equal(out$data$correct, df$correct)
  expect_equal(out$data$condition, df$condition)
  expect_equal(mean(out$data$train_exs), 0, tolerance = 1e-8)
  expect_equal(sd(out$data$train_exs), 1, tolerance = 1e-8)
  expect_setequal(out$zscored, c("train_exs", "mt", "cmi", "m_index", "i_index",
                                  "memory", "burstiness", "accuracy_rating", "fluency_rating"))
})

test_that("normalize_predictors(mode = 'none') is a no-op", {
  df <- behaviors_fixture()
  out <- normalize_predictors(df, c("train_exs", "mt"), dv = "correct", mode = "none")
  expect_equal(out$data, df)
  expect_equal(out$zscored, character(0))
})

test_that("normalize_predictors() on an adjusted-model fixture z-scores exactly train_exs + 7 metrics + mt (refactor guard)", {
  df <- behaviors_fixture()
  out <- normalize_predictors(df, ADJUSTED_PREDICTORS_WITH_MT <- c(ADJUSTED_PREDICTORS, "mt"), dv = "correct", mode = "auto")
  expect_setequal(out$zscored, c("train_exs", "mt", CSW_DVS))
})

test_that("normalize_predictors() on a CSW-metric-as-DV fixture leaves the outcome metric raw", {
  df <- behaviors_fixture()
  out <- normalize_predictors(df, DV_MODEL_PREDICTORS_WITH_MT <- c(DV_MODEL_PREDICTORS, "mt"), dv = "cmi", mode = "auto")
  expect_equal(out$data$cmi, df$cmi)
  expect_setequal(out$zscored, c("train_exs", "mt"))
})

test_that("normalize_predictors() skips a predictor column not present in data", {
  df <- behaviors_fixture()
  out <- normalize_predictors(df, c("train_exs", "not_a_column"), dv = "correct", mode = "auto")
  expect_equal(out$zscored, "train_exs")
})

test_that("normalize_predictors() leaves a constant numeric predictor unchanged and unreported", {
  df <- behaviors_fixture()
  df$const <- 5
  out <- normalize_predictors(df, c("train_exs", "const"), dv = "correct", mode = "auto")
  expect_equal(out$data$const, df$const)
  expect_false("const" %in% out$zscored)
})

test_that("normalize_predictors() preserves row count and column order", {
  df <- behaviors_fixture()
  out <- normalize_predictors(df, c("train_exs"), dv = "correct", mode = "auto")
  expect_equal(nrow(out$data), nrow(df))
  expect_equal(names(out$data), names(df))
})

# --- 16. dv_family(): binomial vs gaussian outcome detection -----------------------

test_that("dv_family() detects binomial for a 0/1 numeric or logical column", {
  expect_equal(dv_family(data.frame(correct = c(0, 1, 1, NA)), "correct"), "binomial")
  expect_equal(dv_family(data.frame(correct = c(TRUE, FALSE)), "correct"), "binomial")
})

test_that("dv_family() detects gaussian for a continuous column", {
  expect_equal(dv_family(data.frame(cmi = c(1.5, 20.3, 7.1)), "cmi"), "gaussian")
})

test_that("dv_family() honors an explicit override regardless of the column's shape", {
  expect_equal(dv_family(data.frame(correct = c(0, 1)), "correct", override = "gaussian"), "gaussian")
  expect_equal(dv_family(data.frame(cmi = c(1.5, 2.3)), "cmi", override = "binomial"), "binomial")
})

# --- 17. parse_args(): new flags for --dv/--predictors/--groups/--vif-*/--normalize ----

test_that("parse_args() parses --vif-cutoff as numeric and validates it", {
  args <- parse_args(c("--vif-cutoff=10"), DEFAULT_ARGS)
  expect_equal(args$vif_cutoff, 10)
  expect_true(is.numeric(args$vif_cutoff))
  expect_error(parse_args(c("--vif-cutoff=abc"), DEFAULT_ARGS), "vif-cutoff")
  expect_error(parse_args(c("--vif-cutoff=0.5"), DEFAULT_ARGS), "vif-cutoff")
})

test_that("parse_args() parses and validates --vif-mode", {
  expect_equal(parse_args(c("--vif-mode=step"), DEFAULT_ARGS)$vif_mode, "step")
  expect_error(parse_args(c("--vif-mode=bogus"), DEFAULT_ARGS), "off/once/step")
})

test_that("DEFAULT_ARGS pins backward-compatible defaults for the new flags", {
  expect_equal(DEFAULT_ARGS$vif_mode, "once")
  expect_equal(DEFAULT_ARGS$vif_cutoff, VIF_THRESHOLD)
  expect_equal(DEFAULT_ARGS$normalize, "auto")
  expect_null(DEFAULT_ARGS$predictors)
  expect_equal(DEFAULT_ARGS$groups, DEFAULT_GROUPS)
  expect_equal(DEFAULT_ARGS$dv, "correct")
  expect_false(DEFAULT_ARGS$skip_r2)
})

test_that("parse_args() parses --normalize and validates it", {
  expect_equal(parse_args(c("--normalize=none"), DEFAULT_ARGS)$normalize, "none")
  expect_error(parse_args(c("--normalize=bogus"), DEFAULT_ARGS), "normalize")
})

test_that("parse_args() comma-splits --predictors/--groups/--add-covariates/--drop-covariates", {
  args <- parse_args(
    c("--predictors=a,b,c", "--groups=language", "--add-covariates=x,y", "--drop-covariates=train_exs"),
    DEFAULT_ARGS
  )
  expect_equal(args$predictors, c("a", "b", "c"))
  expect_equal(args$groups, c("language"))
  expect_equal(args$add_covariates, c("x", "y"))
  expect_equal(args$drop_covariates, "train_exs")
})

test_that("parse_args() --add-covariates= (empty) parses to character(0), not an error", {
  args <- parse_args(c("--add-covariates="), DEFAULT_ARGS)
  expect_equal(args$add_covariates, character(0))
})

test_that("parse_args() rejects an empty --groups", {
  expect_error(parse_args(c("--groups="), DEFAULT_ARGS), "groups")
})

test_that("parse_args() parses --dv and rejects it also appearing in --predictors", {
  args <- parse_args(c("--dv=cmi"), DEFAULT_ARGS)
  expect_equal(args$dv, "cmi")
  expect_error(parse_args(c("--dv=cmi", "--predictors=cmi,mt"), DEFAULT_ARGS), "--predictors")
})

test_that("parse_args() --skip-r2 sets a bare flag, default FALSE", {
  expect_false(DEFAULT_ARGS$skip_r2)
  expect_true(parse_args(c("--skip-r2"), DEFAULT_ARGS)$skip_r2)
})

# --- 18. parse_args(): --mmlu-dir override for the Global MMLU input directory -------
# Lets a re-run against the reparsed-answer-parser prep-lmer output (see
# shell/run-prep-lmer-global-mmlu.sh) be pointed at without touching
# postprocessed-results-test/, so the current (pre-rescore) results stay untouched.

test_that("DEFAULT_ARGS$mmlu_dir defaults to NULL (backward-compat: postprocessed-results-test/)", {
  expect_null(DEFAULT_ARGS$mmlu_dir)
})

test_that("parse_args() parses --mmlu-dir as a plain string", {
  args <- parse_args(c("--mmlu-dir=postprocessed-results-test-reparsed"), DEFAULT_ARGS)
  expect_equal(args$mmlu_dir, "postprocessed-results-test-reparsed")
})

# --- 19. parse_args(): --piqa-dir override for the Global PIQA input directory -------
# Mirrors --mmlu-dir: lets a run point at the (translated-instructions, English-framing-
# free) postprocessed directory without touching the hardcoded English-framed default in
# pooled-lmer.R.

test_that("DEFAULT_ARGS$piqa_dir defaults to NULL (backward-compat: postprocessed-results-global-piqa-nonparallel/)", {
  expect_null(DEFAULT_ARGS$piqa_dir)
})

test_that("parse_args() parses --piqa-dir as a plain string", {
  args <- parse_args(c("--piqa-dir=postprocessed-results-global-piqa-nonparallel-translated-instructions"), DEFAULT_ARGS)
  expect_equal(args$piqa_dir, "postprocessed-results-global-piqa-nonparallel-translated-instructions")
})

# --- 20. attach_mt(): fills the corrected `mt` column from an mt_variant-selected
# mt_quality.csv-derived column, but only when "mt" is actually requested as a predictor
# -- lets --predictors=...,mt work on the unadjusted path, which (unlike the adjusted/
# CSW-behavior path) never otherwise attaches a corrected `mt` column.

attach_mt_fixture <- function() {
  data.frame(
    language = c("sw", "yo"),
    mt_en2xx = c(70.1, 22.65),
    mt_xx2en = c(65.0, 20.0),
    mt_mean = c(67.55, 21.325),
    mt_directional = c(70.1, 22.65),
    stringsAsFactors = FALSE
  )
}

test_that("attach_mt() fills `mt` from the mt_variant-selected column when 'mt' is a requested predictor", {
  df <- attach_mt(attach_mt_fixture(), predictors = c("condition", "mt"), mt_variant = "en2xx")
  expect_equal(df$mt, df$mt_en2xx)
})

test_that("attach_mt() is a no-op (no `mt` column added) when 'mt' is not in predictors", {
  df <- attach_mt(attach_mt_fixture(), predictors = c("condition", "train_exs"), mt_variant = "en2xx")
  expect_null(df$mt)
})

test_that("attach_mt() selects the right column per mt_variant", {
  df_mean <- attach_mt(attach_mt_fixture(), predictors = "mt", mt_variant = "mean_both")
  expect_equal(df_mean$mt, df_mean$mt_mean)
  df_dir <- attach_mt(attach_mt_fixture(), predictors = "mt", mt_variant = "directional")
  expect_equal(df_dir$mt, df_dir$mt_directional)
})

test_that("attach_mt() errors when 'mt' is requested with mt_variant='none' or more than one variant", {
  expect_error(attach_mt(attach_mt_fixture(), predictors = "mt", mt_variant = "none"), "mt_variant")
  expect_error(attach_mt(attach_mt_fixture(), predictors = "mt", mt_variant = c("en2xx", "mean_both")), "mt_variant")
})

test_that("existing backward-compat flags still parse correctly alongside the new ones", {
  args <- parse_args(
    c("--include-matrix-lang", "--skip-dv-models", "--tag=x", "--train-exs=raw"),
    DEFAULT_ARGS
  )
  expect_true(args$include_matrix_lang)
  expect_true(args$skip_dv_models)
  expect_equal(args$tag, "x")
  expect_equal(args$train_exs, "raw")
  expect_false(args$skip_unadjusted)
  expect_equal(args$vif_mode, "once")
  expect_equal(args$vif_cutoff, VIF_THRESHOLD)
})

# --- recode_boundary() / normalize_predictors(skip=) / BOUNDARY_PREDICTORS ---
# Covers the boundary-aware recoding this file gained so that
# notebooks/pooled-lmer.R's unadjusted and adjusted (behavior) models can be fit on
# the SAME rows, instead of the adjusted model silently dropping every row with no
# code-switching inside <think> (see scripts/recode_csw_rows.py, which produces the
# switch_prompt_reasoning/switch_reasoning_answer/intra_reasoning_csw/empty_reasoning
# columns this expects as input).
#
# intra_reasoning_csw is sourced from INSTANCE-level LID (a different detector than
# the word-level LID cmi/m_index/i_index/burstiness/memory are computed from -- see
# scripts/recode_csw_rows.py's module docstring), so it is the single gate for all
# five metrics, including memory -- there is no separate memory_defined column any
# more. Row 5 below models the resulting disagreement case: intra_reasoning_csw=1
# (instance-level says CSW) but memory is still word-level NaN for that row.

recode_boundary_fixture <- function() {
  data.frame(
    id = as.character(1:6),
    # Row 1: switches inside <think> (intra_reasoning_csw), and has a rating.
    # Row 2: same, no rating (fluency_rating/accuracy_rating NA).
    # Row 3-4: monolingual reasoning (no intra CSW) -- cmi/m_index/i_index/burstiness
    #          are structural zeros/NaN, matching what recode_csw_rows.py emits.
    # Row 5: intra_reasoning_csw=1 (instance-level), but memory is still word-level
    #        NaN for this row (detector disagreement) -- memory_w must fall back to 0
    #        for this row without corrupting rows 1-2's memory_w z-score.
    # Row 6: empty reasoning.
    cmi = c(10, 20, 0, 0, 5, 0),
    m_index = c(0.5, 0.7, 0, 0, 0.3, 0),
    i_index = c(0.4, 0.6, 0, 0, 0.2, 0),
    burstiness = c(0.1, -0.2, NaN, NaN, 0.0, NaN),
    memory = c(0.3, -0.1, NaN, NaN, NaN, NaN),
    fluency_rating = c(2, NA, NA, NA, 3, NA),
    accuracy_rating = c(3, NA, NA, NA, 1, NA),
    switch_prompt_reasoning = c(0, 1, 1, 0, 0, 0),
    switch_reasoning_answer = c(0, 1, 0, 0, 1, 0),
    intra_reasoning_csw = c(1, 1, 0, 0, 1, 0),
    empty_reasoning = c(0, 0, 0, 0, 0, 1),
    stringsAsFactors = FALSE
  )
}

test_that("recode_boundary() errors with a clear message when boundary columns are missing", {
  df <- data.frame(id = "1", cmi = 1, condition = "Base reasoning model")
  expect_error(recode_boundary(df), "recode_csw_rows.py")
})

test_that("recode_boundary() leaves no NA in any gated/flag column", {
  out <- recode_boundary(recode_boundary_fixture())
  gated <- c("cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w",
             "fluency_w", "accuracy_w", "rated_csw")
  for (col in gated) {
    expect_false(any(is.na(out[[col]])), info = col)
  }
})

test_that("recode_boundary() sets rated_csw and *_w rating columns from BOTH ratings present", {
  out <- recode_boundary(recode_boundary_fixture())
  expect_equal(out$rated_csw, c(1, 0, 0, 0, 1, 0))
  # Only rows 1 and 5 are rated (fluency 2 and 3); zscore() uses sample sd (ddof=1),
  # so two points z-score to +-1/sqrt(2), not +-1.
  expect_equal(sort(out$fluency_w[out$rated_csw == 1]), c(-1, 1) / sqrt(2))
  expect_equal(out$fluency_w[out$rated_csw == 0], rep(0, 4))
  expect_equal(out$accuracy_w[out$rated_csw == 0], rep(0, 4))
})

test_that("recode_boundary() gates fluency_w/accuracy_w by intra_reasoning_csw, not rated_csw", {
  df <- recode_boundary_fixture()
  # Row 3 (intra_reasoning_csw=0) given a rating: not gated in, so its *_w is 0 and
  # it does not enter the z-score of the CSW rows (1 and 5).
  df$fluency_rating[3] <- 100
  df$accuracy_rating[3] <- 100
  out <- recode_boundary(df)
  expect_equal(out$rated_csw[3], 1)  # audit column still reflects the rating
  expect_equal(out$fluency_w[out$intra_reasoning_csw == 0], rep(0, 3))
  expect_equal(out$accuracy_w[out$intra_reasoning_csw == 0], rep(0, 3))
  # Row 2: CSW but unrated -- falls back to 0 without corrupting rows 1/5.
  expect_equal(out$fluency_w[2], 0)
  expect_equal(sort(out$fluency_w[c(1, 5)]), c(-1, 1) / sqrt(2))
})

test_that("BOUNDARY_CSW_TERMS is BOUNDARY_PREDICTORS minus the design covariates", {
  expect_equal(
    BOUNDARY_CSW_TERMS,
    setdiff(BOUNDARY_PREDICTORS, c("dataset", "model", "condition", "train_exs"))
  )
  expect_false(any(c("rated_csw", "memory_defined") %in% BOUNDARY_CSW_TERMS))
})

test_that("recode_boundary() zscores cmi/m_index/i_index/burstiness only within intra_reasoning_csw==1, 0 elsewhere", {
  out <- recode_boundary(recode_boundary_fixture())
  expect_equal(out$cmi_w[out$intra_reasoning_csw == 0], rep(0, 3))
  expect_true(all(!is.na(out$cmi_w[out$intra_reasoning_csw == 1])))
  # 3 rows are gated in (1, 2, 5) with cmi 10, 20, 5 -- z-scored, mean 0.
  expect_equal(mean(out$cmi_w[out$intra_reasoning_csw == 1]), 0, tolerance = 1e-8)
})

test_that("recode_boundary() zscores memory only within intra_reasoning_csw==1, 0 elsewhere", {
  out <- recode_boundary(recode_boundary_fixture())
  expect_equal(out$memory_w[out$intra_reasoning_csw == 0], rep(0, 3))
  expect_true(all(!is.na(out$memory_w)))
})

test_that("recode_boundary() falls memory_w back to 0 on a gated-in row whose word-level memory is still NaN", {
  # Row 5: intra_reasoning_csw=1 (instance-level ground truth) but memory is NaN
  # (word-level metric undefined) -- a detector disagreement.
  out <- recode_boundary(recode_boundary_fixture())
  expect_equal(out$memory_w[5], 0)
  # Rows 1-2 (also gated in, with real memory values 0.3/-0.1) are not corrupted by
  # row 5's NA -- they still get non-zero, non-NA z-scores.
  expect_true(all(out$memory_w[1:2] != 0))
})

test_that("BOUNDARY_PREDICTORS names the gated/flag terms (no separate memory_defined or rated_csw) and excludes 'mt' (attached separately)", {
  expect_false("mt" %in% BOUNDARY_PREDICTORS)
  expect_false("memory_defined" %in% BOUNDARY_PREDICTORS)
  # rated_csw is an audit-only column: intra_reasoning_csw already gates the ratings.
  expect_false("rated_csw" %in% BOUNDARY_PREDICTORS)
  expect_false("rated_csw" %in% BOUNDARY_SKIP_NORMALIZE)
  expect_true(all(c(
    "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
    "empty_reasoning",
    "cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w", "fluency_w", "accuracy_w"
  ) %in% BOUNDARY_PREDICTORS))
})

test_that("normalize_predictors(skip=) leaves the named columns untouched", {
  df <- data.frame(x = c(0, 0, 0, 10, 10), flag = c(0, 0, 0, 1, 1))
  nz <- normalize_predictors(df, predictors = c("x", "flag"), mode = "auto", skip = "flag")
  expect_false(isTRUE(all.equal(nz$data$x, df$x)))  # x was still normalized
  expect_equal(nz$data$flag, df$flag)               # flag was skipped
  expect_false("flag" %in% nz$zscored)
})

test_that("normalize_predictors() with no skip= is unchanged from before (backward compatible)", {
  df <- data.frame(x = c(1, 2, 3, 4, 5))
  nz <- normalize_predictors(df, predictors = "x", mode = "auto")
  expect_equal(mean(nz$data$x), 0, tolerance = 1e-8)
})

test_that("--coding defaults to 'dropna' and accepts 'boundary'", {
  expect_equal(DEFAULT_ARGS$coding, "dropna")
  args <- parse_args(c("--coding=boundary"), DEFAULT_ARGS)
  expect_equal(args$coding, "boundary")
  expect_error(parse_args(c("--coding=bogus"), DEFAULT_ARGS), "coding")
})

test_that("BOUNDARY_CSW_DVS extends CSW_DVS with the three boundary-switch flags", {
  expect_equal(BOUNDARY_CSW_DVS, c(CSW_DVS, "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw"))
})

# --- read_jsonl_flat() -------------------------------------------------------

write_jsonl <- function(lines) {
  f <- tempfile(fileext = ".jsonl")
  writeLines(lines, f)
  f
}

test_that("read_jsonl_flat keeps one row per line when an array field has 2+ elements", {
  f <- write_jsonl('{"id": "a", "instance_lid": ["en", "am"], "matrix": {"top_languages": ["EN"], "max_count": 3}}')
  df <- read_jsonl_flat(f)
  expect_equal(nrow(df), 1)
  expect_equal(df$instance_lid, "en, am")
})

test_that("read_jsonl_flat handles a mix of 1-element, 2-element, and empty arrays", {
  f <- write_jsonl(c(
    '{"id": "a", "instance_lid": ["en"], "matrix": {"top_languages": ["EN"], "max_count": 1}}',
    '{"id": "b", "instance_lid": ["en", "am"], "matrix": {"top_languages": ["EN"], "max_count": 2}}',
    '{"id": "c", "instance_lid": [], "matrix": {"top_languages": ["EN"], "max_count": 3}}'
  ))
  df <- read_jsonl_flat(f)
  expect_equal(nrow(df), 3)
  expect_equal(df$instance_lid, c("en", "en, am", ""))
})

test_that("read_jsonl_flat turns bare NaN into NA but leaves NaN inside strings alone", {
  f <- write_jsonl(c(
    '{"id": "a", "cmi": NaN, "content": "NaNa NaN", "matrix": {"top_languages": ["EN"], "max_count": 1}}',
    '{"id": "b", "cmi": 0.5, "content": "x", "matrix": {"top_languages": ["EN"], "max_count": 1}}'
  ))
  df <- read_jsonl_flat(f)
  expect_true(is.numeric(df$cmi))
  expect_equal(df$cmi, c(NA, 0.5))
  expect_equal(substr(df$content[1], 1, 4), "NaNa")
})

test_that("read_jsonl_flat flattens matrix$top_languages into matrix_top_languages", {
  f <- write_jsonl(c(
    '{"id": "a", "matrix": {"top_languages": ["EN", "AM"], "max_count": 1}}',
    '{"id": "b", "matrix": {"top_languages": ["SW"], "max_count": 2}}'
  ))
  df <- read_jsonl_flat(f)
  expect_equal(df$matrix_top_languages, c("EN, AM", "SW"))
  expect_null(df$matrix$top_languages)
})

test_that("read_jsonl_flat returns NULL for an empty file", {
  f <- tempfile(fileext = ".jsonl")
  file.create(f)
  expect_null(read_jsonl_flat(f))
})

test_that("read_jsonl_flat matches the old per-line loader on a real non-recoded file", {
  real_file <- file.path(repo_root, "postprocessed-results-test", "mt-id-llama-test-v13-post.jsonl")
  skip_if_not(file.exists(real_file))
  # The per-line loader read_jsonl_flat() replaced, verbatim from notebooks/pooled-lmer.R.
  old_read <- function(file) {
    lines <- readLines(file, warn = FALSE)
    if (length(lines) == 0) return(NULL)
    lines <- gsub("\\bNaN\\b", "null", lines)
    data_list <- lapply(lines, function(x) {
      x_json <- jsonlite::fromJSON(x, simplifyDataFrame = TRUE)
      if (!is.null(x_json$matrix$top_languages)) {
        x_json$matrix_top_languages <- paste(x_json$matrix$top_languages, collapse = ", ")
      } else {
        x_json$matrix_top_languages <- NA
      }
      x_json$matrix$top_languages <- NULL
      x_json
    })
    dplyr::bind_rows(data_list)
  }
  old <- as.data.frame(old_read(real_file))
  new <- read_jsonl_flat(real_file)
  cols <- setdiff(names(old), "matrix")
  expect_setequal(setdiff(names(new), "matrix"), cols)
  for (col in cols) expect_equal(new[[col]], old[[col]], info = col)
})

# --- Saved models + parallel fits (--save-models / --reuse-models / --cores) ---------

test_that("new flags default to today's behavior (sequential, nothing saved)", {
  expect_equal(DEFAULT_ARGS$cores, 1)
  expect_null(DEFAULT_ARGS$save_models)
  expect_false(DEFAULT_ARGS$reuse_models)
  expect_false(DEFAULT_ARGS$skip_adjusted)
})

test_that("--cores/--save-models/--reuse-models/--skip-adjusted parse", {
  args <- parse_args(c("--cores=8", "--save-models=/tmp/x", "--reuse-models", "--skip-adjusted"), DEFAULT_ARGS)
  expect_identical(args$cores, 8)
  expect_equal(args$save_models, "/tmp/x")
  expect_true(args$reuse_models)
  expect_true(args$skip_adjusted)
})

test_that("--cores must be a positive integer", {
  expect_error(parse_args(c("--cores=0"), DEFAULT_ARGS), "--cores")
  expect_error(parse_args(c("--cores=abc"), DEFAULT_ARGS), "--cores")
})

test_that("--reuse-models requires --save-models", {
  expect_error(parse_args(c("--reuse-models"), DEFAULT_ARGS), "--save-models")
})

test_that("model_rds_path() nests by tag and makes analysis labels filename-safe", {
  expect_equal(
    model_rds_path("/d", "recoded-dv", "global-piqa", "dv:m_index", "en2xx"),
    "/d/recoded-dv/global-piqa__dv-m_index__en2xx.rds"
  )
  expect_equal(model_rds_path("/d", NULL, "pooled", "unadjusted", NA), "/d/untagged/pooled__unadjusted__(none).rds")
  expect_null(model_rds_path(NULL, "t", "pooled", "unadjusted", NA))
})

test_that("fit_or_load() with path=NULL just fits and writes nothing", {
  expect_equal(fit_or_load(NULL, function() 42), 42)
})

test_that("fit_or_load() saves on first call, reloads without fitting on reuse", {
  path <- file.path(tempfile(), "sub", "m.rds")
  expect_equal(fit_or_load(path, function() 42), 42)
  expect_true(file.exists(path))
  expect_equal(fit_or_load(path, function() stop("should not refit"), reuse = TRUE), 42)
})

test_that("fit_or_load() refuses to overwrite an existing model without reuse", {
  path <- tempfile(fileext = ".rds")
  saveRDS(1, path)
  expect_error(fit_or_load(path, function() 2), "overwrite")
  expect_equal(readRDS(path), 1)
})

test_that("fit_or_load() with reuse but no file fits and saves", {
  path <- tempfile(fileext = ".rds")
  expect_equal(fit_or_load(path, function() 7, reuse = TRUE), 7)
  expect_equal(readRDS(path), 7)
})

test_that("fit_or_load() does not save a NULL (failed) fit", {
  path <- tempfile(fileext = ".rds")
  expect_null(fit_or_load(path, function() NULL))
  expect_false(file.exists(path))
})

test_that("split_cores() stays within budget with >= 1 core per level", {
  expect_equal(split_cores(1, 3), list(outer = 1, inner = 1))
  expect_equal(split_cores(32, 3), list(outer = 3, inner = 10))
  expect_equal(split_cores(2, 3), list(outer = 2, inner = 1))
  s <- split_cores(160, 1)
  expect_equal(s, list(outer = 1, inner = 160))
})

test_that("par_map() returns results in input order for 1 and 2 cores, and replays worker output in order", {
  f <- function(x) { cat("item", x, "\n"); x^2 }
  out1 <- capture.output(r1 <- par_map(1:4, f, cores = 1))
  out2 <- capture.output(r2 <- par_map(1:4, f, cores = 2))
  expect_equal(r1, as.list((1:4)^2))
  expect_equal(r2, r1)
  expect_equal(out2, out1)
  expect_equal(out1, paste("item", 1:4, ""))
})

test_that("par_map() turns a worker error into NULL plus a message, not a crash", {
  f <- function(x) if (x == 2) stop("boom") else x
  out <- capture.output(r <- par_map(1:3, f, cores = 2))
  expect_equal(r, list(1L, NULL, 3L))
  expect_true(any(grepl("boom", out)))
})

test_that("dv_family() sends a 0/1 boundary flag to binomial and a metric to gaussian", {
  d <- data.frame(switch_reasoning_answer = c(0, 1, NA, 1), m_index = c(0.1, 0.5, NA, 0.9))
  expect_equal(dv_family(d, "switch_reasoning_answer"), "binomial")
  expect_equal(dv_family(d, "m_index"), "gaussian")
})

test_that("slim_model_env() drops the captured data frame but keeps the model usable after reload", {
  skip_if_not_installed("lme4")
  suppressPackageStartupMessages(library(lme4))
  fit <- local({
    set.seed(1)
    big <- data.frame(y = rnorm(2000), x = rnorm(2000), g = sample(letters, 2000, TRUE),
                      junk = strrep("a", 2000))
    mk <- function(data) as.formula("y ~ x + (1 | g)")
    f <- mk(big)
    fit_data <- big
    lmer(f, data = fit_data)
  })
  slim <- slim_model_env(fit)
  expect_lt(length(serialize(slim, NULL)), length(serialize(fit, NULL)) / 3)
  path <- tempfile(fileext = ".rds")
  saveRDS(slim, path)
  back <- readRDS(path)
  expect_equal(fixef(back), fixef(fit))
  # update() (used by MuMIn::r.squaredGLMM's null-model refit) still finds its data.
  null_fit <- update(back, . ~ 1 + (1 | g))
  expect_equal(nobs(null_fit), nobs(fit))
})

test_that("par_map() with cores = 1 is plain lapply(): errors propagate, as in the old loops", {
  expect_error(par_map(1:2, function(x) stop("boom"), cores = 1), "boom")
})

test_that("vif_refit_label() names a VIF-refit step by the fixed terms dropped so far", {
  f <- as.formula("y ~ dataset + model + condition + (1 | language) + (1 | id)")
  expect_equal(vif_refit_label("adjusted", c("dataset", "model", "condition", "train_exs", "mt"), f),
               "adjusted_vif-minus-train_exs+mt")
})

test_that("assert_no_saved_models() stops before fitting when the tag dir already has models", {
  dir <- tempfile()
  expect_silent(assert_no_saved_models(dir, "t", reuse = FALSE))
  dir.create(file.path(dir, "t"), recursive = TRUE)
  saveRDS(1, file.path(dir, "t", "pooled__unadjusted__(none).rds"))
  expect_error(assert_no_saved_models(dir, "t", reuse = FALSE), "--reuse-models")
  expect_silent(assert_no_saved_models(dir, "t", reuse = TRUE))
  expect_silent(assert_no_saved_models(NULL, "t", reuse = FALSE))
})

test_that("--fast-glmer is off by default (nAGQ = 1, today's fits) and parses to TRUE", {
  expect_false(DEFAULT_ARGS$fast_glmer)
  expect_equal(glmer_nagq(DEFAULT_ARGS), 1L)
  args <- parse_args(c("--fast-glmer"), DEFAULT_ARGS)
  expect_true(args$fast_glmer)
  expect_equal(glmer_nagq(args), 0L)
})

# --- --print-formulas: flags-only preview of every regression a command would fit ----

preview_of <- function(argv) preview_formulas(parse_args(argv, DEFAULT_ARGS))
fit_line <- function(lines, label) {
  hit <- grep(label, lines, fixed = TRUE, value = TRUE)
  expect_length(hit, 1)
  hit
}

test_that("--print-formulas is off by default and parses", {
  expect_false(DEFAULT_ARGS$print_formulas)
  expect_true(parse_args(c("--print-formulas"), DEFAULT_ARGS)$print_formulas)
})

test_that("format_formula() builds the same string build_formula() fits (no drift)", {
  d <- data.frame(y = c(0, 1, 0, 1), a = c(1, 2, 3, 4), b = factor(c("x", "y", "x", "y")), g = c("p", "q", "p", "q"))
  expect_equal(format_formula("y", c("a", "b"), "g"), build_formula("y", c("a", "b"), "g", d)$formula_str)
})

test_that("default flags: pooled unadjusted keeps dataset; a single-dataset scope drops it with a reason", {
  lines <- preview_of(character(0))
  expect_match(fit_line(lines, "[ pooled / unadjusted ]"),
               "correct ~ dataset + model + condition + (1 | language) + (1 | id)", fixed = TRUE)
  piqa <- fit_line(lines, "[ global-piqa / unadjusted ]")
  expect_match(piqa, "correct ~ model + condition + (1 | language) + (1 | id)", fixed = TRUE)
  i <- match(piqa, lines)
  expect_match(lines[i + 1], "dropped: dataset (single-dataset scope)", fixed = TRUE)
  expect_match(piqa, "logistic (glmer)", fixed = TRUE)
})

test_that("the recommended heatmap command previews exactly the 10 metric models per scope, with mt", {
  lines <- preview_of(c("--coding=boundary", "--mt-variant=en2xx", "--skip-unadjusted", "--skip-adjusted"))
  expect_false(any(grepl("unadjusted ]|adjusted /", lines)))
  for (scope in c("pooled", "global-mmlu", "global-piqa")) {
    expect_length(grep(sprintf("[ %s / dv:", scope), lines, fixed = TRUE), length(BOUNDARY_CSW_DVS))
  }
  expect_match(fit_line(lines, "[ global-piqa / dv:m_index / en2xx ]"),
               "m_index ~ model + condition + train_exs + mt + (1 | language) + (1 | id)   [linear (lmer)]", fixed = TRUE)
  expect_match(fit_line(lines, "[ pooled / dv:switch_prompt_reasoning / en2xx ]"), "logistic (glmer)", fixed = TRUE)
})

test_that("--mt-variant=none previews the metric models without mt", {
  lines <- preview_of(c("--mt-variant=none", "--skip-unadjusted", "--skip-adjusted"))
  l <- fit_line(lines, "[ global-mmlu / dv:cmi / none ]")
  expect_false(grepl("mt", sub(".*\\] ", "", sub("   \\[.*", "", l))))
})

test_that("adjusted models use the boundary predictor set under --coding=boundary, plus mt", {
  lines <- preview_of(c("--coding=boundary", "--mt-variant=en2xx", "--skip-unadjusted", "--skip-dv-models"))
  l <- fit_line(lines, "[ pooled / adjusted / en2xx ]")
  expect_match(l, paste("correct ~", paste(c(BOUNDARY_PREDICTORS, "mt"), collapse = " + ")), fixed = TRUE)
})

test_that("one language drops mt (one MT score per language) and the language random intercept", {
  lines <- preview_of(c("--languages=sw", "--mt-variant=en2xx", "--skip-unadjusted", "--skip-adjusted"))
  l <- fit_line(lines, "[ global-piqa / dv:cmi / en2xx ]")
  expect_match(l, "cmi ~ model + condition + train_exs + (1 | id)", fixed = TRUE)
  dropped <- lines[match(l, lines) + 1]
  expect_match(dropped, "mt (one language selected", fixed = TRUE)
  expect_match(dropped, "(1 | language) (one language selected)", fixed = TRUE)
})

test_that("a single --models / --conditions value drops that factor", {
  lines <- preview_of(c("--models=Qwen/Qwen3-8B", "--conditions=Base reasoning model,Fine-tune for reasoning in English",
                        "--scopes=global-mmlu", "--skip-adjusted", "--skip-dv-models"))
  l <- fit_line(lines, "[ global-mmlu / unadjusted ]")
  expect_match(l, "correct ~ condition + (1 | language) + (1 | id)", fixed = TRUE)
  expect_match(lines[match(l, lines) + 1], "model (one model selected)", fixed = TRUE)
})

test_that("--predictors / --drop-covariates are applied as in the real run", {
  lines <- preview_of(c("--drop-covariates=train_exs", "--mt-variant=en2xx", "--scopes=pooled", "--skip-unadjusted", "--skip-adjusted"))
  expect_match(fit_line(lines, "[ pooled / dv:memory / en2xx ]"),
               "memory ~ dataset + model + condition + mt + (1 | language) + (1 | id)", fixed = TRUE)
  lines <- preview_of(c("--predictors=model,condition", "--scopes=pooled", "--skip-adjusted", "--skip-dv-models"))
  expect_match(fit_line(lines, "[ pooled / unadjusted ]"), "correct ~ model + condition + (1 | language)", fixed = TRUE)
})

test_that("a scope outside --datasets is reported as skipped", {
  lines <- preview_of(c("--datasets=global-piqa", "--scopes=pooled,global-mmlu", "--skip-adjusted", "--skip-dv-models"))
  expect_true(any(grepl("global-mmlu.*skipped", lines)))
  expect_match(lines[match(fit_line(lines, "[ pooled / unadjusted ]"), lines) + 1], "dataset (single-dataset scope)", fixed = TRUE)
})

test_that("--include-matrix-lang adds matrix_lang to every scope's adjusted fits (kept if it qualifies)", {
  lines <- preview_of(c("--include-matrix-lang", "--mt-variant=en2xx", "--skip-unadjusted", "--skip-dv-models"))
  expect_match(fit_line(lines, "[ global-mmlu / adjusted / en2xx ]"), "+ matrix_lang +", fixed = TRUE)
  expect_match(fit_line(lines, "[ global-piqa / adjusted / en2xx ]"), "+ matrix_lang +", fixed = TRUE)
  without <- preview_of(c("--mt-variant=en2xx", "--skip-unadjusted", "--skip-dv-models"))
  expect_false(grepl("matrix_lang", fit_line(without, "[ global-piqa / adjusted / en2xx ]")))
})

test_that("the preview ends with the flags-only caveat", {
  lines <- preview_of(character(0))
  expect_true(any(grepl("flags only", lines)))
  expect_true(any(grepl("VIF", lines)))
})

# --- dv_fit_data(): two-part (hurdle) DV subset under --coding=boundary --------

dv_fit_fixture <- function() {
  data.frame(
    intra_reasoning_csw = c(1, 0, 1, 0),
    cmi = c(10, 0, 20, 0), burstiness = c(0.1, NaN, 0.2, NaN),
    fluency_rating = c(3, NA, 4, NA), switch_prompt_reasoning = c(0, 1, 0, 1)
  )
}

test_that("dv_fit_data() keeps only intra_reasoning_csw == 1 rows for word-level metric DVs under boundary", {
  df <- dv_fit_fixture()
  for (dv in WORD_LID_METRIC_DVS) {
    expect_equal(dv_fit_data(df, dv, "boundary")$intra_reasoning_csw, c(1, 1), info = dv)
  }
})

test_that("dv_fit_data() leaves ratings and boundary-flag DVs on every row under boundary", {
  df <- dv_fit_fixture()
  for (dv in c("fluency_rating", "accuracy_rating", "switch_prompt_reasoning",
               "switch_reasoning_answer", "intra_reasoning_csw")) {
    expect_identical(dv_fit_data(df, dv, "boundary"), df, info = dv)
  }
})

test_that("dv_fit_data() is a no-op under dropna", {
  df <- dv_fit_fixture()
  expect_identical(dv_fit_data(df, "cmi", "dropna"), df)
})

test_that("WORD_LID_METRIC_DVS is exactly the five word-level metrics, all in CSW_DVS", {
  expect_setequal(WORD_LID_METRIC_DVS, c("cmi", "m_index", "i_index", "burstiness", "memory"))
  expect_true(all(WORD_LID_METRIC_DVS %in% CSW_DVS))
})

# --- matrix_lang (--include-matrix-lang), now applied to every scope -----------------

matrix_lang_fixture <- function(tops, language = "sw") {
  data.frame(language = language, matrix_top_languages = tops, stringsAsFactors = FALSE)
}

test_that("derive_matrix_lang() codes same / English / other against the row's language", {
  out <- derive_matrix_lang(matrix_lang_fixture(c("SW", "en", "fr", NA)))
  expect_equal(as.character(out$matrix_lang), c(
    "Matrix language same", "Matrix language English", "Matrix language other", "Matrix language other"
  ))
  expect_equal(levels(out$matrix_lang)[1], "Matrix language same")  # reference level
})

test_that("matrix_lang_qualifies() drops a constant-English frame", {
  df <- derive_matrix_lang(matrix_lang_fixture(rep("en", 200)))
  expect_false(suppressWarnings(matrix_lang_qualifies(df, "test")))
})

test_that("matrix_lang_qualifies() keeps an 85/10/5 frame (translated-instructions PIQA shape)", {
  df <- derive_matrix_lang(matrix_lang_fixture(c(rep("en", 85), rep("sw", 10), rep("fr", 5))))
  expect_true(matrix_lang_qualifies(df, "test"))
})

test_that("--include-matrix-lang previews matrix_lang for the global-piqa and pooled scopes too", {
  lines <- preview_of(c("--include-matrix-lang", "--skip-unadjusted", "--skip-dv-models", "--mt-variant=en2xx"))
  adjusted <- grep("adjusted / en2xx", lines, value = TRUE)
  for (scope in c("pooled", "global-mmlu", "global-piqa")) {
    expect_true(any(grepl("matrix_lang", grep(paste0("\\[ ", scope, " "), adjusted, value = TRUE))), info = scope)
  }
})

# --- matrix-language DVs (--dv-models=matrix_english,matrix_other) --------------------

test_that("derive_matrix_dvs() codes each matrix level against 'same', NA for the third level", {
  out <- derive_matrix_dvs(matrix_lang_fixture(c("SW", "en", "fr", NA)))
  expect_equal(out$matrix_english, c(0, 1, NA, NA))
  expect_equal(out$matrix_other, c(0, NA, 1, 1))
  expect_true("matrix_lang" %in% names(out))
})

test_that("both matrix DVs are fit binomial by dv_family() and previewed as logistic", {
  out <- derive_matrix_dvs(matrix_lang_fixture(c("sw", "en", "fr", "sw")))
  for (dv in MATRIX_LANG_DVS) {
    expect_equal(dv_family(out, dv), "binomial")
    expect_equal(.preview_family(dv), "logistic (glmer)")
  }
})

test_that("--dv-models defaults to NULL and resolve_dv_list() keeps today's lists", {
  expect_null(parse_args(character(0), DEFAULT_ARGS)$dv_models)
  expect_equal(resolve_dv_list(parse_args(character(0), DEFAULT_ARGS)), CSW_DVS)
  expect_equal(resolve_dv_list(parse_args("--coding=boundary", DEFAULT_ARGS)), BOUNDARY_CSW_DVS)
})

test_that("--dv-models replaces the DV list and rejects unknown names", {
  args <- parse_args(c("--coding=boundary", "--dv-models=matrix_english,matrix_other"), DEFAULT_ARGS)
  expect_equal(args$dv_models, MATRIX_LANG_DVS)
  expect_equal(resolve_dv_list(args), MATRIX_LANG_DVS)
  expect_error(parse_args("--dv-models=matrix_englsh", DEFAULT_ARGS), "dv-models")
})

test_that("--dv-models previews exactly the requested DV fits per scope, with the heatmap RHS", {
  lines <- preview_of(c("--coding=boundary", "--mt-variant=en2xx", "--skip-unadjusted", "--skip-adjusted",
                        "--dv-models=matrix_english,matrix_other"))
  for (scope in c("pooled", "global-mmlu", "global-piqa")) {
    expect_length(grep(sprintf("[ %s / dv:", scope), lines, fixed = TRUE), 2)
  }
  expect_match(fit_line(lines, "[ pooled / dv:matrix_english / en2xx ]"),
               "matrix_english ~ dataset + model + condition + train_exs + mt + (1 | language) + (1 | id)   [logistic (glmer)]",
               fixed = TRUE)
})

# --- Taxonomy (Figure 2) recode: notebooks/taxonomy-lmer-recoded.R ---------------

test_that("TAXONOMY_BOUNDARY_PREDICTORS is BOUNDARY_PREDICTORS without condition/train_exs", {
  expect_equal(TAXONOMY_BOUNDARY_PREDICTORS, setdiff(BOUNDARY_PREDICTORS, c("condition", "train_exs")))
  expect_true(all(c("dataset", "model", "intra_reasoning_csw", "cmi_w") %in% TAXONOMY_BOUNDARY_PREDICTORS))
})

test_that("taxonomy_question_id maps dataset__model__lang__qid to dataset::qid", {
  ids <- c("Global MMLU Lite__DeepSeek-R1__ar__astronomy/test/5", "UniMoral__Phi-4-mini-reasoning__ar__RQ1_526",
           "MMLU ProX Lite__gemma-3-4b-it__th__222")
  expect_equal(taxonomy_question_id(ids),
               c("Global MMLU Lite::astronomy/test/5", "UniMoral::RQ1_526", "MMLU ProX Lite::222"))
})

test_that("taxonomy_question_id is shared across models and languages for the same question", {
  ids <- c("Global MMLU Lite__m1__ar__q/1", "Global MMLU Lite__m2__sw__q/1")
  expect_equal(length(unique(taxonomy_question_id(ids))), 1)
})

test_that("taxonomy_question_id keeps a qid that itself contains __", {
  expect_equal(taxonomy_question_id("DS__m__ar__a__b"), "DS::a__b")
})

test_that("prepare_taxonomy_df coerces correct and adds dataset / question id / factors", {
  df <- data.frame(
    id = c("Global MMLU Lite__m1__ar__q1", "UniMoral__m2__ar__q2"),
    correct = c("True", "False"), model = c("m1", "m2"), language = c("ar", "ar"),
    stringsAsFactors = FALSE
  )
  out <- prepare_taxonomy_df(df)
  expect_equal(out$correct, c(1L, 0L))
  expect_equal(as.character(out$dataset), c("Global MMLU Lite", "UniMoral"))
  expect_true(is.factor(out$dataset) && is.factor(out$model))
  expect_equal(out$id, c("Global MMLU Lite::q1", "UniMoral::q2"))
  expect_equal(out$trace_id, df$id)
})

test_that("prepare_taxonomy_df accepts logical correct", {
  df <- data.frame(id = "D__m__ar__q", correct = TRUE, model = "m", language = "ar")
  expect_equal(prepare_taxonomy_df(df)$correct, 1L)
})

test_that("parse_taxonomy_args defaults to taxonomy-lmer-recoded with no tag", {
  a <- parse_taxonomy_args(character(0))
  expect_equal(a$in_dir, "taxonomy-lmer-recoded")
  expect_equal(a$tag, "")
})

test_that("parse_taxonomy_args reads --in-dir and --tag", {
  a <- parse_taxonomy_args(c("--in-dir=taxonomy-lmer-recoded-rescored", "--tag=rescored"))
  expect_equal(a$in_dir, "taxonomy-lmer-recoded-rescored")
  expect_equal(a$tag, "rescored")
})

test_that("parse_taxonomy_args rejects unknown flags", {
  expect_error(parse_taxonomy_args("--bogus=1"), "bogus")
})

test_that("taxonomy_output_name appends the tag only when set", {
  expect_equal(taxonomy_output_name("taxonomy_glmer_coefs_boundary", "csv", ""), "taxonomy_glmer_coefs_boundary.csv")
  expect_equal(taxonomy_output_name("taxonomy_glmer_coefs_boundary", "csv", "rescored"),
               "taxonomy_glmer_coefs_boundary_rescored.csv")
})

# --- Average marginal effects (compute_ames) -------------------------------------------

ame_toy_df <- function() {
  set.seed(1)
  n <- 600
  df <- data.frame(
    condition = factor(sample(c("base", "a", "b"), n, replace = TRUE), levels = c("base", "a", "b")),
    x = rnorm(n),
    flag = rbinom(n, 1, 0.4),
    grp = factor(sample(letters[1:8], n, replace = TRUE))
  )
  eta <- -0.3 + 0.8 * (df$condition == "a") - 0.5 * (df$condition == "b") + 0.6 * df$x + 0.7 * df$flag
  df$correct <- rbinom(n, 1, plogis(eta + rnorm(8, sd = 0.7)[as.integer(df$grp)]))
  df
}

test_that("compute_ames on a saturated factor glm reproduces raw accuracy differences and SEs", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition, data = df, family = binomial)
  out <- compute_ames(m, "condition")
  p <- c(tapply(df$correct, df$condition, mean))
  n <- table(df$condition)
  expect_equal(out$term, c("conditiona", "conditionb"))
  expect_equal(out$estimate, unname(p[c("a", "b")] - p[["base"]]), tolerance = 1e-6)
  expect_equal(out$p_ref, rep(p[["base"]], 2), tolerance = 1e-6)
  expect_equal(out$p_focal, unname(p[c("a", "b")]), tolerance = 1e-6)
  se <- sqrt(p[c("a", "b")] * (1 - p[c("a", "b")]) / n[c("a", "b")] + p[["base"]] * (1 - p[["base"]]) / n[["base"]])
  expect_equal(out$std.error, unname(as.numeric(se)), tolerance = 1e-4)
  expect_equal(out$conf.low, out$estimate - qnorm(0.975) * out$std.error)
  expect_equal(out$contrast, c("a - base", "b - base"))
})

# Finite-difference delta-method SE for a glm AME, independent of compute_ames' gradient.
fd_ame_se <- function(m, f0, f1) {
  b <- coef(m)
  tt <- delete.response(terms(m))
  X0 <- model.matrix(tt, f0, xlev = m$xlevels)
  X1 <- model.matrix(tt, f1, xlev = m$xlevels)
  ame <- function(bb) mean(plogis(X1 %*% bb)) - mean(plogis(X0 %*% bb))
  g <- sapply(seq_along(b), function(j) { h <- 1e-6; e <- replace(b * 0, j, h); (ame(b + e) - ame(b - e)) / (2 * h) })
  sqrt(drop(t(g) %*% vcov(m) %*% g))
}

test_that("compute_ames on a continuous predictor is the average effect of a +delta shift", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition + x + flag, data = df, family = binomial)
  out <- compute_ames(m, "x")
  shifted <- transform(df, x = x + 1)
  p0 <- mean(predict(m, df, type = "response"))
  p1 <- mean(predict(m, shifted, type = "response"))
  expect_equal(nrow(out), 1)
  expect_equal(out$term, "x")
  expect_equal(out$contrast, "+1")
  expect_equal(out$estimate, p1 - p0, tolerance = 1e-8)
  expect_equal(out$p_ref, p0, tolerance = 1e-8)
  expect_equal(out$std.error, fd_ame_se(m, df, shifted), tolerance = 1e-5)
  out2 <- compute_ames(m, "x", delta = 0.5)
  expect_equal(out2$contrast, "+0.5")
  expect_equal(out2$estimate, mean(predict(m, transform(df, x = x + 0.5), type = "response")) - p0, tolerance = 1e-8)
})

test_that("compute_ames on a 0/1 numeric predictor compares everyone at 1 vs. everyone at 0", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition + x + flag, data = df, family = binomial)
  out <- compute_ames(m, "flag")
  f0 <- transform(df, flag = 0)
  f1 <- transform(df, flag = 1)
  expect_equal(out$term, "flag")
  expect_equal(out$contrast, "1 - 0")
  expect_equal(out$estimate, mean(predict(m, f1, type = "response")) - mean(predict(m, f0, type = "response")), tolerance = 1e-8)
  expect_equal(out$std.error, fd_ame_se(m, f0, f1), tolerance = 1e-5)
})

test_that("compute_ames factor SE matches a finite-difference delta method in an adjusted glm", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition + x + flag, data = df, family = binomial)
  out <- compute_ames(m, "condition")
  f0 <- transform(df, condition = factor("base", levels = levels(condition)))
  f1 <- transform(df, condition = factor("b", levels = levels(condition)))
  expect_equal(out$std.error[out$term == "conditionb"], fd_ame_se(m, f0, f1), tolerance = 1e-5)
})

test_that("compute_ames(by=) averages the same counterfactuals within each level of a model-frame column", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition + x + grp, data = df, family = binomial)
  overall <- compute_ames(m, "condition")
  out <- compute_ames(m, "condition", by = "grp")
  expect_equal(nrow(out), 2 * nlevels(df$grp))
  expect_equal(unique(out$by), "grp")
  expect_setequal(unique(out$by_level), levels(df$grp))
  ga <- out[out$term == "conditiona", ]
  expect_equal(sum(ga$n), nrow(df))
  # n-weighted mean of subgroup AMEs = overall AME (same counterfactual predictions)
  expect_equal(sum(ga$estimate * ga$n) / sum(ga$n), overall$estimate[overall$term == "conditiona"], tolerance = 1e-10)
  # one subgroup by hand
  sub <- df$grp == "c"
  f0 <- transform(df, condition = factor("base", levels = levels(condition)))[sub, ]
  f1 <- transform(df, condition = factor("a", levels = levels(condition)))[sub, ]
  expect_equal(ga$estimate[ga$by_level == "c"],
               mean(predict(m, f1, type = "response")) - mean(predict(m, f0, type = "response")), tolerance = 1e-8)
  expect_equal(ga$std.error[ga$by_level == "c"], fd_ame_se(m, f0, f1), tolerance = 1e-5)
})

test_that("compute_ames(by=NULL) keeps the original output columns (backward compatible)", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition, data = df, family = binomial)
  expect_equal(names(compute_ames(m, "condition")),
               c("term", "focal", "contrast", "estimate", "std.error", "p_ref", "p_focal",
                 "conf.low", "conf.high", "re"))
})

test_that("compute_ames(by=) rejects a column that is not in the model frame", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition, data = df, family = binomial)
  expect_error(compute_ames(m, "condition", by = "grp"), "not a variable in the model frame")
})

test_that("compute_ames on a glmer: re='fitted' differs from re='none', and by= works on a grouping factor", {
  skip_if_not_installed("lme4")
  df <- ame_toy_df()
  m <- suppressMessages(lme4::glmer(correct ~ condition + x + (1 | grp), data = df, family = binomial))
  fitted_re <- compute_ames(m, "condition", re = "fitted")
  none_re <- compute_ames(m, "condition", re = "none")
  expect_equal(fitted_re$re, c("fitted", "fitted"))
  expect_false(isTRUE(all.equal(fitted_re$p_ref, none_re$p_ref)))
  # with fitted REs, the reference-level average tracks the observed base accuracy
  by_grp <- compute_ames(m, "condition", by = "grp")
  expect_setequal(unique(by_grp$by_level), levels(df$grp))
  a <- by_grp[by_grp$term == "conditiona", ]
  expect_equal(sum(a$estimate * a$n) / sum(a$n), fitted_re$estimate[1], tolerance = 1e-10)
})

test_that("ames_for_fit stacks overall + per-group AMEs, tagged with scope/analysis", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition + x + grp, data = df, family = binomial)
  out <- ames_for_fit(m, scope = "pooled", analysis = "unadjusted", by_vars = c(NA, "grp"))
  expect_equal(names(out), AME_COLUMNS)
  expect_true(all(out$scope == "pooled") && all(out$analysis == "unadjusted"))
  overall <- out[out$by == "(all)", ]
  expect_equal(overall$term, c("conditiona", "conditionb"))
  expect_equal(overall$by_level, c("(all)", "(all)"))
  expect_equal(overall$n, rep(nrow(df), 2))
  expect_equal(overall$estimate, compute_ames(m, "condition")$estimate)
  expect_equal(sum(out$by == "grp"), 2 * nlevels(df$grp))
})

test_that("ames_for_fit skips by-variables absent from the model frame", {
  df <- ame_toy_df()
  m <- glm(correct ~ condition, data = df, family = binomial)
  out <- ames_for_fit(m, "pooled", "unadjusted", by_vars = c(NA, "language", "model"))
  expect_equal(unique(out$by), "(all)")
})

test_that("ames_for_fit returns zero rows (same columns) for NULL, gaussian, or focal-less fits", {
  df <- ame_toy_df()
  expect_equal(nrow(ames_for_fit(NULL, "pooled", "unadjusted")), 0)
  expect_equal(names(ames_for_fit(NULL, "pooled", "unadjusted")), AME_COLUMNS)
  lm_fit <- glm(x ~ condition, data = df, family = gaussian)
  expect_equal(nrow(ames_for_fit(lm_fit, "pooled", "unadjusted")), 0)
  no_focal <- glm(correct ~ x, data = df, family = binomial)
  expect_equal(nrow(suppressWarnings(ames_for_fit(no_focal, "pooled", "unadjusted"))), 0)
})

test_that("--skip-ames parses to skip_ames = TRUE; default is FALSE", {
  expect_false(parse_args(character(0), DEFAULT_ARGS)$skip_ames)
  expect_true(parse_args(c("--skip-ames"), DEFAULT_ARGS)$skip_ames)
})

# --- Interaction fit (--ames-interaction) -----------------------------------------------

int_toy_df <- function(n = 900) {
  set.seed(3)
  data.frame(
    correct = rbinom(n, 1, 0.5),
    dataset = factor(sample(c("global-mmlu", "global-piqa"), n, TRUE)),
    model = factor(sample(c("m1", "m2"), n, TRUE)),
    condition = factor(sample(c("base", "a"), n, TRUE), levels = c("base", "a")),
    language = factor(sample(c("am", "sw", "yo"), n, TRUE)),
    id = factor(sample(1:50, n, TRUE))
  )
}

test_that("interaction_formula_info moves language to fixed and adds both interactions", {
  df <- int_toy_df()
  fi <- build_formula("correct", c("dataset", "model", "condition"), c("language", "id"), df)
  out <- interaction_formula_info(fi)
  expect_equal(out$kept_fixed, c("dataset", "model", "condition", "language", "condition:model", "condition:language"))
  expect_equal(out$kept_groups, "id")
  expect_equal(out$formula_str,
               "correct ~ dataset + model + condition + language + condition:model + condition:language + (1 | id)")
  expect_s3_class(out$formula, "formula")
})

test_that("interaction_formula_info skips an interaction whose component was dropped", {
  df <- int_toy_df()
  df$model <- factor("m1")
  fi <- build_formula("correct", c("dataset", "model", "condition"), c("language", "id"), df)
  out <- interaction_formula_info(fi)
  expect_false("condition:model" %in% out$kept_fixed)
  expect_true("condition:language" %in% out$kept_fixed)
  expect_true(any(grepl("condition:model", out$dropped)))
})

test_that("compute_ames on a saturated condition*model glm gives per-model cell-mean differences", {
  df <- int_toy_df()
  m <- glm(correct ~ condition * model, data = df, family = binomial)
  out <- compute_ames(m, "condition", by = "model")
  cell <- tapply(df$correct, list(df$condition, df$model), mean)
  expect_equal(out$estimate[out$by_level == "m1"], cell["a", "m1"] - cell["base", "m1"], tolerance = 1e-6)
  expect_equal(out$estimate[out$by_level == "m2"], cell["a", "m2"] - cell["base", "m2"], tolerance = 1e-6)
})

support_toy_df <- function() {
  df <- int_toy_df(1200)
  df$condition <- factor(as.character(df$condition), levels = c("base", "a", "g"))
  # condition "g" is only ever observed for model m1 (like the Gemma-teacher conditions / Qwen)
  idx <- which(df$model == "m1")[1:200]
  df$condition[idx] <- "g"
  df
}

test_that("compute_ames(support=) averages a condition only over support groups that observed it", {
  df <- support_toy_df()
  m <- suppressWarnings(glm(correct ~ condition * model, data = df, family = binomial))
  out <- compute_ames(m, "condition", support = "model")
  rows_m1 <- df$model == "m1"
  f0 <- transform(df, condition = factor("base", levels = levels(condition)))[rows_m1, ]
  f1 <- transform(df, condition = factor("g", levels = levels(condition)))[rows_m1, ]
  expect_equal(out$estimate[out$term == "conditiong"],
               mean(predict(m, f1, type = "response")) - mean(predict(m, f0, type = "response")), tolerance = 1e-8)
  # condition a is observed in both models: same as no support restriction
  expect_equal(out$estimate[out$term == "conditiona"],
               compute_ames(m, "condition")$estimate[1], tolerance = 1e-10)
  by_model <- compute_ames(m, "condition", support = "model", by = "model")
  expect_equal(nrow(by_model[by_model$term == "conditiong", ]), 1)
  expect_equal(by_model$by_level[by_model$term == "conditiong"], "m1")
  expect_equal(by_model$n[by_model$term == "conditiong"], sum(rows_m1))
})

test_that("compute_ames(support=NULL) is unchanged and support must be a model-frame column", {
  df <- int_toy_df()
  m <- glm(correct ~ condition + model, data = df, family = binomial)
  expect_equal(compute_ames(m, "condition", support = NULL), compute_ames(m, "condition"))
  expect_error(compute_ames(m, "condition", support = "language"), "not a variable in the model frame")
})

test_that("ames_for_fit passes support through", {
  df <- support_toy_df()
  m <- suppressWarnings(glm(correct ~ condition * model, data = df, family = binomial))
  out <- ames_for_fit(m, "pooled", "interaction", by_vars = c(NA, "model"), support = "model")
  g <- out[out$term == "conditiong", ]
  expect_equal(g$by_level, c("(all)", "m1"))
  expect_equal(g$n, rep(sum(df$model == "m1"), 2))
})

# Like Yoruba in the real data: condition "a" was never run for language "yo", so the
# interaction fit's a:yo column is aliased and its "AME" would be a main-effects extrapolation.
lang_gap_toy_df <- function() {
  df <- int_toy_df(1500)
  df <- df[!(df$language == "yo" & df$condition == "a"), ]
  droplevels(df)
}

test_that("compute_ames(support=) accepts several columns and drops unobserved condition x language cells", {
  df <- lang_gap_toy_df()
  m <- suppressWarnings(glm(correct ~ model + language + condition:model + condition:language,
                            data = df, family = binomial))
  by_lang <- compute_ames(m, "condition", by = "language", support = c("model", "language"))
  expect_setequal(by_lang$by_level[by_lang$term == "conditiona"], c("am", "sw"))
  # model-only support (the old behavior) still reports the extrapolated yo cell
  old <- compute_ames(m, "condition", by = "language", support = "model")
  expect_true("yo" %in% old$by_level[old$term == "conditiona"])
  # the overall AME averages over the supported (non-yo) rows only
  overall <- compute_ames(m, "condition", support = c("model", "language"), .keep_n = TRUE)
  expect_equal(overall$n[overall$term == "conditiona"], sum(df$language != "yo"))
  expect_equal(overall$estimate, sum(by_lang$estimate * by_lang$n) / sum(by_lang$n), tolerance = 1e-10)
})

test_that("compute_ames errors when any support column is missing from the model frame", {
  df <- int_toy_df()
  m <- glm(correct ~ condition + model, data = df, family = binomial)
  expect_error(compute_ames(m, "condition", support = c("model", "language")), "not a variable in the model frame")
})

test_that("wald_test_terms is the joint chi-square over the matching fixed effects", {
  df <- int_toy_df()
  m <- glm(correct ~ condition * model + language, data = df, family = binomial)
  out <- wald_test_terms(m, "^condition.*:model", "condition x model")
  b <- coef(m)[grepl("^condition.*:model", names(coef(m)))]
  V <- vcov(m)[names(b), names(b), drop = FALSE]
  chisq <- drop(t(b) %*% solve(V) %*% b)
  expect_equal(out$term_group, "condition x model")
  expect_equal(out$df, length(b))
  expect_equal(out$chisq, chisq, tolerance = 1e-8)
  expect_equal(out$p.value, pchisq(chisq, length(b), lower.tail = FALSE), tolerance = 1e-10)
  none <- wald_test_terms(m, "^nothing", "none")
  expect_equal(none$df, 0)
  expect_true(is.na(none$chisq) && is.na(none$p.value))
})

test_that("--ames-interaction parses; default FALSE", {
  expect_false(parse_args(character(0), DEFAULT_ARGS)$ames_interaction)
  expect_true(parse_args(c("--ames-interaction"), DEFAULT_ARGS)$ames_interaction)
})

test_that("interaction_coef_pattern matches an interaction's coefficients in either variable order", {
  df <- int_toy_df()
  # model before condition in the formula: R names these "modelm2:conditiona"
  m <- glm(correct ~ model + condition + language + condition:model + condition:language, data = df, family = binomial)
  cm <- wald_test_terms(m, interaction_coef_pattern("condition", "model"), "condition x model")
  cl <- wald_test_terms(m, interaction_coef_pattern("condition", "language"), "condition x language")
  expect_equal(cm$df, 1)
  expect_equal(cl$df, 2)
  expect_false(any(grepl(interaction_coef_pattern("condition", "model"), c("conditiona", "modelm2", "languagesw"))))
})

# --- Focused condition x resource-level contrasts (--ames-interaction) -------------------
# Low (am, ig, sw, yo) vs. High/Mid (hi, id, ms), the Global MMLU card's resource column
# collapsed to two groups. One 1-df contrast per condition instead of the 34-df omnibus test.

test_that("language_resource_split puts am/ig/sw/yo in Low and hi/id/ms in High/Mid", {
  out <- language_resource_split(c("am", "hi", "id", "ig", "ms", "sw", "yo"))
  expect_true(is.factor(out))
  expect_equal(levels(out), c("Low", "High/Mid"))
  expect_equal(as.character(out), c("Low", "High/Mid", "High/Mid", "Low", "High/Mid", "Low", "Low"))
})

test_that("language_resource_split errors on an unmapped language", {
  expect_error(language_resource_split(c("am", "xx")), "xx")
})

# Toy split over int_toy_df's languages (am is the reference language).
split_toy <- c(sw = "Low", yo = "Low", am = "High/Mid")  # Low first, as in AME_RESOURCE_SPLIT

three_cond_toy_df <- function(n = 1500) {
  df <- int_toy_df(n)
  set.seed(5)
  df$condition <- factor(sample(c("base", "a", "b"), n, TRUE), levels = c("base", "a", "b"))
  df
}

int_glm <- function(df) {
  suppressWarnings(glm(correct ~ model + condition + language + condition:model + condition:language,
                       data = df, family = binomial))
}

test_that("ame_group_contrast is the difference of row-weighted by-language AMEs between groups", {
  df <- int_toy_df(1500)
  m <- int_glm(df)
  out <- ame_group_contrast(m, "condition", by = "language", group_of = split_toy)
  row <- out[out$term == "conditiona", ]
  by_lang <- compute_ames(m, "condition", by = "language")
  low <- by_lang[by_lang$by_level %in% c("sw", "yo"), ]
  expect_equal(row$group_a, "Low")
  expect_equal(row$group_b, "High/Mid")
  expect_equal(row$levels_a, "sw,yo")
  expect_equal(row$levels_b, "am")
  expect_equal(row$n_a, sum(df$language %in% c("sw", "yo")))
  expect_equal(row$n_b, sum(df$language == "am"))
  expect_equal(row$estimate_a, sum(low$estimate * low$n) / sum(low$n), tolerance = 1e-10)
  expect_equal(row$estimate_b, by_lang$estimate[by_lang$by_level == "am"], tolerance = 1e-10)
  expect_equal(row$estimate, row$estimate_a - row$estimate_b)
})

test_that("ame_group_contrast SE matches a finite-difference delta method; p from the z test", {
  df <- int_toy_df(1500)
  m <- int_glm(df)
  row <- ame_group_contrast(m, "condition", by = "language", group_of = split_toy)
  row <- row[row$term == "conditiona", ]
  tt <- delete.response(terms(m))
  set_cond <- function(v) transform(df, condition = factor(v, levels = levels(df$condition)))
  X0 <- model.matrix(tt, set_cond("base"), xlev = m$xlevels)
  X1 <- model.matrix(tt, set_cond("a"), xlev = m$xlevels)
  w <- ifelse(df$language %in% c("sw", "yo"), 1 / sum(df$language %in% c("sw", "yo")), -1 / sum(df$language == "am"))
  b <- coef(m)
  f <- function(bb) sum(w * (plogis(X1 %*% bb) - plogis(X0 %*% bb)))
  g <- sapply(seq_along(b), function(j) { h <- 1e-6; e <- replace(b * 0, j, h); (f(b + e) - f(b - e)) / (2 * h) })
  expect_equal(row$estimate, f(b), tolerance = 1e-10)
  expect_equal(row$std.error, sqrt(drop(t(g) %*% vcov(m) %*% g)), tolerance = 1e-4)
  expect_equal(row$conf.low, row$estimate - qnorm(0.975) * row$std.error)
  expect_equal(row$conf.high, row$estimate + qnorm(0.975) * row$std.error)
  expect_equal(row$df, 1)
  expect_equal(row$statistic, (row$estimate / row$std.error)^2)
  expect_equal(row$p.value, 2 * pnorm(-abs(row$estimate / row$std.error)), tolerance = 1e-10)
})

test_that("ame_group_contrast adds a joint chi-square over the per-condition contrasts", {
  df <- three_cond_toy_df()
  m <- int_glm(df)
  out <- ame_group_contrast(m, "condition", by = "language", group_of = split_toy)
  expect_equal(out$term, c("conditiona", "conditionb", "(joint)"))
  per <- out[out$term != "(joint)", ]
  joint <- out[out$term == "(joint)", ]
  expect_equal(joint$df, 2)
  expect_true(is.na(joint$estimate))
  expect_true(joint$statistic >= max(per$statistic) - 1e-8)  # a joint chi-square is at least each 1-df piece
  expect_equal(joint$p.value, pchisq(joint$statistic, 2, lower.tail = FALSE))
  # a single condition: the joint test is the per-condition test
  one <- ame_group_contrast(int_glm(int_toy_df(1500)), "condition", by = "language", group_of = split_toy)
  expect_equal(one$statistic[one$term == "(joint)"], one$statistic[one$term == "conditiona"], tolerance = 1e-8)
})

test_that("ame_group_contrast(support=) leaves a condition's unrun languages out of its group", {
  df <- lang_gap_toy_df()  # condition "a" never run for yo
  m <- int_glm(df)
  row <- ame_group_contrast(m, "condition", by = "language", group_of = split_toy, support = c("model", "language"))
  row <- row[row$term == "conditiona", ]
  by_lang <- compute_ames(m, "condition", by = "language", support = c("model", "language"))
  expect_equal(row$levels_a, "sw")
  expect_equal(row$n_a, sum(df$language == "sw"))
  expect_equal(row$estimate_a, by_lang$estimate[by_lang$by_level == "sw"], tolerance = 1e-10)
})

test_that("ame_group_contrast gives no row when one group has no supported rows", {
  df <- lang_gap_toy_df()
  m <- int_glm(df)
  only_yo_low <- c(yo = "Low", am = "High/Mid", sw = "High/Mid")
  out <- ame_group_contrast(m, "condition", by = "language", group_of = only_yo_low, support = c("model", "language"))
  expect_equal(nrow(out), 0)
})

test_that("ame_group_contrast errors when a by-level has no group", {
  m <- int_glm(int_toy_df(1500))
  expect_error(ame_group_contrast(m, "condition", by = "language", group_of = c(am = "High/Mid", sw = "Low")), "yo")
})

test_that("logit_group_contrast averages condition:language coefficients by group (reference language = 0)", {
  df <- three_cond_toy_df()
  m <- int_glm(df)
  out <- logit_group_contrast(m, "condition", by = "language", group_of = split_toy)
  expect_equal(out$term, c("conditiona", "conditionb", "(joint)"))
  b <- coef(m)
  V <- vcov(m)
  L <- rbind(
    a = setNames(ifelse(names(b) %in% c("conditiona:languagesw", "conditiona:languageyo"), 0.5, 0), names(b)),
    b = setNames(ifelse(names(b) %in% c("conditionb:languagesw", "conditionb:languageyo"), 0.5, 0), names(b))
  )
  est <- drop(L %*% b)
  S <- L %*% V %*% t(L)
  per <- out[out$term != "(joint)", ]
  expect_equal(per$estimate, unname(est), tolerance = 1e-10)
  expect_equal(per$std.error, unname(sqrt(diag(S))), tolerance = 1e-10)
  expect_equal(per$levels_a, rep("sw,yo", 2))
  expect_equal(per$levels_b, rep("am", 2))
  expect_equal(per$p.value, unname(2 * pnorm(-abs(est / sqrt(diag(S))))), tolerance = 1e-10)
  joint <- out[out$term == "(joint)", ]
  chisq <- drop(t(est) %*% solve(S, est))
  expect_equal(joint$df, 2)
  expect_equal(joint$statistic, chisq, tolerance = 1e-8)
  expect_equal(joint$p.value, pchisq(chisq, 2, lower.tail = FALSE), tolerance = 1e-10)
})

test_that("logit_group_contrast drops aliased (unrun) condition x language cells from the group mean", {
  df <- lang_gap_toy_df()
  m <- int_glm(df)
  expect_true(is.na(coef(m)[["conditiona:languageyo"]]))
  row <- logit_group_contrast(m, "condition", by = "language", group_of = split_toy)
  row <- row[row$term == "conditiona", ]
  expect_equal(row$levels_a, "sw")
  expect_equal(row$estimate, unname(coef(m)[["conditiona:languagesw"]]), tolerance = 1e-10)
})

test_that("logit_group_contrast finds interaction coefficients named in either variable order", {
  df <- int_toy_df(1500)
  m <- suppressWarnings(glm(correct ~ model + language + condition + language:condition, data = df, family = binomial))
  row <- logit_group_contrast(m, "condition", by = "language", group_of = split_toy)
  b <- coef(m)
  expect_equal(row$estimate[row$term == "conditiona"],
               unname((b[["languagesw:conditiona"]] + b[["languageyo:conditiona"]]) / 2), tolerance = 1e-10)
})

test_that("resource_contrasts_for_fit stacks both scales with scope/analysis and a fixed column set", {
  df <- three_cond_toy_df()
  m <- int_glm(df)
  out <- resource_contrasts_for_fit(m, "pooled", "interaction", group_of = split_toy)
  expect_equal(names(out), RESOURCE_CONTRAST_COLUMNS)
  expect_equal(unique(out$scale), c("accuracy", "log-odds"))
  expect_equal(nrow(out), 6)
  expect_true(all(out$scope == "pooled" & out$analysis == "interaction"))
  # NULL fit / unmapped language: zero rows, same columns, no error
  expect_equal(names(resource_contrasts_for_fit(NULL, "pooled", "interaction")), RESOURCE_CONTRAST_COLUMNS)
  expect_warning(none <- resource_contrasts_for_fit(m, "pooled", "interaction", group_of = c(am = "Low")), "yo")
  expect_equal(nrow(none), 0)
})

# --- Joint mediation (compute_mediation / mediation_for_fit / boot_mediation) -----------
# Crossed toy: every unit (question) is observed once under each condition. `x` is a
# unit-level covariate that is unique per unit, so the glm tests can use it as the unit
# key (a glm's model frame has no id column; the real glmer fits carry id via (1 | id)).
# m (0/1) and z (continuous) are mediators shifted by condition; `direct` is a direct
# log-odds effect of condition "a" on correctness.
med_toy_df <- function(n_units = 400, direct = 0, seed = 2) {
  set.seed(seed)
  u <- data.frame(id = sprintf("q%03d", seq_len(n_units)),
                  language = factor(sample(c("am", "hi", "sw", "yo"), n_units, replace = TRUE)),
                  x = rnorm(n_units), stringsAsFactors = FALSE)
  df <- merge(u, data.frame(condition = factor(c("base", "a", "b"), levels = c("base", "a", "b"))))
  df$m <- rbinom(nrow(df), 1, c(base = 0.2, a = 0.7, b = 0.4)[as.character(df$condition)])
  df$z <- rnorm(nrow(df), mean = df$m)
  eta <- -0.8 + 1.5 * df$m + 0.4 * df$z + 0.5 * df$x + direct * (df$condition == "a")
  df$correct <- rbinom(nrow(df), 1, plogis(eta))
  df[order(df$id, df$condition), ]
}

med_get <- function(out, term, effect, col = "estimate") out[[col]][out$term == term & out$effect == effect]

test_that("compute_mediation splits the matched total effect into ACME (via mediators) and ADE", {
  df <- med_toy_df()
  fit <- glm(correct ~ condition + m + z + x, data = df, family = binomial)
  out <- compute_mediation(fit, "condition", unit = "x")
  expect_setequal(unique(out$effect), c("ACME", "ADE", "Total Effect", "Prop. Mediated"))
  expect_equal(unique(out$term), c("conditiona", "conditionb"))
  expect_equal(unique(out$contrast), c("a - base", "b - base"))
  base <- df[df$condition == "base", ]
  alt <- df[df$condition == "a", ]
  stopifnot(identical(base$id, alt$id))
  cf <- transform(base, condition = factor("a", levels = levels(condition)))
  p00 <- mean(predict(fit, base, type = "response"))
  p10 <- mean(predict(fit, cf, type = "response"))
  p11 <- mean(predict(fit, alt, type = "response"))
  expect_equal(med_get(out, "conditiona", "Total Effect"), p11 - p00, tolerance = 1e-10)
  expect_equal(med_get(out, "conditiona", "ADE"), p10 - p00, tolerance = 1e-10)
  expect_equal(med_get(out, "conditiona", "ACME"), p11 - p10, tolerance = 1e-10)
  expect_equal(med_get(out, "conditiona", "Prop. Mediated"), (p11 - p10) / (p11 - p00), tolerance = 1e-10)
  # every unit is matched, so the glm's total effect is the raw accuracy difference
  expect_equal(med_get(out, "conditiona", "Total Effect"), mean(alt$correct) - mean(base$correct), tolerance = 1e-6)
  expect_equal(unique(out$n_units), 400)
  # the outcome depends on condition only through m and z here: mostly mediated
  expect_lt(abs(med_get(out, "conditiona", "ADE")), 0.05)
  expect_gt(med_get(out, "conditiona", "ACME"), 0.1)
})

test_that("compute_mediation: mediators that do not change with the condition give ACME = 0, ADE = total", {
  df <- med_toy_df(direct = 1)
  fit <- glm(correct ~ condition + x, data = df, family = binomial)
  out <- compute_mediation(fit, "condition", unit = "x")
  expect_equal(med_get(out, "conditiona", "ACME"), 0, tolerance = 1e-12)
  expect_equal(med_get(out, "conditiona", "ADE"), med_get(out, "conditiona", "Total Effect"), tolerance = 1e-12)
  expect_equal(med_get(out, "conditiona", "Prop. Mediated"), 0, tolerance = 1e-12)
})

test_that("compute_mediation: Total Effect = ADE + ACME, and a direct effect shows up in ADE", {
  df <- med_toy_df(direct = 1)
  fit <- glm(correct ~ condition + m + z + x, data = df, family = binomial)
  out <- compute_mediation(fit, "condition", unit = "x")
  for (term in c("conditiona", "conditionb")) {
    expect_equal(med_get(out, term, "ACME") + med_get(out, term, "ADE"), med_get(out, term, "Total Effect"),
                 tolerance = 1e-12)
  }
  expect_gt(med_get(out, "conditiona", "ADE"), 0.08)
  expect_lt(abs(med_get(out, "conditionb", "ADE")), 0.05)
  expect_equal(out$conf.low, out$estimate - qnorm(0.975) * out$std.error)
  expect_equal(out$conf.high, out$estimate + qnorm(0.975) * out$std.error)
})

test_that("compute_mediation SEs match a finite-difference delta method", {
  df <- med_toy_df(direct = 0.5)
  fit <- glm(correct ~ condition + m + z + x, data = df, family = binomial)
  out <- compute_mediation(fit, "condition", unit = "x")
  base <- df[df$condition == "base", ]
  alt <- df[df$condition == "a", ]
  cf <- transform(base, condition = factor("a", levels = levels(condition)))
  tt <- delete.response(terms(fit))
  X <- lapply(list(base, cf, alt), function(f) model.matrix(tt, f, xlev = fit$xlevels))
  p <- function(bb, i) mean(plogis(X[[i]] %*% bb))
  effects <- list(
    ACME = function(bb) p(bb, 3) - p(bb, 2),
    ADE = function(bb) p(bb, 2) - p(bb, 1),
    `Total Effect` = function(bb) p(bb, 3) - p(bb, 1),
    `Prop. Mediated` = function(bb) (p(bb, 3) - p(bb, 2)) / (p(bb, 3) - p(bb, 1))
  )
  b <- coef(fit)
  for (nm in names(effects)) {
    g <- sapply(seq_along(b), function(j) {
      h <- 1e-6; e <- replace(b * 0, j, h)
      (effects[[nm]](b + e) - effects[[nm]](b - e)) / (2 * h)
    })
    expect_equal(med_get(out, "conditiona", nm, "std.error"), sqrt(drop(t(g) %*% vcov(fit) %*% g)),
                 tolerance = 1e-5, info = nm)
  }
})

test_that("compute_mediation uses only units observed under both conditions", {
  df <- med_toy_df()
  ids <- unique(df$id)
  # 50 units lose their base row, 30 others lose their "a" row, 20 lose "b"
  df <- df[!(df$id %in% ids[1:50] & df$condition == "base") &
             !(df$id %in% ids[51:80] & df$condition == "a") &
             !(df$id %in% ids[81:100] & df$condition == "b"), ]
  fit <- glm(correct ~ condition + m + z + x, data = df, family = binomial)
  out <- compute_mediation(fit, "condition", unit = "x")
  expect_equal(unique(out$n_units[out$term == "conditiona"]), 400 - 50 - 30)
  expect_equal(unique(out$n_units[out$term == "conditionb"]), 400 - 50 - 20)
  keep <- setdiff(ids, ids[1:80])
  base <- df[df$condition == "base" & df$id %in% keep, ]
  alt <- df[df$condition == "a" & df$id %in% keep, ]
  expect_equal(med_get(out, "conditiona", "Total Effect"),
               mean(predict(fit, alt, type = "response")) - mean(predict(fit, base, type = "response")),
               tolerance = 1e-10)
  # a condition with no matched unit yields no rows; no matched unit at all is an error
  no_b <- df[!(df$condition == "b" & df$id %in% df$id[df$condition == "base"]), ]
  out_b <- compute_mediation(glm(correct ~ condition + m + z + x, data = no_b, family = binomial),
                             "condition", unit = "x")
  expect_equal(unique(out_b$term), "conditiona")
  expect_error(compute_mediation(fit, "condition", unit = "x", ref_level = "nope"), "not a level")
})

test_that("compute_mediation rejects several rows per unit x condition, and bad columns", {
  df <- med_toy_df()
  dup <- rbind(df, df[1:3, ])
  fit <- glm(correct ~ condition + m + z + x, data = dup, family = binomial)
  expect_error(compute_mediation(fit, "condition", unit = "x"), "more than one row per unit")
  fit <- glm(correct ~ condition + m + z + x, data = df, family = binomial)
  expect_error(compute_mediation(fit, "condition", unit = "id"), "none of the `unit` columns")
  expect_error(compute_mediation(fit, "condition", unit = "x", by = "language"), "not a variable in the model frame")
  expect_error(compute_mediation(fit, "m", unit = "x"), "must be a factor")
})

test_that("compute_mediation(by=) averages within unit groups; n-weighted means recover the overall effects", {
  df <- med_toy_df(direct = 0.5)
  fit <- glm(correct ~ condition + m + z + x + language, data = df, family = binomial)
  overall <- compute_mediation(fit, "condition", unit = "x")
  out <- compute_mediation(fit, "condition", unit = "x", by = "language")
  expect_equal(unique(out$by), "language")
  expect_setequal(unique(out$by_level), levels(df$language))
  for (eff in c("ACME", "ADE", "Total Effect")) {
    sub <- out[out$term == "conditiona" & out$effect == eff, ]
    expect_equal(sum(sub$n_units), 400)
    expect_equal(sum(sub$estimate * sub$n_units) / 400, med_get(overall, "conditiona", eff), tolerance = 1e-10)
  }
})

test_that("compute_mediation on a glmer matches units on the grouping factor and keeps fitted intercepts", {
  skip_if_not_installed("lme4")
  df <- med_toy_df(n_units = 150, direct = 0.5)
  df$correct <- rbinom(nrow(df), 1, plogis(qlogis(0.5) + 1.2 * df$m + rep(rnorm(150, sd = 1), each = 3)))
  fit <- suppressMessages(lme4::glmer(correct ~ condition + m + z + (1 | id), data = df, family = binomial))
  out <- compute_mediation(fit, "condition")
  expect_equal(unique(out$n_units), 150)
  expect_equal(unique(out$re), "fitted")
  base <- df[df$condition == "base", ]
  alt <- df[df$condition == "a", ]
  cf <- transform(base, condition = factor("a", levels = levels(condition)))
  expect_equal(med_get(out, "conditiona", "ACME"),
               mean(predict(fit, alt, type = "response")) - mean(predict(fit, cf, type = "response")),
               tolerance = 1e-8)
  none <- compute_mediation(fit, "condition", re = "none")
  expect_equal(unique(none$re), "none")
  expect_false(isTRUE(all.equal(med_get(out, "conditiona", "ACME"), med_get(none, "conditiona", "ACME"))))
  expect_equal(med_get(none, "conditiona", "ACME"),
               mean(predict(fit, alt, type = "response", re.form = NA)) -
                 mean(predict(fit, cf, type = "response", re.form = NA)), tolerance = 1e-8)
})

test_that("cluster_boot_sample resamples whole clusters and relabels repeated draws", {
  df <- data.frame(id = rep(c("q1", "q2", "q3", "q4"), times = c(3, 2, 3, 1)), v = seq_len(9))
  set.seed(4)
  s <- cluster_boot_sample(df, "id")
  # as many clusters as the original, each a complete copy of one original cluster
  expect_equal(length(unique(s$id)), 4)
  orig <- sub("_b[0-9]+$", "", s$id)
  for (lab in unique(s$id)) {
    expect_equal(sort(s$v[s$id == lab]), df$v[df$id == unique(orig[s$id == lab])])
  }
  expect_true(all(orig %in% df$id))
  f <- cluster_boot_sample(transform(df, id = factor(id)), "id")
  expect_true(is.factor(f$id))
})

med_glmer_toy <- function() {
  df <- med_toy_df(n_units = 150, direct = 0.5)
  set.seed(7)
  df$correct <- rbinom(nrow(df), 1, plogis(-0.5 + 1.2 * df$m + rep(rnorm(150, sd = 1), each = 3)))
  df
}
med_glmer_fit <- function(d) {
  suppressMessages(suppressWarnings(
    lme4::glmer(correct ~ condition + m + z + (1 | id) + (1 | language), data = d, family = binomial, nAGQ = 0)
  ))
}

test_that("mediation_for_fit stacks overall + per-group blocks, tagged with scope/analysis/mt_variant", {
  skip_if_not_installed("lme4")
  df <- med_glmer_toy()
  fit <- med_glmer_fit(df)
  out <- mediation_for_fit(fit, "pooled", "adjusted", "en2xx", by_vars = c(NA, "language", "model"))
  expect_equal(names(out), MEDIATION_COLUMNS)
  expect_equal(unique(out$scope), "pooled")
  expect_equal(unique(out$analysis), "adjusted")
  expect_equal(unique(out$mt_variant), "en2xx")
  # "model" is not in this fit's frame: skipped, not an error
  expect_setequal(unique(out$by), c("(all)", "language"))
  all_rows <- out[out$by == "(all)", ]
  expect_equal(nrow(all_rows), 2 * length(MEDIATION_EFFECTS))
  expect_equal(all_rows$estimate, compute_mediation(fit, "condition")$estimate)
  expect_true(all(is.na(out$boot.conf.low)) && all(is.na(out$boot.n)))
})

test_that("mediation_for_fit returns zero rows (same columns) for NULL, gaussian, or focal-less fits", {
  df <- med_toy_df()
  expect_equal(names(mediation_for_fit(NULL, "pooled", "adjusted")), MEDIATION_COLUMNS)
  expect_equal(nrow(mediation_for_fit(NULL, "pooled", "adjusted")), 0)
  expect_equal(nrow(mediation_for_fit(lm(z ~ condition + x, data = df), "pooled", "adjusted")), 0)
  nofocal <- glm(correct ~ m + x, data = df, family = binomial)
  expect_warning(out <- mediation_for_fit(nofocal, "pooled", "adjusted"), "condition")
  expect_equal(nrow(out), 0)
  expect_equal(names(out), MEDIATION_COLUMNS)
  # a failing block (here: unmatched units) is a warning, not an error
  fit <- glm(correct ~ condition + m + x, data = rbind(df, df[1:3, ]), family = binomial)
  expect_warning(out <- mediation_for_fit(fit, "pooled", "adjusted", unit = "x"), "more than one row")
  expect_equal(nrow(out), 0)
})

test_that("mediation_for_fit(boot=) adds cluster-bootstrap percentile CIs from refits", {
  skip_if_not_installed("lme4")
  df <- med_glmer_toy()
  fit <- med_glmer_fit(df)
  out <- mediation_for_fit(fit, "pooled", "adjusted", by_vars = c(NA, "language"),
                           boot = 12, data = df, refit = med_glmer_fit, seed = 3)
  expect_equal(names(out), MEDIATION_COLUMNS)
  expect_equal(unique(out$boot.n), 12)
  expect_true(all(out$boot.conf.low <= out$boot.conf.high))
  acme <- out[out$by == "(all)" & out$term == "conditiona" & out$effect == "ACME", ]
  expect_gt(acme$boot.conf.high - acme$boot.conf.low, 0)
  expect_gt(acme$boot.conf.high, 0)
  # point estimates and delta-method columns are unchanged by bootstrapping
  plain <- mediation_for_fit(fit, "pooled", "adjusted", by_vars = c(NA, "language"))
  expect_equal(out$estimate, plain$estimate)
  expect_equal(out$std.error, plain$std.error)
  # same seed -> same intervals, whatever the number of cores
  again <- mediation_for_fit(fit, "pooled", "adjusted", by_vars = c(NA, "language"),
                             boot = 12, data = df, refit = med_glmer_fit, seed = 3, cores = 2)
  expect_equal(again$boot.conf.low, out$boot.conf.low)
  other <- mediation_for_fit(fit, "pooled", "adjusted", by_vars = NA,
                             boot = 12, data = df, refit = med_glmer_fit, seed = 99)
  expect_false(isTRUE(all.equal(other$boot.conf.low, out$boot.conf.low[out$by == "(all)"])))
})

test_that("mediation_for_fit(boot=) counts only the resamples whose refit worked", {
  skip_if_not_installed("lme4")
  df <- med_glmer_toy()
  fit <- med_glmer_fit(df)
  calls <- 0
  flaky <- function(d) { calls <<- calls + 1; if (calls %% 3 == 0) stop("no convergence") else med_glmer_fit(d) }
  out <- mediation_for_fit(fit, "pooled", "adjusted", by_vars = NA, boot = 9, data = df, refit = flaky)
  expect_equal(unique(out$boot.n), 6)
  expect_error(mediation_for_fit(fit, "pooled", "adjusted", boot = 5), "data.*refit")
})

test_that("parse_args: --mediation / --mediation-boot are off by default and validated", {
  expect_false(DEFAULT_ARGS$mediation)
  expect_equal(DEFAULT_ARGS$mediation_boot, 0)
  ok <- c("--coding=boundary", "--drop-covariates=train_exs,empty_reasoning")
  args <- parse_args(c(ok, "--mediation"), DEFAULT_ARGS)
  expect_true(args$mediation)
  expect_equal(args$mediation_boot, 0)
  # --mediation-boot=B implies --mediation
  args <- parse_args(c(ok, "--mediation-boot=500"), DEFAULT_ARGS)
  expect_true(args$mediation)
  expect_equal(args$mediation_boot, 500)
  expect_error(parse_args(c(ok, "--mediation-boot=-3"), DEFAULT_ARGS), "--mediation-boot")
  expect_error(parse_args(c(ok, "--mediation-boot=2.5"), DEFAULT_ARGS), "--mediation-boot")
  # the outcome model must contain condition and must not contain train_exs (a function of it)
  expect_error(parse_args(c("--coding=boundary", "--mediation"), DEFAULT_ARGS), "train_exs")
  expect_error(parse_args(c("--mediation", "--drop-covariates=train_exs,condition"), DEFAULT_ARGS), "condition")
  expect_error(parse_args(c(ok, "--mediation", "--predictors=dataset,model,cmi"), DEFAULT_ARGS), "condition")
  expect_error(parse_args(c(ok, "--mediation", "--skip-adjusted"), DEFAULT_ARGS), "--skip-adjusted")
  expect_silent(parse_args(c("--mediation", "--predictors=dataset,model,condition,cmi"), DEFAULT_ARGS))
})

test_that("preview_formulas notes the mediation output under each adjusted fit", {
  base <- c("--coding=boundary", "--drop-covariates=train_exs,empty_reasoning", "--mt-variant=en2xx", "--scopes=pooled")
  expect_false(any(grepl("mediation", preview_of(base))))
  lines <- preview_of(c(base, "--mediation"))
  i <- grep("pooled / adjusted / en2xx", lines)
  expect_match(lines[i], "condition", fixed = TRUE)
  expect_false(grepl("train_exs", lines[i]))
  expect_match(lines[i + 1], "mediation: .*ACME.*delta-method")
  expect_match(preview_of(c(base, "--mediation-boot=500"))[i + 1], "500 cluster-bootstrap refits")
})
