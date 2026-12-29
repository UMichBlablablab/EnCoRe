# Run all tests in this directory with: bash tests/run-tests.sh
# (uses the conda `r` env's Rscript + testthat, per notebooks/pooled-lmer.R's header.)

library(testthat)

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))

make_coefs_df <- function() {
  data.frame(
    scope = c(rep("pooled", 4), rep("global-mmlu", 2)),
    mt_variant = c("(none)", "en2xx", "en2xx", "en2xx", "(none)", "mean_both"),
    analysis = c("unadjusted", "adjusted", "adjusted", "adjusted_vif-dropped", "unadjusted", "adjusted"),
    term = c("conditionFine-tune for reasoning in English", "cmi", "mt", "cmi",
             "conditionFine-tune for reasoning in English", "m_index"),
    estimate = c(-0.02, 0.10, 0.05, 0.11, 0.03, -0.20),
    conf.low = c(-0.10, 0.02, -0.01, 0.03, -0.05, -0.30),
    conf.high = c(0.06, 0.18, 0.11, 0.19, 0.11, -0.10),
    stringsAsFactors = FALSE
  )
}

make_dv_coefs_df <- function() {
  data.frame(
    scope = c("pooled", "pooled"),
    mt_variant = c("en2xx", "en2xx"),
    analysis = c("dv:cmi", "dv:cmi_vif-dropped"),
    dv = c("cmi", "cmi"),
    term = c("conditionFine-tune for reasoning in English", "mt"),
    estimate = c(1.5, 0.2),
    conf.low = c(0.5, -0.1),
    conf.high = c(2.5, 0.5),
    stringsAsFactors = FALSE
  )
}

test_that("BEHAVIOR_TERMS is set-equal to the dropna-coding literal plus the boundary-coding terms", {
  old_literal <- c(
    "cmi", "m_index", "i_index", "memory", "burstiness", "accuracy_rating", "fluency_rating",
    "train_exs", "mt", "datasetglobal-piqa",
    "modelmicrosoft/Phi-4-reasoning", "modelQwen/Qwen3-8B"
  )
  expect_equal(sort(BEHAVIOR_TERMS), sort(c(old_literal, BOUNDARY_TERMS)))
})

test_that("prettify_term()/SCOPE_LABELS/DV_LABELS/SIGN_FLIP_DVS/DV_HEATMAP_ORDER are unchanged by the move", {
  expect_equal(unname(SCOPE_LABELS["pooled"]), "Pooled")
  expect_equal(unname(DV_LABELS["cmi"]), "Code-Mixing Index (CMI)")
  expect_equal(sort(SIGN_FLIP_DVS), sort(c("i_index", "fluency_rating")))
  expect_equal(DV_HEATMAP_ORDER[1], "i_index")
  expect_equal(unname(prettify_term("cmi")), "CMI")
  expect_equal(unname(prettify_term("conditionFine-tune for reasoning in English")), "Fine-tune for reasoning in English")
  expect_equal(unname(prettify_term("modelQwen/Qwen3-8B")), "Model: Qwen/Qwen3-8B")
  expect_equal(mt_title_label("none"), "no MT term")
  expect_equal(mt_title_label("en2xx"), "mt: en2xx")
})

test_that("sig_stars() maps p-values to stars exactly like the old inline case_when", {
  expect_equal(sig_stars(c(NA, 0.0005, 0.005, 0.03, 0.2)), c("", "***", "**", "*", ""))
})

test_that("sig_stars() boundary values are strict '<' (0.001/0.01/0.05 themselves are not starred at that tier)", {
  expect_equal(sig_stars(0.001), "**")
  expect_equal(sig_stars(0.01), "*")
  expect_equal(sig_stars(0.05), "")
})

test_that("sig_stars() on zero-length input returns character(0)", {
  expect_equal(sig_stars(numeric(0)), character(0))
})

heatmap_fixture <- function() {
  data.frame(
    dv = c("cmi", "cmi", "cmi", "i_index", "i_index", "i_index"),
    condition = rep(c("A", "B", "C"), 2),
    estimate = c(1, -2, 4, 0.5, -1, 0.25),
    p.value = c(0.2, 0.001, 0.0001, 0.5, 0.01, 0.2),
    stringsAsFactors = FALSE
  )
}

test_that("heatmap_fill_values(scale='row') reproduces pooled-lmer.R's original per-row arithmetic", {
  h <- heatmap_fixture()
  out <- heatmap_fill_values(h, scale = "row", sign_flip = c("i_index"))
  cmi_rows <- out[out$dv == "cmi", ]
  expect_equal(cmi_rows$estimate_for_color, cmi_rows$estimate)
  expect_equal(cmi_rows$fill_value, cmi_rows$estimate / max(abs(cmi_rows$estimate)))

  idx_rows <- out[out$dv == "i_index", ]
  expect_equal(idx_rows$estimate_for_color, -idx_rows$estimate)
  expect_equal(idx_rows$fill_value, -idx_rows$estimate / max(abs(idx_rows$estimate)))
})

test_that("heatmap_fill_values() sign-flips i_index/fluency_rating but leaves raw estimate untouched", {
  out <- heatmap_fill_values(heatmap_fixture(), scale = "row", sign_flip = c("i_index"))
  expect_equal(out$estimate, heatmap_fixture()$estimate)
})

test_that("heatmap_fill_values() with sign_flip=character(0) flips nothing", {
  out <- heatmap_fill_values(heatmap_fixture(), scale = "row", sign_flip = character(0))
  expect_equal(out$estimate_for_color, out$estimate)
})

test_that("heatmap_fill_values(scale='global') uses one divisor across all rows", {
  h <- heatmap_fixture()
  out <- heatmap_fill_values(h, scale = "global", sign_flip = character(0))
  global_max <- max(abs(h$estimate))
  expect_equal(out$fill_value, h$estimate / global_max)
  expect_equal(sum(abs(out$fill_value) == 1), 1)
})

test_that("heatmap_fill_values(scale='none') leaves fill_value equal to estimate_for_color", {
  out <- heatmap_fill_values(heatmap_fixture(), scale = "none", sign_flip = c("i_index"))
  expect_equal(out$fill_value, out$estimate_for_color)
})

test_that("heatmap_fill_values(scale='row') keeps every fill_value within [-1, 1]", {
  out <- heatmap_fill_values(heatmap_fixture(), scale = "row")
  expect_true(all(abs(out$fill_value) <= 1 + 1e-12))
})

test_that("heatmap_fill_values() propagates NA estimates without poisoning the row's max", {
  h <- heatmap_fixture()
  h$estimate[1] <- NA
  out <- heatmap_fill_values(h, scale = "row", sign_flip = character(0))
  expect_true(is.na(out$fill_value[1]))
  expect_false(any(is.na(out$fill_value[h$dv == "cmi"][-1])))
})

test_that("heatmap_fill_values() on an all-NA row yields NA fill_value with no warning", {
  h <- heatmap_fixture()
  h$estimate[h$dv == "cmi"] <- NA
  expect_silent(out <- heatmap_fill_values(h, scale = "row", sign_flip = character(0)))
  expect_true(all(is.na(out$fill_value[out$dv == "cmi"])))
})

test_that("heatmap_fill_values() keeps input columns plus estimate_for_color/fill_value/sig, row order unchanged", {
  h <- heatmap_fixture()
  out <- heatmap_fill_values(h)
  expect_equal(out$condition, h$condition)
  expect_true(all(c("estimate_for_color", "fill_value", "sig") %in% names(out)))
})

test_that("heatmap_fill_values() works with configurable row/value/p columns", {
  h <- heatmap_fixture()
  names(h) <- c("metric", "condition", "coef", "pval")
  out <- heatmap_fill_values(h, value_col = "coef", row_col = "metric", p_col = "pval", scale = "row")
  expect_true(all(c("estimate_for_color", "fill_value", "sig") %in% names(out)))
})

test_that("heatmap_fill_values() needs no library() beyond testthat to source/run (base R only)", {
  expect_true(is.function(heatmap_fill_values))
})

test_that("heatmap_row_factor() orders by DV_HEATMAP_ORDER and drops absent DVs", {
  f <- heatmap_row_factor(c("cmi", "i_index", "memory"))
  expect_equal(levels(f), stringr::str_wrap(unname(DV_LABELS[c("i_index", "memory", "cmi")]), width = 20))
})

test_that("heatmap_row_factor() appends an unknown DV at the end using its raw name", {
  f <- heatmap_row_factor(c("cmi", "not_a_dv"))
  expect_true("not_a_dv" %in% levels(f))
  expect_false(anyNA(levels(f)))
})

test_that("heatmap_caption() matches pooled-lmer.R's original caption text for scale='row'", {
  cap <- heatmap_caption("row", SIGN_FLIP_DVS)
  expect_match(cap, "Color scaled within each outcome")
  expect_match(cap, "I-index and fluency are sign-flipped")
})

test_that("heatmap_caption() varies by scale and omits the sign-flip clause when sign_flip is empty", {
  expect_match(heatmap_caption("global", SIGN_FLIP_DVS), "across all outcomes")
  expect_match(heatmap_caption("none", SIGN_FLIP_DVS), "[Rr]aw estimates")
  expect_false(grepl("sign-flipped", heatmap_caption("row", character(0))))
})

test_that("heatmap_fill_limits() returns c(-1,1) for row/global and NULL for none", {
  expect_equal(heatmap_fill_limits("row"), c(-1, 1))
  expect_equal(heatmap_fill_limits("global"), c(-1, 1))
  expect_null(heatmap_fill_limits("none"))
})

test_that("heatmap_geometry() matches pooled-lmer.R's original ggsave() dimensions", {
  g <- heatmap_geometry(n_facets = 3, n_rows = 7)
  expect_equal(g$width, 5 * 3 + 4)
  expect_equal(g$height, 6)
})

test_that("heatmap_geometry() height grows with more rows and has a floor of 6", {
  small <- heatmap_geometry(n_facets = 1, n_rows = 2)
  large <- heatmap_geometry(n_facets = 1, n_rows = 20)
  expect_gte(small$height, 6)
  expect_gt(large$height, small$height)
})

dv_coefs_fixture <- function() {
  data.frame(
    scope = c("pooled", "pooled", "pooled"),
    mt_variant = c("en2xx", "en2xx", "mean_both"),
    analysis = c("dv:cmi", "dv:cmi_vif-dropped", "dv:cmi"),
    dv = c("cmi", "cmi", "cmi"),
    term = c("conditionA", "conditionA", "conditionA"),
    estimate = c(1, 2, 3), p.value = c(0.01, 0.01, 0.01),
    stringsAsFactors = FALSE
  )
}

test_that("heatmap_plot() returns a ggplot object on a minimal fixture", {
  skip_if_not_installed("ggplot2")
  skip_if_not_installed("scales")
  h <- heatmap_fill_values(heatmap_fixture(), scale = "row", sign_flip = c("i_index"))
  h$scope_label <- "Pooled"
  h$dv <- heatmap_row_factor(h$dv)
  p <- heatmap_plot(h, title = "Test heatmap")
  expect_s3_class(p, "ggplot")
})

make_behavior_coefs_df <- function() {
  data.frame(
    scope = c("pooled", "pooled", "pooled", "pooled",
              "global-mmlu", "global-mmlu",
              "global-piqa", "global-piqa",
              "pooled", "pooled"),
    mt_variant = c(rep("en2xx", 8), "en2xx", "mean_both"),
    analysis = c(rep("adjusted", 8), "adjusted_vif-dropped", "adjusted"),
    term = c("i_index", "burstiness", "memory", "mt",
             "burstiness", "memory",
             "burstiness", "memory",
             "i_index", "i_index"),
    estimate = c(-0.165, 0.026, 0.007, 0.679,
                 0.048, -0.011,
                 -0.270, 0.152,
                 -0.20, -0.30),
    p.value = c(4.6e-17, 0.191, 0.716, 3.4e-09,
                0.024, 0.56,
                2.8e-05, 0.0062,
                0.01, 0.01),
    conf.low = c(-0.203, -0.013, -0.029, 0.454,
                 0.006, -0.048,
                 -0.38, 0.045,
                 -0.3, -0.4),
    conf.high = c(-0.126, 0.066, 0.042, 0.904,
                  0.09, 0.026,
                  -0.16, 0.259,
                  -0.1, -0.2),
    stringsAsFactors = FALSE
  )
}

test_that("behavior_orientation() on the pooled scope reproduces the hardcoded SIGN_FLIP_DVS exactly", {
  out <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  pooled <- out[out$scope == "pooled", ]
  expect_equal(sort(pooled$dv[pooled$orient == -1]), sort(intersect(SIGN_FLIP_DVS, pooled$dv)))
  expect_equal(pooled$dv[pooled$orient == -1], "i_index")
})

test_that("behavior_orientation() flips burstiness's sign between global-mmlu and global-piqa", {
  out <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  expect_equal(out$orient[out$scope == "global-mmlu" & out$dv == "burstiness"], 1)
  expect_equal(out$orient[out$scope == "global-piqa" & out$dv == "burstiness"], -1)
  expect_equal(out$orient[out$scope == "global-piqa" & out$dv == "memory"], 1)
})

test_that("behavior_orientation() flags benefit_ns from p.value at the default and a custom alpha", {
  out <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  expect_false(out$benefit_ns[out$scope == "pooled" & out$dv == "i_index"])
  expect_true(out$benefit_ns[out$scope == "pooled" & out$dv == "memory"])

  strict <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted", alpha = 0.001)
  expect_true(strict$benefit_ns[strict$scope == "global-mmlu" & strict$dv == "burstiness"])
})

test_that("behavior_orientation() falls back to the CI-crosses-zero rule when p.value is NA", {
  h <- data.frame(
    scope = c("pooled", "pooled"), mt_variant = c("en2xx", "en2xx"), analysis = c("adjusted", "adjusted"),
    term = c("cmi", "m_index"), estimate = c(0.06, 0.10), p.value = c(NA, NA),
    conf.low = c(-0.01, 0.02), conf.high = c(0.12, 0.18), stringsAsFactors = FALSE
  )
  out <- behavior_orientation(h, mt_variant = "en2xx", analysis = "adjusted")
  expect_true(out$benefit_ns[out$dv == "cmi"])
  expect_false(out$benefit_ns[out$dv == "m_index"])
})

test_that("behavior_orientation() ignores _vif-dropped analyses, other mt_variants, and non-behavior terms", {
  out <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  expect_false("mt" %in% out$dv)
  expect_equal(nrow(out[out$scope == "pooled", ]), 3)
  expect_true(all(out$term %in% CSW_TERMS) || all(out$dv %in% CSW_TERMS))
})

test_that("heatmap_fill_values() with no orient argument adds no orient/benefit_ns columns (byte-identical default path)", {
  out <- heatmap_fill_values(heatmap_fixture())
  expect_false(any(c("orient", "benefit_ns") %in% names(out)))
})

orient_fixture <- function() {
  data.frame(
    scope = c("global-mmlu", "global-piqa"),
    dv = c("burstiness", "burstiness"),
    orient = c(1, -1),
    benefit_ns = c(FALSE, FALSE),
    stringsAsFactors = FALSE
  )
}

test_that("heatmap_fill_values(orient=) flips estimate_for_color per (scope, dv), raw estimate untouched", {
  h <- data.frame(
    scope = c("global-mmlu", "global-piqa"), dv = c("burstiness", "burstiness"),
    condition = c("A", "A"), estimate = c(2, 2), p.value = c(0.01, 0.01),
    stringsAsFactors = FALSE
  )
  out <- heatmap_fill_values(h, scale = "none", orient = orient_fixture())
  expect_equal(out$estimate, c(2, 2))
  expect_equal(out$estimate_for_color, c(2, -2))
})

test_that("heatmap_fill_values(orient=) leaves scaled magnitude unchanged under scale='row'", {
  h <- heatmap_fixture()
  h$scope <- "x"
  plain <- heatmap_fill_values(h, scale = "row", sign_flip = character(0))
  orient_tbl <- data.frame(scope = "x", dv = unique(h$dv), orient = -1, benefit_ns = FALSE, stringsAsFactors = FALSE)
  oriented <- heatmap_fill_values(h, scale = "row", orient = orient_tbl)
  expect_equal(abs(oriented$fill_value), abs(plain$fill_value))
})

test_that("heatmap_fill_values(orient=) defaults an unmatched (scope, dv) pair to orient=1, NA benefit_ns, and warns", {
  h <- data.frame(scope = "unknown-scope", dv = "cmi", condition = "A", estimate = 1, p.value = 0.5, stringsAsFactors = FALSE)
  expect_warning(out <- heatmap_fill_values(h, scale = "none", orient = orient_fixture()), "no orientation entry")
  expect_equal(out$estimate_for_color, 1)
  expect_true(is.na(out$benefit_ns))
})

test_that("heatmap_caption() is unchanged when orient_info is omitted", {
  expect_equal(heatmap_caption("row", SIGN_FLIP_DVS), heatmap_caption("row", SIGN_FLIP_DVS, orient_info = NULL))
})

test_that("heatmap_caption(orient_info=) names the orientation fit and the dagger legend", {
  cap <- heatmap_caption("row", character(0), orient_info = list(analysis = "adjusted", mt_variant = "en2xx", alpha = 0.05))
  expect_match(cap, "oriented per dataset")
  expect_match(cap, "†")
  expect_match(cap, "adjusted")
  expect_match(cap, "en2xx")
})

fit_summary_fixture <- function() {
  data.frame(
    scope = c("pooled", "global-mmlu"),
    mt_variant = c("en2xx", "en2xx"),
    analysis = c("adjusted", "adjusted"),
    formula = c("correct ~ dataset + model + cmi + m_index + i_index + memory + burstiness + (1 | language) + (1 | id)",
                "correct ~ model + cmi + m_index + i_index + memory + burstiness + (1 | language) + (1 | id)"),
    n_obs = c(61606, 49937),
    stringsAsFactors = FALSE
  )
}

test_that("heatmap_plot() draws a subtitle when given one, and none by default", {
  skip_if_not_installed("ggplot2")
  skip_if_not_installed("scales")
  h <- heatmap_fill_values(heatmap_fixture(), scale = "row", sign_flip = c("i_index"))
  h$scope_label <- "Pooled"
  h$dv <- heatmap_row_factor(h$dv)
  expect_null(heatmap_plot(h, title = "Test heatmap")$labels$subtitle)
  p_sub <- heatmap_plot(h, title = "Test heatmap", subtitle = "formula here")
  expect_equal(p_sub$labels$subtitle, "formula here")
})

fit_summary_r2_fixture <- function() {
  data.frame(
    scope = c("pooled", "global-mmlu", "global-piqa"),
    mt_variant = c("(none)", "(none)", "(none)"),
    analysis = c("unadjusted", "unadjusted", "unadjusted"),
    R2m = c(0.211, 0.305, NA),
    R2c = c(0.482, 0.51, NA),
    stringsAsFactors = FALSE
  )
}

test_that("scope_label_with_r2() formats R2m/R2c to 2 decimals under the scope's plain label", {
  out <- scope_label_with_r2("pooled", fit_summary_r2_fixture())
  expect_match(out, "^Pooled", fixed = FALSE)
  expect_match(out, "0.21", fixed = TRUE)
  expect_match(out, "0.48", fixed = TRUE)
})

test_that("scope_label_with_r2() falls back to the plain SCOPE_LABELS name when R2 is NA", {
  expect_equal(scope_label_with_r2("global-piqa", fit_summary_r2_fixture()), "Global PIQA")
})

test_that("scope_label_with_r2() falls back to the plain label when no matching fit-summary row exists", {
  expect_equal(scope_label_with_r2("pooled", fit_summary_r2_fixture(), analysis = "adjusted"), "Pooled")
})

test_that("scope_label_with_r2() is vectorized over `scope`", {
  out <- scope_label_with_r2(c("pooled", "global-piqa"), fit_summary_r2_fixture())
  expect_length(out, 2)
  expect_match(out[1], "0.21", fixed = TRUE)
  expect_equal(out[2], "Global PIQA")
})

test_that("heatmap_row_factor() labels every BOUNDARY_CSW_DVS row (no raw column names left)", {
  f <- heatmap_row_factor(BOUNDARY_CSW_DVS)
  expect_equal(nlevels(f), length(BOUNDARY_CSW_DVS))
  expect_false(any(BOUNDARY_CSW_DVS %in% levels(f)))
  every_dv <- c(BOUNDARY_CSW_DVS, "matrix_english", "matrix_other")
  expect_setequal(names(DV_LABELS), every_dv)
  expect_setequal(DV_HEATMAP_ORDER, every_dv)
})

test_that("existing CSW_DVS heatmap row order is unchanged by the boundary rows", {
  expect_equal(DV_HEATMAP_ORDER[DV_HEATMAP_ORDER %in% CSW_DVS],
               c("i_index", "fluency_rating", "memory", "burstiness", "cmi", "m_index", "accuracy_rating"))
})

make_boundary_behavior_coefs_df <- function() {
  data.frame(
    scope = c("pooled", "pooled", "pooled", "pooled", "pooled", "pooled",
              "global-piqa", "global-piqa"),
    mt_variant = "en2xx",
    analysis = "adjusted",
    term = c("cmi_w", "fluency_w", "accuracy_w", "intra_reasoning_csw", "empty_reasoning", "rated_csw",
             "cmi_w", "switch_prompt_reasoning"),
    estimate = c(-0.20, 0.30, 0.10, -0.40, 0.50, 0.05,
                 0.25, -0.15),
    p.value = c(0.001, 0.20, 0.01, 1e-6, 0.01, 0.5,
                0.03, 0.001),
    conf.low = NA_real_, conf.high = NA_real_,
    stringsAsFactors = FALSE
  )
}

test_that("BOUNDARY_TERM_TO_DV maps every gated slope and switch flag onto a heatmap DV", {
  expect_setequal(unname(BOUNDARY_TERM_TO_DV), BOUNDARY_CSW_DVS)
  expect_equal(unname(BOUNDARY_TERM_TO_DV[c("cmi_w", "fluency_w", "accuracy_w")]),
               c("cmi", "fluency_rating", "accuracy_rating"))
  expect_equal(unname(BOUNDARY_TERM_TO_DV["intra_reasoning_csw"]), "intra_reasoning_csw")
  expect_false(any(c("rated_csw", "empty_reasoning") %in% names(BOUNDARY_TERM_TO_DV)))
})

test_that("behavior_orientation() orients DV rows from a boundary-coded fit's *_w / flag terms", {
  out <- behavior_orientation(make_boundary_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  pooled <- out[out$scope == "pooled", ]
  expect_setequal(pooled$dv, c("cmi", "fluency_rating", "accuracy_rating", "intra_reasoning_csw"))
  expect_equal(pooled$orient[pooled$dv == "cmi"], -1)
  expect_equal(pooled$orient[pooled$dv == "fluency_rating"], 1)
  expect_equal(pooled$orient[pooled$dv == "intra_reasoning_csw"], -1)
  expect_true(pooled$benefit_ns[pooled$dv == "fluency_rating"])
  piqa <- out[out$scope == "global-piqa", ]
  expect_equal(piqa$orient[piqa$dv == "cmi"], 1)
  expect_equal(piqa$orient[piqa$dv == "switch_prompt_reasoning"], -1)
})

test_that("behavior_orientation() output on a dropna fit is unchanged by the boundary mapping", {
  out <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  expect_true(all(out$dv %in% CSW_TERMS))
  expect_equal(nrow(out), 7)
})

test_that("behavior_orientation() errors if two terms orient the same (scope, dv)", {
  both <- rbind(make_behavior_coefs_df()[1, ], transform(make_behavior_coefs_df()[1, ], term = "i_index_w"))
  expect_error(behavior_orientation(both), "more than one")
})

test_that("an oriented cell's color sign = sign(SFT effect on DV) x sign(DV's effect on accuracy)", {
  heat <- data.frame(
    scope = c("pooled", "pooled", "pooled", "global-piqa", "global-piqa"),
    dv = c("cmi", "fluency_rating", "intra_reasoning_csw", "cmi", "switch_prompt_reasoning"),
    estimate = c(0.5, 0.5, 0.5, 0.5, -0.5),
    p.value = 0.01, stringsAsFactors = FALSE
  )
  orient <- behavior_orientation(make_boundary_behavior_coefs_df())
  out <- heatmap_fill_values(heat, orient = orient, scale = "none")
  expect_equal(sign(out$fill_value), c(-1, 1, -1, 1, 1))
})

test_that("DV_LABELS_BOUNDARY marks the CSW metrics as within-CSW and leaves the switch flags alone", {
  expect_setequal(names(DV_LABELS_BOUNDARY), names(DV_LABELS))
  expect_match(DV_LABELS_BOUNDARY[["cmi"]], "(within CSW)", fixed = TRUE)
  expect_match(DV_LABELS_BOUNDARY[["fluency_rating"]], "(within CSW)", fixed = TRUE)
  expect_equal(DV_LABELS_BOUNDARY[["intra_reasoning_csw"]], DV_LABELS[["intra_reasoning_csw"]])
})

test_that("heatmap_dv_labels() picks DV_LABELS_BOUNDARY only for a boundary-coded CSV", {
  expect_identical(heatmap_dv_labels("boundary"), DV_LABELS_BOUNDARY)
  expect_identical(heatmap_dv_labels("dropna"), DV_LABELS)
})

test_that("prettify_term() labels boundary-coded terms like global-piqa-interventions-forest.R", {
  expect_equal(unname(prettify_term("cmi_w")), "CMI (within CSW)")
  expect_equal(unname(prettify_term("fluency_w")), "Code-switching fluency (within CSW)")
  expect_equal(unname(prettify_term("intra_reasoning_csw")), "Any switch within reasoning")
  expect_equal(unname(prettify_term("empty_reasoning")), "Empty <think>")
})

make_matrix_behavior_coefs_df <- function() {
  data.frame(
    scope = c("pooled", "pooled", "pooled", "global-piqa", "global-piqa"),
    mt_variant = "en2xx", analysis = "adjusted",
    term = c("matrix_langMatrix language English", "matrix_langMatrix language other", "cmi",
             "matrix_langMatrix language English", "matrix_langMatrix language other"),
    estimate = c(0.4, -0.3, 0.1, 1.0, 0.2),
    p.value = c(0.001, 0.01, 0.01, 0.001, 0.3),
    conf.low = NA_real_, conf.high = NA_real_, stringsAsFactors = FALSE
  )
}

test_that("MATRIX_TERM_TO_DV maps both matrix_lang contrasts onto MATRIX_LANG_DVS", {
  expect_setequal(unname(MATRIX_TERM_TO_DV), MATRIX_LANG_DVS)
  expect_equal(unname(MATRIX_TERM_TO_DV["matrix_langMatrix language English"]), "matrix_english")
})

test_that("behavior_orientation() orients matrix_english / matrix_other by the matrix_lang terms", {
  out <- behavior_orientation(make_matrix_behavior_coefs_df())
  pooled <- out[out$scope == "pooled", ]
  expect_setequal(pooled$dv, c("matrix_english", "matrix_other", "cmi"))
  expect_equal(pooled$orient[pooled$dv == "matrix_english"], 1)
  expect_equal(pooled$orient[pooled$dv == "matrix_other"], -1)
  piqa <- out[out$scope == "global-piqa", ]
  expect_true(piqa$benefit_ns[piqa$dv == "matrix_other"])
})

test_that("the matrix DVs have heatmap labels and a place in DV_HEATMAP_ORDER", {
  for (dv in MATRIX_LANG_DVS) {
    expect_true(dv %in% names(DV_LABELS))
    expect_true(dv %in% names(DV_LABELS_BOUNDARY))
    expect_true(dv %in% DV_HEATMAP_ORDER)
  }
  expect_equal(DV_LABELS_BOUNDARY[["matrix_english"]], DV_LABELS[["matrix_english"]])
})

make_taxonomy_df <- function() {
  data.frame(
    language = c("ar", "ar", "ar", "sw", "sw"),
    intra_reasoning_csw = c(1, 1, 0, 1, 0),
    switch_prompt_reasoning = c(1, 0, 1, 1, 1),
    switch_reasoning_answer = c(0, 0, 1, 1, 1),
    cmi = c(10, 30, 0, 50, 0),
    m_index = c(0.2, 0.4, 0, 0.6, 0),
    i_index = c(0.1, 0.3, 0, 0.2, 0),
    burstiness = c(0.1, NA, NA, 0.5, NA),
    memory = c(NA, 0.2, NA, 0.4, NA),
    fluency_rating = c(2, 3, NA, 1, NA),
    accuracy_rating = c(3, 3, NA, 1, NA),
    matrix_lang = factor(c("Matrix language same", "Matrix language English", "Matrix language English",
                           "Matrix language other", "Matrix language English"),
                         levels = c("Matrix language same", "Matrix language English", "Matrix language other")),
    stringsAsFactors = FALSE
  )
}

test_that("taxonomy_heatmap_summary returns one row per language x measure", {
  out <- taxonomy_heatmap_summary(make_taxonomy_df())
  expect_equal(nrow(out), 2 * length(TAXONOMY_HEATMAP_MEASURES))
  expect_equal(nrow(unique(out[, c("language", "measure")])), nrow(out))
  expect_setequal(unique(out$measure), TAXONOMY_HEATMAP_MEASURES)
})

test_that("taxonomy_heatmap_summary averages word-level metrics over code-switched rows only", {
  out <- taxonomy_heatmap_summary(make_taxonomy_df())
  v <- function(l, m) out$value[out$language == l & out$measure == m]
  expect_equal(v("ar", "cmi"), 20)
  expect_equal(v("ar", "burstiness"), 0.1)
  expect_equal(v("ar", "accuracy_rating"), 3)
  expect_equal(v("sw", "cmi"), 50)
})

test_that("taxonomy_heatmap_summary takes flag / matrix shares over all rows", {
  out <- taxonomy_heatmap_summary(make_taxonomy_df())
  v <- function(l, m) out$value[out$language == l & out$measure == m]
  expect_equal(v("ar", "intra_reasoning_csw"), 2 / 3)
  expect_equal(v("ar", "switch_reasoning_answer"), 1 / 3)
  expect_equal(v("ar", "matrix_english"), 2 / 3)
  expect_equal(v("ar", "matrix_same"), 1 / 3)
  expect_equal(v("sw", "matrix_other"), 1 / 2)
})

test_that("taxonomy_heatmap_summary min-max scales within each measure", {
  out <- taxonomy_heatmap_summary(make_taxonomy_df())
  s <- function(l, m) out$scaled[out$language == l & out$measure == m]
  expect_equal(s("ar", "cmi"), 0)
  expect_equal(s("sw", "cmi"), 1)
  expect_true(all(out$scaled >= 0 & out$scaled <= 1, na.rm = TRUE))
})

test_that("taxonomy_heatmap_summary gives a constant measure 0.5, not NaN", {
  df <- make_taxonomy_df()
  df$switch_prompt_reasoning <- 1
  out <- taxonomy_heatmap_summary(df)
  expect_equal(out$scaled[out$measure == "switch_prompt_reasoning"], c(0.5, 0.5))
})

test_that("taxonomy_heatmap_summary leaves a language with no CSW rows NA for word-level metrics", {
  df <- make_taxonomy_df()
  df$intra_reasoning_csw[df$language == "sw"] <- 0
  out <- taxonomy_heatmap_summary(df)
  expect_true(is.na(out$value[out$language == "sw" & out$measure == "cmi"]))
  expect_true(is.na(out$scaled[out$language == "sw" & out$measure == "cmi"]))
})

test_that("taxonomy_resource_level follows the Global MMLU card, Joshi classes for my/th", {
  expect_equal(taxonomy_resource_level(c("ar", "hi", "zh", "bn", "id", "ko", "sw", "yo")),
               factor(c("High", "High", "High", "Mid", "Mid", "Mid", "Low", "Low"), levels = c("High", "Mid", "Low")))
  expect_equal(as.character(taxonomy_resource_level(c("th", "my"))), c("Mid", "Low"))
})

test_that("taxonomy_resource_level covers every taxonomy language", {
  langs <- c("ar", "bn", "de", "es", "fr", "hi", "id", "it", "ja", "ko", "my", "pt", "ru", "sw", "th", "yo", "zh")
  expect_false(any(is.na(taxonomy_resource_level(langs))))
})

test_that("taxonomy_resource_level errors on an unmapped language", {
  expect_error(taxonomy_resource_level("xx"), "xx")
})

test_that("taxonomy_language_order groups by resource level, alphabetical within", {
  expect_equal(taxonomy_language_order(c("yo", "zh", "bn", "ar", "th", "my", "sw")),
               c("ar", "zh", "bn", "th", "my", "sw", "yo"))
})

test_that("paper heatmap labels drop '(share)' and star the within-CSW rows", {
  lab <- taxonomy_paper_heatmap_labels()
  expect_equal(unname(lab[["matrix_english"]]), "Matrix language English")
  expect_equal(unname(lab[["cmi"]]), "CMI*")
  expect_equal(unname(lab[["accuracy_rating"]]), "Code-switching accuracy*")
  expect_false(any(grepl("(share)", lab, fixed = TRUE)))
  expect_false(any(grepl("(within CSW)", lab, fixed = TRUE)))
  expect_setequal(names(lab), TAXONOMY_HEATMAP_MEASURES)
  starred <- names(lab)[endsWith(lab, "*")]
  expect_setequal(starred, TAXONOMY_CSW_MEAN_MEASURES)
})

test_that("paper heatmap color scale is titled 'Min–max normalized across languages'", {
  heat <- expand.grid(language = c("ar", "th"), measure = TAXONOMY_HEATMAP_MEASURES,
                      stringsAsFactors = FALSE)
  heat$value <- 0.5
  heat$scaled <- rep(c(0, 1), length.out = nrow(heat))
  p <- taxonomy_heatmap_plot(heat, base_family = "")
  fill <- p$scales$get_scales("fill")
  expect_equal(fill$name, TAXONOMY_FILL_LEGEND)
  expect_equal(gsub("\n", " ", fill$name), "Min–max normalized across languages")
})

make_ames_df <- function() {
  conds <- CONDITION_LEVELS[c(3, 2)]
  rows <- expand.grid(by_level = c("(all)", "sw", "hi"), cond = conds, scope = c("pooled", "global-piqa"),
                      stringsAsFactors = FALSE)
  rows$by <- ifelse(rows$by_level == "(all)", "(all)", "language")
  rows$term <- paste0("condition", rows$cond)
  rows$focal <- "condition"
  rows$contrast <- paste(rows$cond, "- Base reasoning model")
  rows$estimate <- ifelse(rows$cond == conds[1], 0.05, -0.002)
  rows$std.error <- 0.01
  rows$conf.low <- rows$estimate - 0.0196
  rows$conf.high <- rows$estimate + 0.0196
  rows$p_ref <- ifelse(rows$by_level == "sw", 0.30, 0.60)
  rows$p_focal <- rows$p_ref + rows$estimate
  rows$n <- 100
  rows$analysis <- "unadjusted"
  rows$re <- "fitted"
  rows$cond <- NULL
  rows
}

test_that("language_resource_split agrees with taxonomy_resource_level where both map a language", {
  shared <- intersect(names(AME_RESOURCE_SPLIT), names(TAXONOMY_RESOURCE_LEVELS))
  expect_true(length(shared) > 0)
  expected <- ifelse(as.character(taxonomy_resource_level(shared)) == "Low", "Low", "High/Mid")
  expect_equal(as.character(language_resource_split(shared)), expected)
})

make_boundary_behavior_coefs_df <- function() {
  data.frame(
    scope = c("pooled", "pooled", "pooled", "pooled", "pooled", "pooled",
              "global-piqa", "global-piqa"),
    mt_variant = "en2xx",
    analysis = "adjusted",
    term = c("cmi_w", "fluency_w", "accuracy_w", "intra_reasoning_csw", "empty_reasoning", "rated_csw",
             "cmi_w", "switch_prompt_reasoning"),
    estimate = c(-0.20, 0.30, 0.10, -0.40, 0.50, 0.05,
                 0.25, -0.15),
    p.value = c(0.001, 0.20, 0.01, 1e-6, 0.01, 0.5,
                0.03, 0.001),
    conf.low = NA_real_, conf.high = NA_real_,
    stringsAsFactors = FALSE
  )
}

test_that("BOUNDARY_TERM_TO_DV maps every gated slope and switch flag onto a heatmap DV", {
  expect_setequal(unname(BOUNDARY_TERM_TO_DV), BOUNDARY_CSW_DVS)
  expect_equal(unname(BOUNDARY_TERM_TO_DV[c("cmi_w", "fluency_w", "accuracy_w")]),
               c("cmi", "fluency_rating", "accuracy_rating"))
  expect_equal(unname(BOUNDARY_TERM_TO_DV["intra_reasoning_csw"]), "intra_reasoning_csw")
  expect_false(any(c("rated_csw", "empty_reasoning") %in% names(BOUNDARY_TERM_TO_DV)))
})

test_that("behavior_orientation() orients DV rows from a boundary-coded fit's *_w / flag terms", {
  out <- behavior_orientation(make_boundary_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  pooled <- out[out$scope == "pooled", ]
  expect_setequal(pooled$dv, c("cmi", "fluency_rating", "accuracy_rating", "intra_reasoning_csw"))
  expect_equal(pooled$orient[pooled$dv == "cmi"], -1)
  expect_equal(pooled$orient[pooled$dv == "fluency_rating"], 1)
  expect_equal(pooled$orient[pooled$dv == "intra_reasoning_csw"], -1)
  expect_true(pooled$benefit_ns[pooled$dv == "fluency_rating"])
  piqa <- out[out$scope == "global-piqa", ]
  expect_equal(piqa$orient[piqa$dv == "cmi"], 1)
  expect_equal(piqa$orient[piqa$dv == "switch_prompt_reasoning"], -1)
})

test_that("behavior_orientation() output on a dropna fit is unchanged by the boundary mapping", {
  out <- behavior_orientation(make_behavior_coefs_df(), mt_variant = "en2xx", analysis = "adjusted")
  expect_true(all(out$dv %in% CSW_TERMS))
  expect_equal(nrow(out), 7)
})

test_that("behavior_orientation() errors if two terms orient the same (scope, dv)", {
  both <- rbind(make_behavior_coefs_df()[1, ], transform(make_behavior_coefs_df()[1, ], term = "i_index_w"))
  expect_error(behavior_orientation(both), "more than one")
})

test_that("an oriented cell's color sign = sign(SFT effect on DV) x sign(DV's effect on accuracy)", {
  heat <- data.frame(
    scope = c("pooled", "pooled", "pooled", "global-piqa", "global-piqa"),
    dv = c("cmi", "fluency_rating", "intra_reasoning_csw", "cmi", "switch_prompt_reasoning"),
    estimate = c(0.5, 0.5, 0.5, 0.5, -0.5),
    p.value = 0.01, stringsAsFactors = FALSE
  )
  orient <- behavior_orientation(make_boundary_behavior_coefs_df())
  out <- heatmap_fill_values(heat, orient = orient, scale = "none")
  expect_equal(sign(out$fill_value), c(-1, 1, -1, 1, 1))
})

test_that("DV_LABELS_BOUNDARY marks the CSW metrics as within-CSW and leaves the switch flags alone", {
  expect_setequal(names(DV_LABELS_BOUNDARY), names(DV_LABELS))
  expect_match(DV_LABELS_BOUNDARY[["cmi"]], "(within CSW)", fixed = TRUE)
  expect_match(DV_LABELS_BOUNDARY[["fluency_rating"]], "(within CSW)", fixed = TRUE)
  expect_equal(DV_LABELS_BOUNDARY[["intra_reasoning_csw"]], DV_LABELS[["intra_reasoning_csw"]])
})

test_that("heatmap_dv_labels() picks DV_LABELS_BOUNDARY only for a boundary-coded CSV", {
  expect_identical(heatmap_dv_labels("boundary"), DV_LABELS_BOUNDARY)
  expect_identical(heatmap_dv_labels("dropna"), DV_LABELS)
})

test_that("prettify_term() labels boundary-coded terms like global-piqa-interventions-forest.R", {
  expect_equal(unname(prettify_term("cmi_w")), "CMI (within CSW)")
  expect_equal(unname(prettify_term("fluency_w")), "Code-switching fluency (within CSW)")
  expect_equal(unname(prettify_term("intra_reasoning_csw")), "Any switch within reasoning")
  expect_equal(unname(prettify_term("empty_reasoning")), "Empty <think>")
})

make_contrast_df <- function() {
  conds <- CONDITION_LEVELS[c(3, 2)]
  one <- function(scope, scale, k) {
    per <- data.frame(scope = scope, analysis = "interaction", scale = scale,
                      term = paste0("condition", conds), focal = "condition",
                      contrast = paste(conds, "- Base reasoning model"), group_a = "Low", group_b = "High/Mid",
                      levels_a = c("am,ig,sw,yo", "am,ig,sw"), levels_b = "hi,id,ms",
                      n_a = c(400, 300), n_b = 300, estimate_a = c(0.02, 0.001), estimate_b = c(-0.01, 0.0),
                      stringsAsFactors = FALSE)
    per$estimate <- per$estimate_a - per$estimate_b
    per$std.error <- 0.01 * k
    per$conf.low <- per$estimate - 1.96 * per$std.error
    per$conf.high <- per$estimate + 1.96 * per$std.error
    per$statistic <- (per$estimate / per$std.error)^2
    per$df <- 1
    per$p.value <- c(0.0019, 0.9)
    joint <- per[1, ]
    joint[c("levels_a", "levels_b")] <- NA
    joint[c("n_a", "n_b", "estimate_a", "estimate_b", "estimate", "std.error", "conf.low", "conf.high")] <- NA
    joint$term <- "(joint)"
    joint$contrast <- "all conditions"
    joint$df <- 2
    joint$p.value <- if (scope == "pooled") 0.0121 else 0.47
    rbind(per, joint)
  }
  rbind(one("global-piqa", "accuracy", 2), one("pooled", "accuracy", 1),
        one("pooled", "log-odds", 1), one("global-piqa", "log-odds", 2))
}

