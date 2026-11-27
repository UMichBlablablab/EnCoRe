# Unit tests for notebooks/paper-heatmap-helpers.R -- the pure data-shaping helpers behind
# notebooks/paper-heatmap-3panel.R (the paper's three-panel intervention x behavior
# heatmap). In-memory fixtures only, no CSVs, no plotting.
#
# Run all tests in this directory with: bash tests/run-tests.sh

library(testthat)

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))
source(file.path(repo_root, "notebooks", "paper-heatmap-helpers.R"))

# --- fixtures ------------------------------------------------------------------

SCOPES <- c("pooled", "global-mmlu", "global-piqa")
SHOWN_DVS <- c("accuracy_rating", "switch_reasoning_answer", "m_index", "memory", "burstiness",
               "fluency_rating", "i_index", "switch_prompt_reasoning", "intra_reasoning_csw")
ALL_DVS <- c(SHOWN_DVS, "cmi")
CONDS <- CONDITION_LEVELS[-1]

# DV coefficients: both the full fit (estimate 99, p = 0.5) and its _vif-dropped refit for
# every (scope, dv), exactly as pooled_csw_dv_coefs_<tag>.csv has them, plus an intercept.
make_dv_coefs <- function() {
  rows <- list()
  for (s in SCOPES) for (dv in ALL_DVS) {
    terms <- c("(Intercept)", paste0("condition", CONDS))
    est <- c(0, seq_along(CONDS) / 10)
    rows[[length(rows) + 1]] <- data.frame(
      scope = s, mt_variant = "en2xx", analysis = paste0("dv:", dv, "_vif-dropped"), dv = dv,
      effect = "fixed", term = terms, estimate = est, p.value = 0.0001, stringsAsFactors = FALSE)
    rows[[length(rows) + 1]] <- data.frame(
      scope = s, mt_variant = "en2xx", analysis = paste0("dv:", dv), dv = dv,
      effect = "fixed", term = terms, estimate = 99, p.value = 0.5, stringsAsFactors = FALSE)
  }
  do.call(rbind, rows)
}

# Behavior -> accuracy coefficients (boundary coding, adjusted_vif-dropped, cmi_w dropped
# as in pooled_glmer_coefs_final.csv). fluency_w and i_index_w are negative everywhere;
# the "adjusted" rows (estimate -5, with cmi_w) must be ignored.
make_orient_coefs <- function() {
  terms <- c("accuracy_w", "switch_reasoning_answer", "m_index_w", "memory_w", "burstiness_w",
             "fluency_w", "i_index_w", "switch_prompt_reasoning", "intra_reasoning_csw")
  est <- c(0.9, 0.8, 0.7, 0.6, 0.5, -0.1, -0.2, 0.3, 0.2)
  rows <- lapply(SCOPES, function(s) {
    data.frame(scope = s, mt_variant = "en2xx", analysis = "adjusted_vif-dropped", effect = "fixed",
               term = c(terms, "train_exs"), estimate = c(est, 0.01), p.value = 0.01,
               conf.low = c(est, 0.01) - 0.05, conf.high = c(est, 0.01) + 0.05, stringsAsFactors = FALSE)
  })
  full <- rows[[1]]
  full$analysis <- "adjusted"
  full <- rbind(full, transform(full[1, ], term = "cmi_w"))
  full$estimate <- -5
  do.call(rbind, c(rows, list(full)))
}

# --- paper_heatmap_data ----------------------------------------------------------

test_that("keeps only the vif-dropped DV fits' condition terms, one row per cell", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  expect_equal(nrow(d), length(SCOPES) * length(SHOWN_DVS) * length(CONDS))
  expect_false(any(d$estimate == 99))
  expect_false(anyDuplicated(d[, c("scope", "dv", "condition")]) > 0)
})

test_that("drops CMI and orders rows like the forest (pooled accuracy estimate, bottom -> top)", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  expect_false("cmi" %in% d$dv)
  expected_bottom_to_top <- c("i_index", "fluency_rating", "intra_reasoning_csw", "switch_prompt_reasoning",
                              "burstiness", "memory", "m_index", "switch_reasoning_answer", "accuracy_rating")
  expect_equal(levels(d$label), unname(PAPER_HEATMAP_ROW_LABELS[expected_bottom_to_top]))
  expect_equal(levels(d$label)[1], "I-Index")
})

test_that("conditions and panels follow CONDITION_LEVELS / PAPER_HEATMAP_SCOPE_LABELS order", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  expect_equal(levels(d$condition), CONDS)
  expect_equal(levels(d$panel), c("Pooled", "Global MMLU", "Global PIQA"))
})

test_that("fill is oriented by the behavior -> accuracy sign and row-scaled", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  top <- CONDS[length(CONDS)]
  fl <- d[d$dv == "fluency_rating" & d$scope == "pooled" & d$condition == top, ]
  mem <- d[d$dv == "memory" & d$scope == "pooled" & d$condition == top, ]
  expect_equal(fl$fill_value, -1)
  expect_equal(mem$fill_value, 1)
  expect_equal(mem$sig, "***")
})

test_that("errors when a shown DV has no orientation entry", {
  o <- make_orient_coefs()
  o <- o[!(o$term == "memory_w" & o$scope == "global-piqa"), ]
  expect_error(paper_heatmap_data(make_dv_coefs(), o), "orientation")
})

test_that("errors on duplicate (scope, dv, condition) cells", {
  dv <- make_dv_coefs()
  dup <- dv[dv$analysis == "dv:memory_vif-dropped" & dv$scope == "pooled", ]
  expect_error(paper_heatmap_data(rbind(dv, dup), make_orient_coefs()), "Duplicate")
})

test_that("errors when a shown DV is missing from a scope", {
  dv <- make_dv_coefs()
  dv <- dv[!(dv$dv == "burstiness" & dv$scope == "global-mmlu"), ]
  expect_error(paper_heatmap_data(dv, make_orient_coefs()), "missing")
})

# --- check_output_path -------------------------------------------------------------

test_that("check_output_path refuses to overwrite unless forced", {
  f <- tempfile(fileext = ".pdf")
  expect_silent(check_output_path(f))
  file.create(f)
  expect_error(check_output_path(f), "exists")
  expect_silent(check_output_path(f, force = TRUE))
})

# --- hatch_segments (dashed shading for behaviors with n.s. effect on accuracy) -------

# make_orient_coefs() with memory_w made non-significant in global-piqa only.
make_orient_coefs_ns <- function() {
  o <- make_orient_coefs()
  hit <- o$term == "memory_w" & o$scope == "global-piqa" & o$analysis == "adjusted_vif-dropped"
  o$p.value[hit] <- 0.4
  o
}

test_that("paper_heatmap_data carries benefit_ns per (scope, dv)", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs_ns())
  expect_true(all(d$benefit_ns[d$dv == "memory" & d$scope == "global-piqa"]))
  expect_false(any(d$benefit_ns[!(d$dv == "memory" & d$scope == "global-piqa")]))
})

test_that("hatch_segments only covers cells whose behavior is n.s. for accuracy", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs_ns())
  h <- hatch_segments(d, n_lines = 4)
  expect_equal(nrow(h), length(CONDS) * 4)
  expect_setequal(unique(as.character(h$panel)), "Global PIQA")
  expect_true(all(h$y >= as.integer(d$label[d$dv == "memory"][1]) - 0.5))
  expect_true(all(h$yend <= as.integer(d$label[d$dv == "memory"][1]) + 0.5))
})

test_that("hatch_segments stay inside their tile and keep the cell's fill_value", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs_ns())
  h <- hatch_segments(d, n_lines = 5)
  xc <- round((h$x + h$xend) / 2)
  expect_true(all(h$x >= xc - 0.5 - 1e-9 & h$xend <= xc + 0.5 + 1e-9))
  expect_true(all(h$xend > h$x))
  top <- CONDS[length(CONDS)]
  cell <- d[d$dv == "memory" & d$scope == "global-piqa" & d$condition == top, ]
  expect_true(all(h$fill_value[h$x >= as.integer(cell$condition) - 0.5 & h$xend <= as.integer(cell$condition) + 0.5] == cell$fill_value))
})

test_that("hatch_segments returns an empty frame when nothing is n.s.", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  h <- hatch_segments(d)
  expect_equal(nrow(h), 0)
  expect_true(all(c("x", "xend", "y", "yend", "fill_value", "panel") %in% names(h)))
})

# --- matrix-language rows (include_matrix = TRUE; --matrix-tag) ------------------------

# DV fits for MATRIX_LANG_DVS, shaped like pooled_csw_dv_coefs_<matrix-tag>.csv.
make_matrix_dv_coefs <- function() {
  rows <- list()
  for (s in SCOPES) for (dv in MATRIX_LANG_DVS) {
    rows[[length(rows) + 1]] <- data.frame(
      scope = s, mt_variant = "en2xx", analysis = paste0("dv:", dv, "_vif-dropped"), dv = dv,
      effect = "fixed", term = paste0("condition", CONDS), estimate = -seq_along(CONDS) / 10,
      p.value = 0.0001, stringsAsFactors = FALSE)
  }
  do.call(rbind, rows)
}

# Orientation with the accuracy model's matrix_lang contrasts: English helps (+1.0, the
# top row), other hurts (-0.5, the bottom row).
make_orient_coefs_matrix <- function() {
  o <- make_orient_coefs()
  extra <- do.call(rbind, lapply(SCOPES, function(s) {
    data.frame(scope = s, mt_variant = "en2xx", analysis = "adjusted_vif-dropped", effect = "fixed",
               term = names(MATRIX_TERM_TO_DV), estimate = c(1.0, -0.5), p.value = 0.01,
               conf.low = c(0.95, -0.55), conf.high = c(1.05, -0.45), stringsAsFactors = FALSE)
  }))
  rbind(o, extra)
}

test_that("default call is unchanged: 9 rows, matrix rows absent even if present in the CSVs", {
  d <- paper_heatmap_data(rbind(make_dv_coefs(), make_matrix_dv_coefs()), make_orient_coefs_matrix())
  expect_equal(nlevels(d$label), 9)
  expect_false(any(MATRIX_LANG_DVS %in% d$dv))
})

test_that("include_matrix adds both matrix rows, worded and ordered like the forest", {
  d <- paper_heatmap_data(rbind(make_dv_coefs(), make_matrix_dv_coefs()), make_orient_coefs_matrix(),
                          include_matrix = TRUE)
  expect_equal(nlevels(d$label), 11)
  expect_equal(levels(d$label)[1], "Matrix language is other")
  expect_equal(levels(d$label)[11], "Matrix language is English")
})

test_that("matrix rows are oriented by the matrix_lang contrasts", {
  d <- paper_heatmap_data(rbind(make_dv_coefs(), make_matrix_dv_coefs()), make_orient_coefs_matrix(),
                          include_matrix = TRUE)
  top <- CONDS[length(CONDS)]
  en <- d[d$dv == "matrix_english" & d$scope == "pooled" & d$condition == top, ]
  ot <- d[d$dv == "matrix_other" & d$scope == "pooled" & d$condition == top, ]
  expect_equal(en$fill_value, -1)  # negative estimate x helpful direction
  expect_equal(ot$fill_value, 1)   # negative estimate x harmful direction
})

test_that("include_matrix errors clearly when the matrix DV fits weren't supplied", {
  expect_error(paper_heatmap_data(make_dv_coefs(), make_orient_coefs_matrix(), include_matrix = TRUE),
               "matrix_english")
})

# --- legend wording -----------------------------------------------------------------

test_that("the star key matches sig_stars()'s thresholds and names what the stars test", {
  for (p in c(0.04, 0.009, 0.0009)) {
    expect_match(PAPER_HEATMAP_STARS_KEY, paste0(sig_stars(p), " p < ."), fixed = TRUE)
  }
  expect_match(PAPER_HEATMAP_STARS_KEY, "SFT on behavior", fixed = TRUE)
})

test_that("the hatch key names the p >= .05 behavior -> accuracy criterion hatch_segments() uses", {
  expect_match(PAPER_HEATMAP_HATCH_KEY, "p ≥ .05", fixed = TRUE)
  expect_match(PAPER_HEATMAP_HATCH_KEY, "accuracy", fixed = TRUE)
})

# --- non-final fits (Gemma-teacher): plain dv:<x> fits, "adjusted" orientation, omitted rows ---

# Like pooled_glmer_coefs_gemma-plus-noteacher-nointra-nomatrix.csv: analysis "adjusted"
# only (--vif-mode=off), and no intra_reasoning_csw term (dropped by hand).
make_orient_coefs_gemma <- function() {
  o <- make_orient_coefs()
  o <- o[o$analysis == "adjusted_vif-dropped" & o$term != "intra_reasoning_csw", ]
  o$analysis <- "adjusted"
  o
}

# Like a --vif-mode=off DV run: only the plain dv:<x> fits, no _vif-dropped refits.
make_dv_coefs_full_only <- function() {
  dv <- make_dv_coefs()
  dv <- dv[!grepl("_vif-dropped$", dv$analysis), ]
  dv$estimate[dv$term != "(Intercept)"] <- rep(seq_along(CONDS) / 10, length.out = sum(dv$term != "(Intercept)"))
  dv$p.value <- 0.0001
  dv
}

test_that("dv_analysis_suffix = '' selects the plain dv:<x> fits and ignores the refits", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs(), dv_analysis_suffix = "")
  expect_true(all(d$estimate == 99))
  expect_equal(nrow(d), length(SCOPES) * length(SHOWN_DVS) * length(CONDS))
})

test_that("omit_dvs removes the row and skips its missing/unoriented checks", {
  d <- paper_heatmap_data(make_dv_coefs_full_only(), make_orient_coefs_gemma(),
                          dv_analysis_suffix = "", orient_analysis = "adjusted",
                          omit_dvs = "intra_reasoning_csw")
  expect_false("intra_reasoning_csw" %in% d$dv)
  expect_equal(nrow(d), length(SCOPES) * (length(SHOWN_DVS) - 1) * length(CONDS))
  expect_false(PAPER_HEATMAP_ROW_LABELS[["intra_reasoning_csw"]] %in% levels(d$label))
  # Without the omission, the unoriented row still errors.
  expect_error(paper_heatmap_data(make_dv_coefs_full_only(), make_orient_coefs_gemma(),
                                  dv_analysis_suffix = "", orient_analysis = "adjusted"),
               "orientation")
})

test_that("omit_dvs also skips the missing-dv check for the omitted row", {
  dv <- make_dv_coefs()
  dv <- dv[dv$dv != "intra_reasoning_csw", ]
  expect_error(paper_heatmap_data(dv, make_orient_coefs()), "missing")
  d <- paper_heatmap_data(dv, make_orient_coefs(), omit_dvs = "intra_reasoning_csw")
  expect_false("intra_reasoning_csw" %in% d$dv)
})

test_that("omit_dvs rejects names that aren't heatmap rows", {
  expect_error(paper_heatmap_data(make_dv_coefs(), make_orient_coefs(), omit_dvs = "intra_reasoning"),
               "omit")
})

# --- paper_heatmap_out_name (default --out) -------------------------------------------

test_that("paper_heatmap_out_name() reproduces the final figure's names by default", {
  expect_equal(paper_heatmap_out_name(), "heatmap-3panel-oriented_vif-dropped-en2xx_final.pdf")
  expect_equal(paper_heatmap_out_name(matrix = TRUE, hatched = TRUE),
               "heatmap-3panel-oriented_vif-dropped-en2xx_final_matrix_hatched.pdf")
})

test_that("paper_heatmap_out_name() names full-fit figures by their orienting tag", {
  expect_equal(paper_heatmap_out_name(orient_tag = "gemma-plus-noteacher-nointra-nomatrix",
                                      dv_analysis = "full", hatched = TRUE),
               "heatmap-3panel-oriented-en2xx_gemma-plus-noteacher-nointra-nomatrix_hatched.pdf")
})

# --- scopes (single-panel versions) ----------------------------------------------------

test_that("scopes restricts the panels, keeping the pooled-based row order", {
  full <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs(), scopes = "global-mmlu")
  expect_equal(unique(d$scope), "global-mmlu")
  expect_equal(levels(d$panel), "Global MMLU")
  expect_equal(nrow(d), length(SHOWN_DVS) * length(CONDS))
  expect_equal(levels(d$label), levels(full$label))
})

test_that("scopes skips the missing-dv check for scopes not shown", {
  dv <- make_dv_coefs()
  dv <- dv[!(dv$dv == "burstiness" & dv$scope == "global-piqa"), ]
  expect_silent(paper_heatmap_data(dv, make_orient_coefs(), scopes = "global-mmlu"))
})

test_that("scopes rejects unknown scope names", {
  expect_error(paper_heatmap_data(make_dv_coefs(), make_orient_coefs(), scopes = "mmlu"), "scopes")
})

test_that("paper_heatmap_out_name() appends the scopes only when not all three are shown", {
  expect_equal(paper_heatmap_out_name(scopes = c("pooled", "global-mmlu", "global-piqa")),
               "heatmap-3panel-oriented_vif-dropped-en2xx_final.pdf")
  expect_equal(paper_heatmap_out_name(orient_tag = "gemma-plus-noteacher-nointra-nomatrix", dv_analysis = "full",
                                      hatched = TRUE, scopes = "global-mmlu"),
               "heatmap-3panel-oriented-en2xx_gemma-plus-noteacher-nointra-nomatrix_global-mmlu_hatched.pdf")
})

# --- narrative style (--narrative) ----------------------------------------------------

test_that("paper_condition_short() uses the paper's short condition names", {
  expect_equal(paper_condition_short(c("Fine-tune to perform machine translation",
                                       "Fine-tune to translate reasoning prompts into English",
                                       "Fine-tune to perform strategically code-switched reasoning")),
               c("Machine translation", "Translated prompts", "Strategic CSW"))
  expect_equal(paper_condition_short("Fine-tune for reasoning in English (Gemma demonstrations)"),
               "English reasoning (Gemma)")
  expect_equal(paper_condition_short("Something new"), "Something new")
})

test_that("paper_condition_group() separates translation tasks from reasoning demonstrations", {
  g <- paper_condition_group(c("Fine-tune to perform machine translation",
                               "Fine-tune to translate reasoning prompts into English",
                               "Fine-tune to perform native-language reasoning (Gemma demonstrations)"))
  expect_equal(as.character(g), c("Translation tasks", "Translation tasks", "Reasoning demonstrations"))
  expect_equal(levels(g), c("Translation tasks", "Reasoning demonstrations"))
})

test_that("paper_text_colour() uses white text only on dark blue cells", {
  # The orange end (HEATMAP_LOW) is light enough that black reads better there.
  expect_equal(paper_text_colour(c(-1, -0.7, 0, 0.5, 0.9, NA)),
               c("black", "black", "black", "black", "white", "black"))
})

test_that("paper_heatmap_narrative() requires a single panel", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs())
  expect_error(paper_heatmap_narrative(d), "one scope")
})

test_that("paper_heatmap_narrative() groups rows by whether the behavior predicts accuracy", {
  oc <- make_orient_coefs()
  oc$p.value[oc$term == "memory_w"] <- 0.5
  d <- paper_heatmap_data(make_dv_coefs(), oc, scopes = "pooled")
  n <- paper_heatmap_narrative(d)
  expect_true(any(n$benefit_ns) && !all(n$benefit_ns))
  expect_equal(levels(n$row_group), unname(PAPER_HEATMAP_ROW_GROUPS))
  expect_true(all(n$row_group[n$benefit_ns] == PAPER_HEATMAP_ROW_GROUPS[["ns"]]))
  expect_true(all(n$row_group[!n$benefit_ns] == PAPER_HEATMAP_ROW_GROUPS[["sig"]]))
  expect_equal(nrow(n), nrow(d))
})

test_that("paper_heatmap_narrative() marks each row with the direction that predicts accuracy", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs(), scopes = "pooled")
  n <- paper_heatmap_narrative(d)
  up <- n$orient > 0
  expect_true(all(grepl("↑$", n$short_label[up])))
  expect_true(all(grepl("↓$", n$short_label[!up])))
  # Row order (bottom -> top) is kept from paper_heatmap_data().
  base_order <- sub(" [↑↓]$", "", levels(n$short_label))
  expect_equal(base_order, unname(PAPER_HEATMAP_SHORT_ROW_LABELS[d$dv[match(levels(d$label), d$label)]]))
})

test_that("paper_heatmap_narrative() adds short, grouped condition columns in the original order", {
  d <- paper_heatmap_data(make_dv_coefs(), make_orient_coefs(), scopes = "pooled")
  n <- paper_heatmap_narrative(d)
  expect_equal(levels(n$cond_short), paper_condition_short(levels(d$condition)))
  expect_true(all(n$cond_group[n$condition == "Fine-tune to perform machine translation"] == "Translation tasks"))
  expect_equal(n$text_colour, paper_text_colour(n$fill_value))
})

test_that("paper_heatmap_narrative() keeps stars black on faded (no clear link) rows", {
  oc <- make_orient_coefs()
  oc$p.value[oc$term == "memory_w"] <- 0.5
  n <- paper_heatmap_narrative(paper_heatmap_data(make_dv_coefs(), oc, scopes = "pooled"))
  expect_true(all(n$text_colour[n$benefit_ns] == "black"))
  expect_true(any(n$text_colour[!n$benefit_ns] == "white"))
})

test_that("paper_heatmap_out_name() appends _narrative", {
  expect_equal(paper_heatmap_out_name(orient_tag = "gemma-plus-noteacher-nointra-nomatrix", dv_analysis = "full",
                                      scopes = "pooled", narrative = TRUE),
               "heatmap-3panel-oriented-en2xx_gemma-plus-noteacher-nointra-nomatrix_pooled_narrative.pdf")
})

# --- --show-estimates (narrative cells print the unscaled SFT effect) -------------------

test_that("paper_cell_label() prints a signed 2-significant-digit estimate before its stars", {
  expect_equal(paper_cell_label(c(0.1234, -0.014611, 1.234), c("***", "**", "*")),
               c("+0.12***", "−0.015**", "+1.2*"))
})

test_that("paper_cell_label() leaves non-significant cells blank", {
  expect_equal(paper_cell_label(c(0.5, -0.2, NA), c("", NA, "*")), c("", "", ""))
})

test_that("paper_heatmap_out_name() appends _est after _narrative only when asked", {
  expect_equal(paper_heatmap_out_name(scopes = "pooled", narrative = TRUE, estimates = TRUE),
               "heatmap-3panel-oriented_vif-dropped-en2xx_final_pooled_narrative_est.pdf")
  expect_equal(paper_heatmap_out_name(scopes = "pooled", narrative = TRUE),
               "heatmap-3panel-oriented_vif-dropped-en2xx_final_pooled_narrative.pdf")
})

# --- --focused (significant rows only, direction blocks, 2-decimal estimates) -----------

test_that("paper_cell_label_2dp() prints a signed 2-decimal estimate with its stars on the next line", {
  expect_equal(paper_cell_label_2dp(c(0.3712, -0.0093, 0.035, 1.234), c("***", "***", "**", "*")),
               c("+0.37\n***", "−0.01\n***", "+0.04\n**", "+1.23\n*"))
})

test_that("paper_cell_label_2dp() never prints a significant cell as zero", {
  expect_equal(paper_cell_label_2dp(c(-0.0041, 0.0047, -0.0049), c("***", "*", "**")),
               c("−<0.01\n***", "+<0.01\n*", "−<0.01\n**"))
})

test_that("paper_cell_label_2dp() leaves non-significant cells blank", {
  expect_equal(paper_cell_label_2dp(c(0.5, -0.2, NA), c("", NA, "*")), c("", "", ""))
})

MT <- "Fine-tune to perform machine translation"

# Pooled narrative data with memory n.s. for accuracy and a distinct MT effect per behavior,
# so the MT-based row order differs from the forest-based one.
make_focused_input <- function() {
  dc <- make_dv_coefs()
  mt_est <- c(accuracy_rating = 0.05, switch_reasoning_answer = -0.7, m_index = 0.3, memory = 0.2,
              burstiness = 0.1, fluency_rating = 0.6, i_index = -0.4, switch_prompt_reasoning = -0.2,
              intra_reasoning_csw = 0.1, cmi = 0)
  hit <- dc$term == paste0("condition", MT)
  dc$estimate[hit] <- ifelse(grepl("_vif-dropped$", dc$analysis[hit]), mt_est[dc$dv[hit]], 99)
  oc <- make_orient_coefs()
  oc$p.value[oc$term == "memory_w"] <- 0.5
  paper_heatmap_narrative(paper_heatmap_data(dc, oc, scopes = "pooled"))
}

test_that("paper_heatmap_focused() keeps only behaviors that significantly predict accuracy", {
  n <- make_focused_input()
  f <- paper_heatmap_focused(n)
  expect_false(any(f$benefit_ns))
  expect_false("memory" %in% f$dv)
  expect_equal(nrow(f), sum(!n$benefit_ns))
  expect_setequal(as.character(unique(f$focus_label)), levels(f$focus_label))
})

test_that("paper_heatmap_focused() blocks rows by the direction that predicts accuracy, without arrows", {
  f <- paper_heatmap_focused(make_focused_input())
  expect_equal(levels(f$block), unname(PAPER_HEATMAP_DIRECTION_BLOCKS))
  expect_true(all(f$block[f$orient > 0] == PAPER_HEATMAP_DIRECTION_BLOCKS[["up"]]))
  expect_true(all(f$block[f$orient < 0] == PAPER_HEATMAP_DIRECTION_BLOCKS[["down"]]))
  expect_false(any(grepl("[↑↓]", levels(f$focus_label))))
  expect_equal(as.character(f$focus_label), unname(PAPER_HEATMAP_SHORT_ROW_LABELS[f$dv]))
})

test_that("paper_heatmap_focused() orders rows within each block by the MT effect (top = most beneficial)", {
  f <- paper_heatmap_focused(make_focused_input())
  mt <- f[f$condition == MT, ]
  for (b in levels(f$block)) {
    rows <- mt[mt$block == b, ]
    top_to_bottom <- as.character(rows$focus_label[order(-rows$fill_value)])
    shown <- rev(intersect(levels(f$focus_label), as.character(rows$focus_label)))
    expect_equal(shown, top_to_bottom)
  }
  # Up block above the down block: on ggplot's bottom -> top axis, down rows come first.
  lvl_block <- f$block[match(levels(f$focus_label), f$focus_label)]
  expect_equal(as.character(lvl_block), sort(as.character(lvl_block), decreasing = TRUE))
})

test_that("paper_heatmap_focused() renames and reorders the condition columns", {
  f <- paper_heatmap_focused(make_focused_input())
  # The six named columns first, then any others (Gemma variants) under paper_condition_short().
  expect_equal(levels(f$cond_focus)[1:6], unname(PAPER_HEATMAP_FOCUSED_CONDITIONS))
  others <- setdiff(levels(f$condition), names(PAPER_HEATMAP_FOCUSED_CONDITIONS))
  expect_equal(levels(f$cond_focus)[-(1:6)], paper_condition_short(others))
  expect_equal(unname(PAPER_HEATMAP_FOCUSED_CONDITIONS[1:2]),
               c("Open-domain machine translation to English", "Reasoning prompt translation into English"))
  expect_equal(unname(PAPER_HEATMAP_FOCUSED_CONDITIONS[3:6]),
               c("Native reasoning", "Synthetic CSW", "English reasoning", "Strategic CSW"))
  expect_true(all(as.character(f$cond_focus[f$condition == MT]) == PAPER_HEATMAP_FOCUSED_CONDITIONS[[MT]]))
})

test_that("paper_heatmap_focused() errors without an MT column to order rows by", {
  n <- make_focused_input()
  expect_error(paper_heatmap_focused(n[n$condition != MT, ]), "machine translation")
})

test_that("paper_heatmap_out_name() appends _focused only when asked", {
  expect_equal(paper_heatmap_out_name(scopes = "pooled", narrative = TRUE, estimates = TRUE, focused = TRUE),
               "heatmap-3panel-oriented_vif-dropped-en2xx_final_pooled_narrative_est_focused.pdf")
  expect_equal(paper_heatmap_out_name(), "heatmap-3panel-oriented_vif-dropped-en2xx_final.pdf")
})
