# Helper functions for notebooks/paper-forest-3panel.R -- the paper's three-panel forest
# figure (Pooled | Global MMLU | Global PIQA) of the behavior -> accuracy glmer fits. 
# Estimates/CIs are from the coefficient CSV. 
# Base R only (no packages needed to source); tested in tests/test-paper-forest-helpers.R.

# Rows shown
PAPER_TERM_LABELS <- c(
  "accuracy_w" = "Accuracy of code-switching",
  "switch_reasoning_answer" = "Switches language between end of reasoning and beginning of final answer",
  "m_index_w" = "M-Index",
  "memory_w" = "Memory",
  "burstiness_w" = "Burstiness",
  "fluency_w" = "Fluency of code-switching",
  "i_index_w" = "I-Index",
  "switch_prompt_reasoning" = "Switches language between end of prompt and beginning of reasoning",
  "intra_reasoning_csw" = "Code-switching occurs within reasoning section of model response",
  "matrix_langMatrix language English" = "Matrix language is English",
  "matrix_langMatrix language other" = "Matrix language is other"
)

PAPER_SCOPE_LABELS <- c("pooled" = "Pooled", "global-mmlu" = "Global MMLU", "global-piqa" = "Global PIQA")
PAPER_SCOPE_ORDER <- names(PAPER_SCOPE_LABELS)

LOG_ODDS_XLAB <- "Change in log odds of correct final answer"

# "Pooled (n = 80,532)" etc., from the fit summary's n_obs for that exact fit.
paper_panel_label <- function(scope, summary_df, mt_variant, analysis) {
  vapply(scope, function(s) {
    hit <- summary_df[summary_df$scope == s & summary_df$mt_variant == mt_variant &
                        summary_df$analysis == analysis, , drop = FALSE]
    if (nrow(hit) != 1) stop("Expected one fit-summary row for scope '", s, "' (", mt_variant, ", ", analysis, "), found ", nrow(hit))
    sprintf("%s (n = %s)", PAPER_SCOPE_LABELS[[s]], formatC(hit$n_obs[1], format = "d", big.mark = ","))
  }, character(1), USE.NAMES = FALSE)
}

# One row per (scope, shown term) with `label` (factor, levels bottom -> top ordered by
# the pooled estimate so every panel shares a row order) and `panel` (factor in
# PAPER_SCOPE_ORDER). Errors if any scope or shown term is missing -- unless
# allow_missing_terms = TRUE (e.g. the Gemma-teacher fit, where build_formula() drops a
# matrix_lang level that never occurs): then a missing term only warns and is left
# blank in that panel, and a term absent from pooled goes to the bottom of the axis.
# A missing scope is always an error.
paper_forest_data <- function(coefs_df, summary_df, mt_variant = "en2xx", analysis = "adjusted_vif-dropped",
                              allow_missing_terms = FALSE) {
  d <- coefs_df[coefs_df$mt_variant == mt_variant & coefs_df$analysis == analysis &
                  coefs_df$scope %in% PAPER_SCOPE_ORDER &
                  coefs_df$term %in% names(PAPER_TERM_LABELS), , drop = FALSE]
  if ("effect" %in% names(d)) d <- d[d$effect == "fixed", , drop = FALSE]
  for (s in PAPER_SCOPE_ORDER) {
    if (!any(d$scope == s)) stop("Scope '", s, "' has no shown terms in the selected fit (", mt_variant, ", ", analysis, ")")
    missing <- setdiff(names(PAPER_TERM_LABELS), d$term[d$scope == s])
    if (length(missing) == 0) next
    msg <- paste0("Scope '", s, "' is missing term(s): ", paste(missing, collapse = ", "))
    if (isTRUE(allow_missing_terms)) warning(msg, call. = FALSE) else stop(msg)
  }
  if (anyDuplicated(d[, c("scope", "term")])) stop("Duplicate (scope, term) rows in the selected fit")

  pooled <- d[d$scope == "pooled", ]
  not_pooled <- setdiff(intersect(names(PAPER_TERM_LABELS), d$term), pooled$term)
  term_levels <- c(not_pooled, pooled$term[order(pooled$estimate)])
  d$label <- factor(unname(PAPER_TERM_LABELS[d$term]), levels = unname(PAPER_TERM_LABELS[term_levels]))
  panel_levels <- paper_panel_label(PAPER_SCOPE_ORDER, summary_df, mt_variant, analysis)
  d$panel <- factor(panel_levels[match(d$scope, PAPER_SCOPE_ORDER)], levels = panel_levels)
  rownames(d) <- NULL
  d
}

# Default figure filename, e.g. "forest-3panel-adjusted_vif-dropped-en2xx_final.pdf".
paper_forest_out_name <- function(analysis, mt_variant, tag) {
  suffix <- if (nzchar(tag)) paste0("_", tag) else ""
  paste0("forest-3panel-", analysis, "-", mt_variant, suffix, ".pdf")
}

check_output_path <- function(path, force = FALSE) {
  if (file.exists(path) && !isTRUE(force)) stop("Output exists: ", path, " -- pass --force to overwrite")
  invisible(path)
}
