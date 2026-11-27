# Pure helpers behind notebooks/pooled-lmer-forest.R -- a standalone script that reads
# the tidy coefficient CSVs notebooks/pooled-lmer.R writes to results/pooled-lmer/ and
# renders any single fit as a forest plot, with no refitting. Factored out so they can
# be unit-tested (see tests/test-pooled-lmer-plot-helpers.R) without any of ggplot2's
# rendering, following the same split as notebooks/pooled-lmer-helpers.R.
#
# forest_plot() is the one exception to "no library() needed to source this file": its
# *body* calls ggplot2/stringr functions, but those are only evaluated when forest_plot()
# is actually invoked, so sourcing this file alone (as the tests do) still needs neither
# package installed on the search path -- only calling forest_plot() does.
#
# SCOPE_LABELS/DV_LABELS/DV_HEATMAP_ORDER/SIGN_FLIP_DVS/LOG_ODDS_XLAB/prettify_term()/
# mt_title_label()/forest_plot() are moved verbatim from notebooks/pooled-lmer.R (former
# lines 656-706), so both that script and notebooks/pooled-lmer-forest.R share one
# definition of the plot house style. CONDITION_LEVELS/MODEL_LEVELS/DATASET_LEVELS/
# CSW_DVS come from notebooks/pooled-lmer-helpers.R, sourced before this file by both
# scripts (and by the test file).

# --- Presentation constants (moved from pooled-lmer.R) ------------------------------

SCOPE_LABELS <- c("pooled" = "Pooled", "global-mmlu" = "Global MMLU", "global-piqa" = "Global PIQA")

DV_LABELS <- c(
  cmi = "Code-Mixing Index (CMI)", m_index = "Multilingual Index (M-Index)",
  i_index = "Integration Index (I-Index)", burstiness = "Burstiness", memory = "Memory",
  accuracy_rating = "Accuracy of code-switching", fluency_rating = "Fluency of code-switching",
  # --coding=boundary's extra DVs (BOUNDARY_CSW_DVS); binomial fits, so log-odds rows.
  switch_prompt_reasoning = "Switches language prompt -> reasoning",
  switch_reasoning_answer = "Switches language reasoning -> answer",
  intra_reasoning_csw = "Code-switches within reasoning",
  # --dv-models=matrix_english,matrix_other (MATRIX_LANG_DVS); binomial, each vs. "same".
  matrix_english = "Matrix language is English", matrix_other = "Matrix language is other"
)
# --coding=boundary row labels: the word-level metric DVs are fit only on
# intra_reasoning_csw == 1 rows (dv_fit_data(), pooled-lmer-helpers.R) and the ratings
# only exist on CSW rows, so those rows say so -- same wording as
# global-piqa-interventions-forest.R's boundary BEHAVIOR_TERM_LABELS (memory also needs
# >= 3 spans to be defined). The switch flags are fit on every row and keep their label.
DV_LABELS_BOUNDARY <- DV_LABELS
DV_LABELS_BOUNDARY[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")] <- paste(
  DV_LABELS[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")], "(within CSW)"
)
DV_LABELS_BOUNDARY[["memory"]] <- paste(DV_LABELS[["memory"]], "(within defined)")
# --coding=boundary row labels: the word-level metric DVs are fit only on
# intra_reasoning_csw == 1 rows (dv_fit_data(), pooled-lmer-helpers.R) and the ratings
# only exist on CSW rows, so those rows say so -- same wording as
# global-piqa-interventions-forest.R's boundary BEHAVIOR_TERM_LABELS (memory also needs
# >= 3 spans to be defined). The switch flags are fit on every row and keep their label.
DV_LABELS_BOUNDARY <- DV_LABELS
DV_LABELS_BOUNDARY[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")] <- paste(
  DV_LABELS[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")], "(within CSW)"
)
DV_LABELS_BOUNDARY[["memory"]] <- paste(DV_LABELS[["memory"]], "(within defined)")
# Row order ported from global-piqa-interventions-forest.R:442-454; the boundary DVs
# (only present under --coding=boundary) go last.
DV_HEATMAP_ORDER <- c("i_index", "fluency_rating", "memory", "burstiness", "cmi", "m_index", "accuracy_rating",
                      "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
                      "matrix_english", "matrix_other")
# Per the Rmd/per-benchmark convention: higher I-index and higher "fluency" are read
# as worse here, so their fill color (not their estimate) is sign-flipped.
SIGN_FLIP_DVS <- c("i_index", "fluency_rating")

LOG_ODDS_XLAB <- "Change in log odds of correct final answer"

# Facet label for the multi-panel SFT-intervention forest plot: the plain SCOPE_LABELS
# name, annotated with that scope's own fit's Nakagawa R2m (fixed effects only) / R2c
# (fixed + random), read from a pooled_lmer_fit_summary*.csv-shaped data frame. Falls
# back to the plain name when no matching row exists (e.g. a scope that was skipped) or
# R2 is NA (e.g. --skip-r2, or MuMIn not installed). Vectorized over `scope` so it can be
# applied directly to a coefficients data frame's `scope` column.
scope_label_with_r2 <- function(scope, summary_df, mt_variant = "(none)", analysis = "unadjusted") {
  vapply(scope, function(s) {
    base <- unname(SCOPE_LABELS[s])
    hit <- summary_df$scope == s & summary_df$mt_variant == mt_variant & summary_df$analysis == analysis
    row <- summary_df[hit, , drop = FALSE]
    if (nrow(row) == 0 || is.na(row$R2m[1]) || is.na(row$R2c[1])) return(base)
    sprintf("%s\nR2m=%.2f, R2c=%.2f", base, row$R2m[1], row$R2c[1])
  }, character(1), USE.NAMES = FALSE)
}

# Heatmap presentation constants (moved from pooled-lmer.R's inline heatmap block,
# formerly at lines 744-784; see heatmap_fill_values()/heatmap_plot() below).
HEATMAP_LOW <- "#E69F00"
HEATMAP_MID <- "white"
HEATMAP_HIGH <- "#0072B2"
HEATMAP_SCALES <- c("row", "global", "none")
HEATMAP_FACETS <- c("scope", "dv", "none")
HEATMAP_FILL_LABEL <- "Effect of SFT on code-switching (scaled)"

prettify_term <- function(term) {
  overrides <- c(
    "cmi" = "CMI", "m_index" = "M-Index", "i_index" = "I-Index",
    "memory" = "Memory", "burstiness" = "Burstiness",
    "accuracy_rating" = "Code-switching accuracy", "fluency_rating" = "Code-switching fluency",
    "train_exs" = "# Training examples\n(log-transformed)", "mt" = "MT quality",
    "datasetglobal-piqa" = "Dataset: Global PIQA\n(vs Global MMLU)",
    "matrix_langMatrix language English" = "Matrix language is English",
    "matrix_langMatrix language other" = "Matrix language is other",
    # --coding=boundary terms; same wording as global-piqa-interventions-forest.R.
    "cmi_w" = "CMI (within CSW)", "m_index_w" = "M-Index (within CSW)",
    "i_index_w" = "I-Index (within CSW)", "memory_w" = "Memory (within defined)",
    "burstiness_w" = "Burstiness (within CSW)",
    "accuracy_w" = "Code-switching accuracy (within CSW)",
    "fluency_w" = "Code-switching fluency (within CSW)",
    "switch_prompt_reasoning" = "Switch: prompt -> reasoning",
    "switch_reasoning_answer" = "Switch: reasoning -> answer",
    "intra_reasoning_csw" = "Any switch within reasoning",
    "rated_csw" = "Trace was rated", "empty_reasoning" = "Empty <think>"
  )
  vapply(term, function(t) {
    if (t %in% names(overrides)) return(unname(overrides[t]))
    if (startsWith(t, "condition")) return(sub("^condition", "", t))
    if (startsWith(t, "model")) return(paste0("Model: ", sub("^model", "", t)))
    t
  }, character(1))
}

# Plot-title phrasing for a --mt-variant value. "none" reads as "no MT term" rather
# than "mt: none", since there is no mt column in that fit at all (distinct from the
# unadjusted fits' "(none)" mt_variant, which means "not applicable").
mt_title_label <- function(mt_variant) {
  if (identical(mt_variant, "none")) "no MT term" else paste0("mt: ", mt_variant)
}

# subtitle is new (not in the pooled-lmer.R original) so notebooks/pooled-lmer-forest.R
# can label a single-fit plot with its formula/n -- existing call sites in pooled-lmer.R
# omit it and get the old behavior (labs(subtitle = NULL) draws nothing).
forest_plot <- function(tidy_df, title, xlab, subtitle = NULL) {
  ggplot2::ggplot(tidy_df, ggplot2::aes(x = estimate, y = reorder(term, estimate))) +
    ggplot2::geom_point(size = 3) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = conf.low, xmax = conf.high), width = 0.25, orientation = "y") +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", color = "red") +
    ggplot2::scale_y_discrete(labels = function(x) stringr::str_wrap(prettify_term(x), width = 30)) +
    ggplot2::facet_wrap(~ scope_label, ncol = length(unique(tidy_df$scope_label))) +
    ggplot2::labs(x = xlab, y = NULL, title = stringr::str_wrap(title, width = 70), subtitle = subtitle) +
    ggplot2::theme_minimal(base_size = 13) +
    ggplot2::theme(plot.title = ggplot2::element_text(size = 14))
}

# --- Term groups ---------------------------------------------------------------
# Replaces the inline `behavior_terms` vector formerly at pooled-lmer.R:736-738, derived
# from the constants in pooled-lmer-helpers.R instead of a hardcoded literal.

CSW_TERMS <- CSW_DVS
COVARIATE_TERMS <- c(
  "train_exs", "mt",
  paste0("dataset", DATASET_LEVELS[-1]),
  paste0("model", MODEL_LEVELS[-1])
)

# --coding=boundary term names (see BOUNDARY_PREDICTORS / recode_boundary() in
# pooled-lmer-helpers.R): the gated *_w slopes plus their 0/1 gating/switch flags.
# rated_csw is no longer a predictor (audit-only), but is kept here so coefficient CSVs
# from earlier boundary runs, which still fit it, keep plotting.
# rated_csw is no longer a predictor (audit-only), but is kept here so coefficient CSVs
# from earlier boundary runs, which still fit it, keep plotting.
BOUNDARY_TERMS <- c(
  "cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w", "fluency_w", "accuracy_w",
  "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
  "rated_csw", "empty_reasoning"
)

# Which heatmap DV row (BOUNDARY_CSW_DVS) a boundary-coded behavior->accuracy term
# orients: each gated slope maps to its raw metric -- the DV heatmap's word-level rows
# are themselves fit within intra_reasoning_csw == 1 rows, matching the *_w slope's
# gate -- and each switch flag is both a predictor and a DV under its own name.
# rated_csw/empty_reasoning have no DV row.
BOUNDARY_TERM_TO_DV <- c(
  cmi_w = "cmi", m_index_w = "m_index", i_index_w = "i_index", burstiness_w = "burstiness",
  memory_w = "memory", fluency_w = "fluency_rating", accuracy_w = "accuracy_rating",
  switch_prompt_reasoning = "switch_prompt_reasoning",
  switch_reasoning_answer = "switch_reasoning_answer",
  intra_reasoning_csw = "intra_reasoning_csw"
)

# "boundary" if a coefficients data frame (glmer- or CSW-DV-shaped) has any
# --coding=boundary term or DV name, else "dropna". A boundary DV CSV restricted (via
# pooled-lmer.R --dv) to the seven CSW_DVS has no such marker and reads as "dropna".
coefs_coding <- function(coefs_df) {
  markers <- names(BOUNDARY_TERM_TO_DV)
  hit <- any(coefs_df$term %in% markers) || ("dv" %in% names(coefs_df) && any(coefs_df$dv %in% markers))
  if (hit) "boundary" else "dropna"
}

# heatmap_row_factor()'s `labels` for a CSV of the given coefs_coding().
heatmap_dv_labels <- function(coding) if (identical(coding, "boundary")) DV_LABELS_BOUNDARY else DV_LABELS

# Which heatmap DV row (BOUNDARY_CSW_DVS) a boundary-coded behavior->accuracy term
# orients: each gated slope maps to its raw metric -- the DV heatmap's word-level rows
# are themselves fit within intra_reasoning_csw == 1 rows, matching the *_w slope's
# gate -- and each switch flag is both a predictor and a DV under its own name.
# rated_csw/empty_reasoning have no DV row.
BOUNDARY_TERM_TO_DV <- c(
  cmi_w = "cmi", m_index_w = "m_index", i_index_w = "i_index", burstiness_w = "burstiness",
  memory_w = "memory", fluency_w = "fluency_rating", accuracy_w = "accuracy_rating",
  switch_prompt_reasoning = "switch_prompt_reasoning",
  switch_reasoning_answer = "switch_reasoning_answer",
  intra_reasoning_csw = "intra_reasoning_csw"
)

# Which heatmap DV row (MATRIX_LANG_DVS) each accuracy-model matrix_lang contrast
# orients: both are "vs. same", exactly like the DVs themselves (derive_matrix_dvs()).
# Kept out of BOUNDARY_TERM_TO_DV so coefs_coding() doesn't read a dropna fit with
# --include-matrix-lang as boundary-coded.
MATRIX_TERM_TO_DV <- c(
  "matrix_langMatrix language English" = "matrix_english",
  "matrix_langMatrix language other" = "matrix_other"
)

# "boundary" if a coefficients data frame (glmer- or CSW-DV-shaped) has any
# --coding=boundary term or DV name, else "dropna". A boundary DV CSV restricted (via
# pooled-lmer.R --dv) to the seven CSW_DVS has no such marker and reads as "dropna".
coefs_coding <- function(coefs_df) {
  markers <- names(BOUNDARY_TERM_TO_DV)
  hit <- any(coefs_df$term %in% markers) || ("dv" %in% names(coefs_df) && any(coefs_df$dv %in% markers))
  if (hit) "boundary" else "dropna"
}

# heatmap_row_factor()'s `labels` for a CSV of the given coefs_coding().
heatmap_dv_labels <- function(coding) if (identical(coding, "boundary")) DV_LABELS_BOUNDARY else DV_LABELS

# Includes BOUNDARY_TERMS unconditionally: a --coding=dropna coefs_df simply has none
# of those term names present, so filter_terms()'s `term %in% BEHAVIOR_TERMS` still
# only ever matches terms that actually exist in whichever coding produced it.
BEHAVIOR_TERMS <- c(CSW_TERMS, COVARIATE_TERMS, BOUNDARY_TERMS)

# --- Selection / filtering helpers (new) ---------------------------------------

# One row per distinct fit present in a coefficient data frame (glmer or CSW-DV shaped);
# `dv` is included only when the input has that column. Used by --list.
available_fits <- function(coefs_df) {
  key_cols <- intersect(c("scope", "mt_variant", "analysis", "dv"), names(coefs_df))
  unique(coefs_df[, key_cols, drop = FALSE])
}

# Rows matching one fit exactly. Errors with a same-scope menu if there's no match, so a
# typo'd --mt-variant/--analysis doesn't just silently plot nothing.
select_fit <- function(coefs_df, scope, mt_variant, analysis) {
  hit <- coefs_df$scope == scope & coefs_df$mt_variant == mt_variant & coefs_df$analysis == analysis
  sel <- coefs_df[hit, , drop = FALSE]
  if (nrow(sel) == 0) {
    same_scope <- available_fits(coefs_df[coefs_df$scope == scope, , drop = FALSE])
    avail_str <- if (nrow(same_scope) == 0) {
      sprintf("no fits at all for scope='%s'", scope)
    } else {
      paste(apply(same_scope, 1, function(r) paste(names(same_scope), r, sep = "=", collapse = ", ")), collapse = "; ")
    }
    stop(sprintf(
      "No fit found for scope='%s', mt_variant='%s', analysis='%s'. Available for scope='%s': %s",
      scope, mt_variant, analysis, scope, avail_str
    ))
  }
  sel
}

# --terms keyword/regex filter. "all" keeps everything; "condition"/"behavior"/"csw" are
# named groups; anything else is used as a regex against `term`.
filter_terms <- function(df, terms_spec) {
  if (identical(terms_spec, "all")) return(df)
  if (identical(terms_spec, "condition")) return(df[grepl("^condition", df$term), , drop = FALSE])
  if (identical(terms_spec, "behavior")) return(df[df$term %in% BEHAVIOR_TERMS, , drop = FALSE])
  if (identical(terms_spec, "csw")) return(df[df$term %in% CSW_TERMS, , drop = FALSE])
  df[grepl(terms_spec, df$term), , drop = FALSE]
}

# Exponentiates estimate + both CI bounds, for --exp (odds ratios instead of log-odds).
# Only meaningful for the binomial correctness fits -- resolve_selection() refuses --exp
# on a `dv:` (gaussian) analysis before this would ever be called on one.
to_odds_ratio <- function(df) {
  df$estimate <- exp(df$estimate)
  df$conf.low <- exp(df$conf.low)
  df$conf.high <- exp(df$conf.high)
  df
}

# --- CLI parsing (new; separate from pooled-lmer-helpers.R's parse_args()) -----------
# Not a reuse of parse_args(): that function stop()s on any bare flag it doesn't
# recognize, comma-splits list-valued keys this script doesn't have, and unconditionally
# dereferences out$train_exs -- widening it for --scope/--exp/--list would touch code
# tests/test-pooled-lmer-helpers.R already pins down. This is its own ~25-line parser
# using the same --key=value / -"-"->"_" / bare-flag conventions.

FOREST_DEFAULT_ARGS <- list(
  scope = "pooled",
  mt_variant = "en2xx",
  analysis = "adjusted",
  dv = NULL,
  terms = "all",
  exp = FALSE,
  list = FALSE,
  tag = NULL,
  in_path = NULL,
  out_path = NULL,
  width = NULL,
  height = NULL
)

# `list_valued` (new) comma-splits the named keys instead of storing the raw string --
# used by notebooks/pooled-lmer-heatmap.R's --sign-flip/--scopes, which this script's own
# flags have no need for (FOREST_DEFAULT_ARGS has none, so its behavior is unchanged).
# `bare_flags` (new) generalizes the old hardcoded "--exp"/"--list" equality checks so a
# caller with a different defaults list (e.g. HEATMAP_DEFAULT_ARGS's --include-vif-dropped)
# can register its own toggle flags; a bare flag not present in `defaults` errors instead
# of silently creating a new field, same as an unrecognized --key=value flag.
parse_forest_args <- function(argv, defaults = FOREST_DEFAULT_ARGS, list_valued = character(0),
                              bare_flags = c("exp", "list")) {
  out <- defaults
  for (a in argv) {
    is_bare_shaped <- grepl("^--[a-zA-Z0-9-]+$", a)
    bare_key <- if (is_bare_shaped) gsub("-", "_", sub("^--", "", a)) else NA_character_
    if (!is.na(bare_key) && bare_key %in% bare_flags) {
      if (!bare_key %in% names(defaults)) stop("Unknown flag: --", gsub("_", "-", bare_key))
      out[[bare_key]] <- TRUE
      next
    }
    if (!grepl("^--[a-zA-Z0-9-]+=", a)) {
      if (!is.na(bare_key)) stop("Unknown flag: --", gsub("_", "-", bare_key))
      stop("Unrecognized argument (expected --key=value or a known flag): ", a)
    }
    kv <- sub("^--", "", a)
    key <- gsub("-", "_", sub("=.*", "", kv))
    val <- sub("^[^=]*=", "", kv)
    key <- switch(key, "in" = "in_path", "out" = "out_path", key)
    if (!key %in% names(defaults)) {
      stop("Unknown flag: --", gsub("_", "-", key))
    }
    out[[key]] <- if (key %in% list_valued) strsplit(val, ",", fixed = TRUE)[[1]] else val
  }
  if (!is.null(out$width)) out$width <- as.numeric(out$width)
  if (!is.null(out$height)) out$height <- as.numeric(out$height)
  out
}

# --- Selection resolution (new) -------------------------------------------------
# Normalizes a parsed args list into the (scope, mt_variant, analysis, dv, uses_dv_csv)
# actually used to pick rows out of a coefficient data frame.
resolve_selection <- function(args) {
  analysis <- args$analysis
  dv <- args$dv
  mt_variant <- args$mt_variant

  if (!is.null(dv) && nzchar(dv)) {
    analysis <- paste0("dv:", dv)
  }

  uses_dv_csv <- startsWith(analysis, "dv:")

  if (identical(analysis, "unadjusted")) {
    if (!identical(mt_variant, "(none)") && !identical(mt_variant, FOREST_DEFAULT_ARGS$mt_variant)) {
      warning("analysis='unadjusted' has no mt_variant of its own; using '(none)' instead of '", mt_variant, "'.")
    }
    mt_variant <- "(none)"
  }

  if (isTRUE(args$exp) && uses_dv_csv) {
    stop("--exp (odds ratios) is only meaningful for the binomial correctness fits, ",
         "not a CSW-metric-as-DV analysis ('", analysis, "'), which is a gaussian fit.")
  }

  list(scope = args$scope, mt_variant = mt_variant, analysis = analysis, dv = dv, uses_dv_csv = uses_dv_csv)
}

# --- Plot geometry / output naming (new) ----------------------------------------

# "all terms" can be up to 18 rows, where the fixed height = 5 used elsewhere in
# pooled-lmer.R's figures is unreadably cramped; scale height with term count instead.
forest_geometry <- function(n_terms) {
  list(width = 8, height = max(4, 0.45 * n_terms + 1.5))
}

# e.g. forest-pooled-adjusted_vif-dropped-en2xx.pdf. The "forest-" prefix keeps these
# clear of the existing condition-forest-*/behavior-forest-*/dv-heatmap-* names in
# figures/pooled-lmer/. Every part is filesystem-sanitized: "dv:cmi" -> "dv-cmi" and the
# literal "(none)" mt_variant -> "none" (":" and "()" are otherwise valid in an R string
# but awkward or unsafe as bare filename characters on some tools/filesystems).
sanitize_filename_part <- function(x) gsub("[:()]", "", gsub(":", "-", x, fixed = TRUE))

fit_output_basename <- function(sel, terms_spec = "all", exp = FALSE, tag = NULL) {
  parts <- c("forest", sel$scope, sel$analysis, sel$mt_variant)
  if (!identical(terms_spec, "all")) parts <- c(parts, paste0("terms-", terms_spec))
  if (isTRUE(exp)) parts <- c(parts, "exp")
  name <- sanitize_filename_part(paste(parts, collapse = "-"))
  if (!is.null(tag) && nzchar(tag)) name <- paste0(name, "_", tag)
  paste0(name, ".pdf")
}

fit_title <- function(sel) {
  scope_label <- unname(SCOPE_LABELS[sel$scope])
  if (isTRUE(sel$uses_dv_csv)) {
    dv_label <- unname(DV_LABELS[sel$dv])
    paste0(scope_label, ": effect of training intervention on ", dv_label, " (", mt_title_label(sel$mt_variant), ")")
  } else {
    paste0(scope_label, ": fixed effects on accuracy, ", sel$analysis, " (", mt_title_label(sel$mt_variant), ")")
  }
}

fit_xlab <- function(sel, exp = FALSE) {
  if (isTRUE(sel$uses_dv_csv)) {
    return(paste0("Change in ", unname(DV_LABELS[sel$dv]), " vs. base reasoning model"))
  }
  if (isTRUE(exp)) "Odds ratio for correct final answer" else LOG_ODDS_XLAB
}

# --- Heatmap: pure helpers behind notebooks/pooled-lmer-heatmap.R and the "condition x
# outcome" figure pooled-lmer.R itself draws (formerly a single ~40-line inline block at
# that script's end). Extracted so both cannot drift apart, and so the arithmetic is
# unit-testable without dplyr/ggplot2. Base R only (no group_by/mutate/ungroup) --------

# One row per (scope, dv) giving the sign of that behavior's effect on accuracy, read from
# a pooled_glmer_coefs*.csv-shaped data frame (e.g.
# results/pooled-lmer/pooled_glmer_coefs_behavior_effect_on_accuracy_4_weekly_slideshow.csv)
# -- the same coefficients notebooks/pooled-lmer.R's behavior-forest-adjusted-*.pdf draws.
# Used by heatmap_fill_values(orient=) to color the intervention x behavior heatmap by
# "did this intervention move the behavior toward higher accuracy on THIS dataset", instead
# of the static, facet-invariant SIGN_FLIP_DVS list. Base R only, no ggplot2/dplyr needed.
#
# `analysis` defaults to "adjusted" (not "adjusted_vif-dropped": that refit drops a
# different behavior per scope, so it can't orient every row). `benefit_ns` is TRUE where
# the behavior->accuracy effect is not significant at `alpha` (per-row fallback to the
# conf.low/conf.high-straddles-zero rule when p.value is NA), so callers can flag an
# orientation that rests on an unsupported sign (see orientation_sig_labels()).
#
# A --coding=boundary fit's terms (cmi_w, fluency_w, switch flags, ...) are mapped onto
# their heatmap DV row via BOUNDARY_TERM_TO_DV; a dropna fit's raw terms map to
# themselves. Errors if two terms would orient the same (scope, dv), rather than
# silently coloring by whichever came first.
#
# A --coding=boundary fit's terms (cmi_w, fluency_w, switch flags, ...) are mapped onto
# their heatmap DV row via BOUNDARY_TERM_TO_DV; a dropna fit's raw terms map to
# themselves. Errors if two terms would orient the same (scope, dv), rather than
# silently coloring by whichever came first.
behavior_orientation <- function(behavior_coefs_df, mt_variant = "en2xx", analysis = "adjusted",
                                 behaviors = c(c(CSW_TERMS, names(BOUNDARY_TERM_TO_DV)), names(BOUNDARY_TERM_TO_DV), names(MATRIX_TERM_TO_DV)),
                                 alpha = 0.05) {
  hit <- behavior_coefs_df$mt_variant == mt_variant &
    behavior_coefs_df$analysis == analysis &
    behavior_coefs_df$term %in% behaviors
  sel <- behavior_coefs_df[hit, , drop = FALSE]
  dv <- ifelse(sel$term %in% names(BOUNDARY_TERM_TO_DV), BOUNDARY_TERM_TO_DV[sel$term], sel$term)
  dup <- duplicated(paste(sel$scope, dv, sep = "\r"))
  if (any(dup)) {
    stop("behavior_orientation: more than one term orients (scope, dv) ",
         paste(unique(paste0("(", sel$scope[dup], ", ", dv[dup], ")")), collapse = ", "))
  }
  term_to_dv <- c(BOUNDARY_TERM_TO_DV, MATRIX_TERM_TO_DV)
  dv <- ifelse(sel$term %in% names(term_to_dv), term_to_dv[sel$term], sel$term)
  dup <- duplicated(paste(sel$scope, dv, sep = "\r"))
  if (any(dup)) {
    stop("behavior_orientation: more than one term orients (scope, dv) ",
         paste(unique(paste0("(", sel$scope[dup], ", ", dv[dup], ")")), collapse = ", "))
  }
  p <- sel$p.value
  ci_ns <- if (all(c("conf.low", "conf.high") %in% names(sel))) {
    sel$conf.low * sel$conf.high <= 0
  } else {
    rep(NA, nrow(sel))
  }
  benefit_ns <- ifelse(!is.na(p), p >= alpha, ci_ns)
  data.frame(
    scope = sel$scope,
    dv = unname(dv),
    orient =ifelse(sel$estimate < 0, -1, 1),
    benefit_est = sel$estimate,
    benefit_ns = benefit_ns,
    stringsAsFactors = FALSE
  )
}

sig_stars <- function(p) {
  out <- character(length(p))
  ok <- !is.na(p)
  out[ok & p < 0.001] <- "***"
  out[ok & p >= 0.001 & p < 0.01] <- "**"
  out[ok & p >= 0.01 & p < 0.05] <- "*"
  out
}

# Adds estimate_for_color (sign-flipped for rows in `sign_flip`), fill_value (scaled per
# `scale`), and sig (from sig_stars()) to `df`, preserving every existing column and row
# order. scale="row": divide by the max |estimate| within each row_col group (today's
# behavior, pooled-lmer.R's former lines 751-755). "global": one divisor across every row.
# "none": fill_value == estimate_for_color. An all-NA group's fill_value is NA (not
# NaN/-Inf), with no warning, unlike a bare max(..., na.rm = TRUE) on an empty vector.
heatmap_fill_values <- function(df, value_col = "estimate", row_col = "dv", p_col = "p.value",
                                scale = "row", sign_flip = SIGN_FLIP_DVS,
                                orient = NULL, scope_col = "scope") {
  values <- df[[value_col]]
  df$sig <- sig_stars(df[[p_col]])

  if (!is.null(orient)) {
    # orient is a behavior_orientation()-shaped data frame: one row per (scope, dv) with
    # `orient` (+1/-1) and `benefit_ns`. Matched by key rather than dplyr::left_join, to
    # keep row order and the base-R-only property this function already had. A (scope, dv)
    # absent from `orient` gets orient=1 (no-op) and benefit_ns=NA, plus one warning naming
    # every such pair, rather than silently mis-coloring it.
    key_df <- paste(df[[scope_col]], df[[row_col]], sep = "")
    key_orient <- paste(orient[[scope_col]], orient$dv, sep = "")
    idx <- match(key_df, key_orient)
    unmatched <- is.na(idx)
    if (any(unmatched)) {
      warning("heatmap_fill_values: no orientation entry for ", sum(unmatched), " row(s): ",
              paste(unique(key_df[unmatched]), collapse = ", "))
    }
    df$orient <- ifelse(unmatched, 1, orient$orient[idx])
    df$benefit_ns <- ifelse(unmatched, NA, orient$benefit_ns[idx])
    df$estimate_for_color <- df$orient * values
  } else {
    df$estimate_for_color <- ifelse(df[[row_col]] %in% sign_flip, -values, values)
  }

  safe_max_abs <- function(x) {
    x <- abs(x[!is.na(x)])
    if (length(x) == 0) NA_real_ else max(x)
  }
  denom <- switch(
    scale,
    row = ave(values, df[[row_col]], FUN = safe_max_abs),
    global = rep(safe_max_abs(values), length(values)),
    none = rep(1, length(values)),
    stop("heatmap_fill_values: unknown scale '", scale, "'")
  )
  df$fill_value <- df$estimate_for_color / denom
  df
}

# Row order/labels for the heatmap's y-axis: DV_HEATMAP_ORDER's subset present in
# `dv_values`, wrapped via DV_LABELS (pooled-lmer.R's former lines 756-757); any DV absent
# from DV_HEATMAP_ORDER/DV_LABELS is appended at the end under its own raw name rather
# than producing an NA level.
heatmap_row_factor <- function(dv_values, order = DV_HEATMAP_ORDER, labels = DV_LABELS, wrap = 20) {
  present_values <- unique(dv_values)
  present <- order[order %in% present_values]
  extra <- setdiff(present_values, present)
  levels_raw <- c(present, extra)
  level_labels <- c(stringr::str_wrap(unname(labels[present]), width = wrap), extra)
  factor(dv_values, levels = levels_raw, labels = level_labels)
}

# Appends `mark` to a sig_stars() string wherever benefit_ns is TRUE, so an oriented
# heatmap can flag "this cell's color direction rests on a non-significant
# behavior->accuracy effect for this dataset" per-cell -- heatmap_plot() facets share one
# y axis (facet_wrap(nrow = 1)), so this can't be conveyed by varying the row label
# per facet instead. NA benefit_ns (e.g. an unmatched scope x behavior pair) is left
# unmarked, distinct from a confirmed non-significant one.
orientation_sig_labels <- function(sig, benefit_ns, mark = "†") {
  ifelse(!is.na(benefit_ns) & benefit_ns, paste0(sig, mark), sig)
}

.SIGN_FLIP_LABELS <- c(
  i_index = "I-index", fluency_rating = "fluency", accuracy_rating = "accuracy",
  cmi = "CMI", m_index = "M-index", memory = "memory", burstiness = "burstiness",
  switch_prompt_reasoning = "prompt->reasoning switching", switch_reasoning_answer = "reasoning->answer switching",
  intra_reasoning_csw = "within-reasoning code-switching"
)

.human_join <- function(x) {
  if (length(x) <= 1) return(paste(x, collapse = ""))
  if (length(x) == 2) return(paste(x, collapse = " and "))
  paste0(paste(x[-length(x)], collapse = ", "), ", and ", x[length(x)])
}

# orient_info (NULL by default, so every existing call is unaffected): a
# list(analysis=, mt_variant=, alpha=) naming the behavior->accuracy fit used by
# heatmap_fill_values(orient=). When supplied, replaces the static sign_flip clause with
# one describing the per-dataset orientation and the dagger legend added by
# orientation_sig_labels().
heatmap_caption <- function(scale = "row", sign_flip = SIGN_FLIP_DVS, orient_info = NULL) {
  scale_clause <- switch(
    scale,
    row = "Color scaled within each outcome",
    global = "Color scaled across all outcomes",
    none = "Raw estimates (unscaled)",
    stop("heatmap_caption: unknown scale '", scale, "'")
  )
  if (!is.null(orient_info)) {
    orient_clause <- paste0(
      "; each behavior is oriented per dataset so blue = the intervention moved it in the ",
      "direction predicting higher accuracy (orientation: behavior→accuracy glmer, ",
      orient_info$analysis, ", mt: ", orient_info$mt_variant, "). † = that behavior's ",
      "effect on accuracy is n.s. (p≥", orient_info$alpha, ") for this dataset"
    )
    return(paste0(scale_clause, orient_clause, ". * p<.05, ** p<.01, *** p<.001"))
  }
  labels <- unname(ifelse(sign_flip %in% names(.SIGN_FLIP_LABELS), .SIGN_FLIP_LABELS[sign_flip], sign_flip))
  sign_clause <- if (length(sign_flip) > 0) {
    paste0("; ", .human_join(labels), " are sign-flipped (higher = worse)")
  } else ""
  paste0(scale_clause, sign_clause, ". * p<.05, ** p<.01, *** p<.001")
}

heatmap_fill_limits <- function(scale) if (scale %in% c("row", "global")) c(-1, 1) else NULL

# Replaces the fixed `width = 5 * n_facets + 4, height = 6` ggsave() call formerly at
# pooled-lmer.R:783: height now grows past 6 once there are more rows than the 7 CSW
# metrics that call produced (so a --rows selection with many more rows still fits), but
# never below 6.
heatmap_geometry <- function(n_facets, n_rows = 7) {
  baseline_rows <- 7
  height <- 6 + 0.6 * max(0, n_rows - baseline_rows)
  list(width = 5 * n_facets + 4, height = max(6, height))
}

heatmap_output_basename <- function(args) {
  parts <- c("heatmap", args$mt_variant)
  if (!is.null(args$rows) && !identical(args$rows, "dv")) parts <- c(parts, paste0("rows-", args$rows))
  if (!is.null(args$cols) && !identical(args$cols, "condition")) parts <- c(parts, paste0("cols-", args$cols))
  if (!is.null(args$scale) && !identical(args$scale, "row")) parts <- c(parts, args$scale)
  if (!is.null(args$orient_by) && nzchar(args$orient_by) && !identical(args$orient_by, "none")) {
    parts <- c(parts, "oriented")
  }
  name <- sanitize_filename_part(paste(parts, collapse = "-"))
  if (!is.null(args$tag) && nzchar(args$tag)) name <- paste0(name, "_", args$tag)
  paste0(name, ".pdf")
}

# heatmap_plot() mirrors forest_plot(): its body calls ggplot2/stringr/scales, but those
# are only evaluated when the function is actually invoked, so sourcing this file needs
# none of them on the search path. Verbatim-equivalent to pooled-lmer.R's former inline
# ggplot at lines 759-780.
heatmap_plot <- function(heat_df, title, caption = heatmap_caption(), fill_label = HEATMAP_FILL_LABEL,
                         x_col = "condition", y_col = "dv", fill_col = "fill_value",
                         label_col = "sig", facet_col = "scope_label", limits = c(-1, 1),
                         subtitle = NULL) {
  p <- ggplot2::ggplot(heat_df, ggplot2::aes(x = .data[[x_col]], y = .data[[y_col]], fill = .data[[fill_col]])) +
    ggplot2::geom_tile(color = "gray50") +
    ggplot2::geom_text(ggplot2::aes(label = .data[[label_col]]), color = "black", size = 6) +
    ggplot2::scale_fill_gradient2(
      low = HEATMAP_LOW, mid = HEATMAP_MID, high = HEATMAP_HIGH,
      midpoint = 0, limits = limits, oob = scales::squish
    ) +
    ggplot2::scale_x_discrete(labels = function(x) stringr::str_wrap(x, width = 20)) +
    ggplot2::labs(
      x = NULL, y = NULL, title = title, subtitle = subtitle, caption = caption,
      fill = stringr::str_wrap(fill_label, width = 20)
    ) +
    ggplot2::theme_minimal(base_size = 13) +
    ggplot2::theme(
      axis.text.x = ggplot2::element_text(angle = 45, hjust = 1),
      panel.grid = ggplot2::element_blank(),
      panel.border = ggplot2::element_blank()
    ) +
    ggplot2::guides(fill = ggplot2::guide_colorbar(barwidth = 1, barheight = 8, title.position = "top", title.hjust = 0.5))
  if (!is.null(facet_col)) {
    p <- p + ggplot2::facet_wrap(stats::as.formula(paste("~", facet_col)), nrow = 1)
  }
  p
}

# --- notebooks/pooled-lmer-heatmap.R: its own CLI + selection helpers, mirroring
# FOREST_DEFAULT_ARGS/parse_forest_args()/select_fit() above -----------------------------

HEATMAP_DEFAULT_ARGS <- list(
  rows = "dv", cols = "condition", facet = "scope", scale = "row",
  sign_flip = SIGN_FLIP_DVS, mt_variant = "en2xx", scopes = NULL,
  include_vif_dropped = FALSE, list = FALSE,
  tag = NULL, in_path = NULL, out_path = NULL, width = NULL, height = NULL,
  # Off by default: --orient-by="none" keeps every existing invocation byte-identical.
  # "auto" resolves (in notebooks/pooled-lmer-heatmap.R) to
  # ORIENT_AUTO_COEFS_NAME; any other value is used as a literal coefficients-CSV path.
  orient_by = "none", orient_analysis = "adjusted", orient_alpha = 0.05, orient_mt_variant = NULL
)

parse_heatmap_args <- function(argv, defaults = HEATMAP_DEFAULT_ARGS) {
  out <- parse_forest_args(argv, defaults, list_valued = c("sign_flip", "scopes"),
                           bare_flags = c("list", "include_vif_dropped"))
  if (identical(out$sign_flip, "none")) out$sign_flip <- character(0)
  if (!out$scale %in% HEATMAP_SCALES) {
    stop("--scale must be one of ", paste(HEATMAP_SCALES, collapse = "/"), ", got: ", out$scale)
  }
  if (!out$facet %in% HEATMAP_FACETS) {
    stop("--facet must be one of ", paste(HEATMAP_FACETS, collapse = "/"), ", got: ", out$facet)
  }
  if (!is.null(out$orient_alpha)) out$orient_alpha <- as.numeric(out$orient_alpha)
  out
}

# The coefficients CSV --orient-by="auto" resolves to: the behavior->accuracy fit
# behind behavior-forest-adjusted-en2xx_behavior_effect_on_accuracy_4_weekly_slideshow.pdf.
ORIENT_AUTO_COEFS_NAME <- "pooled_glmer_coefs_behavior_effect_on_accuracy_4_weekly_slideshow.csv"

# Resolves --orient-by into an actual coefficients-CSV path, or NULL to disable
# orientation entirely (NULL/""/"none", the default). "auto" resolves to
# ORIENT_AUTO_COEFS_NAME under `results_dir`; anything else is used verbatim as a path.
resolve_orient_by_path <- function(orient_by, results_dir) {
  if (is.null(orient_by) || !nzchar(orient_by) || identical(orient_by, "none")) return(NULL)
  if (identical(orient_by, "auto")) return(file.path(results_dir, ORIENT_AUTO_COEFS_NAME))
  orient_by
}

# Derives the companion pooled_lmer_fit_summary*.csv path for a pooled_glmer_coefs*.csv
# path (same directory, same --tag suffix), so the oriented heatmap can show the exact
# regression formula behind its orientation as a subtitle -- the same "<formula>
# (n = <n_obs>)" format notebooks/pooled-lmer-forest.R already uses. Pure string
# substitution; errors loudly on a path that doesn't look like a pooled_glmer_coefs*.csv,
# rather than silently resolving to a file that will never exist.
orientation_fit_summary_path <- function(orient_coefs_path) {
  base <- basename(orient_coefs_path)
  if (!grepl("^pooled_glmer_coefs", base)) {
    stop("orientation_fit_summary_path: expected a pooled_glmer_coefs*.csv path, got: ", orient_coefs_path)
  }
  file.path(dirname(orient_coefs_path), sub("^pooled_glmer_coefs", "pooled_lmer_fit_summary", base))
}

# The "[dependent variable] ~ [predictors]" regression formula (+ n) behind the
# orientation fit, read from a pooled_lmer_fit_summary*.csv-shaped data frame and
# formatted exactly like pooled-lmer-forest.R's own subtitle. `scope` defaults to
# "pooled" (the full adjusted model spanning both datasets, i.e. every predictor this
# feature can orient on); returns NULL (no subtitle drawn) if no row matches.
orientation_formula_subtitle <- function(fit_summary_df, mt_variant, analysis, scope = "pooled", wrap = 90) {
  hit <- fit_summary_df$scope == scope & fit_summary_df$mt_variant == mt_variant & fit_summary_df$analysis == analysis
  row <- fit_summary_df[hit, , drop = FALSE]
  if (nrow(row) == 0) return(NULL)
  stringr::str_wrap(paste0(row$formula[1], "  (n = ", row$n_obs[1], ")"), width = wrap)
}

# Rows matching one mt_variant (excluding _vif-dropped analyses unless requested), further
# narrowed to terms matching `cols` (a regex over `term`, e.g. "condition"). Errors with a
# same-data menu of available mt_variants if nothing matches, mirroring select_fit().
resolve_heatmap_selection <- function(coefs_df, args) {
  df <- coefs_df
  if (!isTRUE(args$include_vif_dropped)) {
    df <- df[!grepl("_vif-dropped$", df$analysis), , drop = FALSE]
  }
  sel <- df[df$mt_variant == args$mt_variant, , drop = FALSE]
  if (nrow(sel) == 0) {
    avail <- unique(df$mt_variant)
    avail_str <- if (length(avail) == 0) "no fits at all" else paste(avail, collapse = ", ")
    stop(sprintf("No rows found for mt_variant='%s'. Available: %s", args$mt_variant, avail_str))
  }
  if (!is.null(args$cols) && nzchar(args$cols) && "term" %in% names(sel)) {
    sel <- sel[grepl(args$cols, sel$term), , drop = FALSE]
  }
  list(df = sel, scopes = unique(sel$scope), rows = args$rows, cols = args$cols,
       facet = args$facet, scale = args$scale, sign_flip = args$sign_flip)
}

# --- Taxonomy heatmap (paper Figure 2, left panel; notebooks/taxonomy-lmer-recoded.R) ---
#
# Per-language descriptive summary of the boundary-coded taxonomy data. Replaces the old
# lme-model-final-final.Rmd heatmap, which drew one geom_tile per trace (so each cell
# showed the last trace drawn, not a mean). Word-level metrics and ratings are averaged
# over code-switched traces only (intra_reasoning_csw == 1, the same gate as the *_w
# slopes); switch flags and matrix-language shares are proportions over all traces.
# `scaled` is min-max within each measure across languages (0.5 when constant).
TAXONOMY_CSW_MEAN_MEASURES <- c("cmi", "m_index", "i_index", "burstiness", "memory",
                                "fluency_rating", "accuracy_rating")
TAXONOMY_SHARE_MEASURES <- c("intra_reasoning_csw", "switch_prompt_reasoning", "switch_reasoning_answer",
                             "matrix_same", "matrix_english", "matrix_other")
TAXONOMY_HEATMAP_MEASURES <- c(TAXONOMY_SHARE_MEASURES, TAXONOMY_CSW_MEAN_MEASURES)
TAXONOMY_HEATMAP_LABELS <- c(
  intra_reasoning_csw = "Code-switches within reasoning (share)",
  switch_prompt_reasoning = "Switches prompt -> reasoning (share)",
  switch_reasoning_answer = "Switches reasoning -> answer (share)",
  matrix_same = "Matrix language same as prompt (share)",
  matrix_english = "Matrix language English (share)",
  matrix_other = "Matrix language other (share)",
  cmi = "CMI (within CSW)", m_index = "M-Index (within CSW)", i_index = "I-Index (within CSW)",
  burstiness = "Burstiness (within CSW)", memory = "Memory (within CSW)",
  fluency_rating = "Code-switching fluency (within CSW)",
  accuracy_rating = "Code-switching accuracy (within CSW)"
)

taxonomy_heatmap_summary <- function(df) {
  ml <- as.character(df$matrix_lang)
  df$matrix_same <- as.numeric(ml == "Matrix language same")
  df$matrix_english <- as.numeric(ml == "Matrix language English")
  df$matrix_other <- as.numeric(ml == "Matrix language other")
  langs <- sort(unique(as.character(df$language)))
  rows <- list()
  for (m in TAXONOMY_HEATMAP_MEASURES) {
    vals <- vapply(langs, function(l) {
      sub <- df[as.character(df$language) == l, , drop = FALSE]
      if (m %in% TAXONOMY_CSW_MEAN_MEASURES) sub <- sub[sub$intra_reasoning_csw == 1, , drop = FALSE]
      x <- sub[[m]]
      if (length(x) == 0 || all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)
    }, numeric(1))
    rng <- suppressWarnings(range(vals, na.rm = TRUE))
    scaled <- if (!all(is.finite(rng))) rep(NA_real_, length(vals))
              else if (rng[2] - rng[1] < 1e-12) ifelse(is.na(vals), NA_real_, 0.5)
              else (vals - rng[1]) / (rng[2] - rng[1])
    rows[[m]] <- data.frame(language = langs, measure = m, value = unname(vals), scaled = unname(scaled),
                            stringsAsFactors = FALSE)
  }
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

# --- Paper version of the taxonomy heatmap ------------------------------------------
#
# Languages grouped by resource level: Global MMLU's High/Mid/Low column (dataset card,
# CohereLabs/Global-MMLU), which matches Joshi et al. (2020) classes 4-5 / 3 / 0-2.
# Thai and Burmese are not in Global MMLU, so they are placed by Joshi class (th = 3 ->
# Mid, my = 1 -> Low)
TAXONOMY_RESOURCE_LEVELS <- c(
  ar = "High", de = "High", es = "High", fr = "High", hi = "High", it = "High",
  ja = "High", pt = "High", ru = "High", zh = "High",
  bn = "Mid", id = "Mid", ko = "Mid", th = "Mid",
  my = "Low", sw = "Low", yo = "Low"
)
RESOURCE_LEVEL_ORDER <- c("High", "Mid", "Low")

taxonomy_resource_level <- function(lang) {
  lang <- as.character(lang)
  missing <- setdiff(unique(lang), names(TAXONOMY_RESOURCE_LEVELS))
  if (length(missing) > 0) stop("no resource level for language(s): ", paste(missing, collapse = ", "))
  factor(unname(TAXONOMY_RESOURCE_LEVELS[lang]), levels = RESOURCE_LEVEL_ORDER)
}

# Resource level first (High, Mid, Low), then alphabetical.
taxonomy_language_order <- function(langs) {
  langs <- unique(as.character(langs))
  langs[order(taxonomy_resource_level(langs), langs)]
}

# TAXONOMY_HEATMAP_LABELS without "(share)"; the within-CSW means get a trailing "*",
# explained by the plot's legend instead of "(within CSW)".
taxonomy_paper_heatmap_labels <- function() {
  lab <- c(
    intra_reasoning_csw = "Code-switches within reasoning",
    switch_prompt_reasoning = "Switches prompt → reasoning",
    switch_reasoning_answer = "Switches reasoning → answer",
    matrix_same = "Matrix language same as prompt",
    matrix_english = "Matrix language English",
    matrix_other = "Matrix language other",
    cmi = "CMI", m_index = "M-Index", i_index = "I-Index", burstiness = "Burstiness", memory = "Memory",
    fluency_rating = "Code-switching fluency", accuracy_rating = "Code-switching accuracy"
  )
  lab[TAXONOMY_CSW_MEAN_MEASURES] <- paste0(lab[TAXONOMY_CSW_MEAN_MEASURES], "*")
  lab
}

TAXONOMY_STAR_LEGEND <- "Calculated as\nmean value\nover code-\nswitched instances"

# Colorbar title: `scaled` is min-max normalized within each measure across languages.
TAXONOMY_FILL_LEGEND <- "Min–max\nnormalized\nacross languages"

# The paper heatmap from a taxonomy_heatmap_summary() data frame (or its CSV). Columns
# are grouped into High/Mid/Low resource-level panels. The share rows and the starred
# within-CSW rows are split into two blocks with a small gap between them. The star
# is explained by a legend entry drawn from an invisible point layer.
taxonomy_heatmap_plot <- function(heat, base_size = 9, base_family = "Liberation Sans") {
  lab <- taxonomy_paper_heatmap_labels()
  heat$language <- factor(heat$language, levels = taxonomy_language_order(heat$language))
  heat$resource <- taxonomy_resource_level(heat$language)
  heat$block <- factor(ifelse(heat$measure %in% TAXONOMY_CSW_MEAN_MEASURES, "csw", "share"),
                       levels = c("share", "csw"))
  heat$measure <- factor(heat$measure, levels = rev(TAXONOMY_HEATMAP_MEASURES),
                         labels = rev(unname(lab[TAXONOMY_HEATMAP_MEASURES])))
  star <- heat[1, , drop = FALSE]
  ggplot2::ggplot(heat, ggplot2::aes(x = language, y = measure)) +
    ggplot2::geom_tile(ggplot2::aes(fill = scaled), color = "white", linewidth = 0.4) +
    ggplot2::geom_point(data = star, ggplot2::aes(shape = TAXONOMY_STAR_LEGEND), alpha = 0) +
    ggplot2::scale_fill_viridis_c(name = TAXONOMY_FILL_LEGEND, limits = c(0, 1), breaks = c(0, 0.5, 1),
                                  na.value = "grey90") +
    ggplot2::scale_shape_manual(name = NULL, values = setNames("*", TAXONOMY_STAR_LEGEND)) +
    ggplot2::guides(
      fill = ggplot2::guide_colorbar(order = 1, barheight = grid::unit(5, "lines"), barwidth = grid::unit(0.7, "lines")),
      shape = ggplot2::guide_legend(order = 2, override.aes = list(alpha = 1, size = 5))
    ) +
    ggplot2::facet_grid(block ~ resource, scales = "free", space = "free") +
    ggplot2::scale_x_discrete(expand = c(0, 0)) +
    ggplot2::scale_y_discrete(expand = c(0, 0)) +
    ggplot2::labs(x = "Prompt language (grouped by resource level)", y = NULL) +
    ggplot2::theme_minimal(base_size = base_size, base_family = base_family) +
    ggplot2::theme(
      panel.grid = ggplot2::element_blank(),
      panel.spacing.x = grid::unit(4, "pt"),
      panel.spacing.y = grid::unit(5, "pt"),
      strip.text.x = ggplot2::element_text(face = "bold", size = base_size),
      strip.text.y = ggplot2::element_blank(),
      axis.text = ggplot2::element_text(color = "black"),
      axis.ticks = ggplot2::element_blank(),
      legend.title = ggplot2::element_text(size = base_size - 1),
      legend.text = ggplot2::element_text(size = base_size - 1),
      legend.spacing.y = grid::unit(6, "pt"),
      plot.margin = ggplot2::margin(4, 4, 4, 4)
    )
}

# --- Average marginal effects of SFT condition on accuracy -------------------------
# Readers of results/pooled-lmer/pooled_glmer_ames<tag>.csv (written by pooled-lmer.R
# via ames_for_fit()); driven by notebooks/pooled-lmer-ames.R. Each row is "accuracy
# with everyone on condition X minus accuracy with everyone on the baseline model",
# averaged over all rows (by = "(all)") or within one language / model.

AME_XLAB <- "Change in accuracy vs. base model (percentage points)"

# One by-block of an AMEs data frame, ready to plot: *_pp columns (x100), a `condition`
# factor in CONDITION_LEVELS order (reversed so the first condition is drawn at the top),
# `scope_label` in SCOPE_LABELS order, `significant` (95% CI excludes 0), and `label`
# ("p_ref -> p_focal" in accuracy points). For a by-group block, `by_level` is a factor
# ordered by that group's base-model accuracy (mean p_ref), highest first.
ame_plot_data <- function(ames_df, by = "(all)", scopes = NULL, analysis = "unadjusted") {
  # CSVs from before --ames-interaction existed may lack `analysis`: all unadjusted.
  if (!"analysis" %in% names(ames_df)) ames_df$analysis <- "unadjusted"
  if (!any(ames_df$analysis == analysis)) stop("no AME rows with analysis = '", analysis, "'")
  d <- ames_df[ames_df$by == by & ames_df$analysis == analysis, , drop = FALSE]
  if (!is.null(scopes)) d <- d[d$scope %in% scopes, , drop = FALSE]
  if (nrow(d) == 0) stop("no AME rows with by = '", by, "'",
                         if (!is.null(scopes)) paste0(" in scopes ", paste(scopes, collapse = ", ")))
  cond <- sub("^condition", "", d$term)
  cond_levels <- c(CONDITION_LEVELS[CONDITION_LEVELS %in% cond], sort(setdiff(unique(cond), CONDITION_LEVELS)))
  d$condition <- factor(cond, levels = rev(cond_levels))
  scope_levels <- names(SCOPE_LABELS)[names(SCOPE_LABELS) %in% d$scope]
  d$scope_label <- factor(unname(SCOPE_LABELS[d$scope]), levels = unname(SCOPE_LABELS[scope_levels]))
  for (col in c("estimate", "conf.low", "conf.high", "p_ref", "p_focal")) d[[paste0(col, "_pp")]] <- 100 * d[[col]]
  d$significant <- d$conf.low > 0 | d$conf.high < 0
  d$label <- sprintf("%.1f → %.1f", d$p_ref_pp, d$p_focal_pp)
  if (by != "(all)") {
    base_acc <- tapply(d$p_ref, d$by_level, mean)
    d$by_level <- factor(d$by_level, levels = names(sort(base_acc, decreasing = TRUE)))
  }
  rownames(d) <- NULL
  d
}

ame_output_basename <- function(by = "(all)", tag = NULL, kind = c("forest", "heatmap"),
                                analysis = "unadjusted") {
  kind <- match.arg(kind)
  name <- if (identical(by, "(all)")) "ame-condition" else paste0("ame-condition-by-", by)
  if (kind == "heatmap") name <- paste0(name, "-heatmap")
  if (!identical(analysis, "unadjusted")) name <- paste0(name, "-", analysis)
  if (!is.null(tag) && nzchar(tag)) name <- paste0(name, "_", tag)
  paste0(name, ".pdf")
}

.ame_condition_labels <- function(x) stringr::str_wrap(x, width = 32)

# Left-aligned captions are wrapped line by line so a long note never runs off the page.
.ame_wrap_caption <- function(lines, width = 95) {
  if (is.null(lines)) return(NULL)
  lines <- unlist(strsplit(lines, "\n", fixed = TRUE))
  paste(vapply(lines, stringr::str_wrap, character(1), width = width), collapse = "\n")
}

# Overall AMEs: one point + 95% CI per condition, one facet per scope, annotated with
# the averaged accuracies ("baseline -> fine-tuned").
ame_forest_plot <- function(d, title = "Effect of SFT condition on accuracy (average marginal effect)",
                            subtitle = NULL) {
  ggplot2::ggplot(d, ggplot2::aes(x = estimate_pp, y = condition)) +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = conf.low_pp, xmax = conf.high_pp), width = 0.25, orientation = "y") +
    ggplot2::geom_point(ggplot2::aes(shape = significant), size = 3, fill = "white") +
    ggplot2::geom_text(ggplot2::aes(label = label), vjust = -1.1, size = 3, color = "grey30") +
    ggplot2::scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 21), labels = c(`TRUE` = "95% CI excludes 0", `FALSE` = "n.s."),
                                name = NULL) +
    ggplot2::scale_y_discrete(labels = .ame_condition_labels) +
    ggplot2::facet_wrap(~ scope_label, nrow = 1) +
    ggplot2::labs(x = AME_XLAB, y = NULL, title = title,
                  subtitle = if (is.null(subtitle)) "Labels: averaged accuracy (%), base model → fine-tuned" else subtitle) +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(legend.position = "bottom")
}

# By-group AMEs as a heatmap: condition x group, diverging fill in accuracy points
# (0 = white), cell text = AME with "*" when the 95% CI excludes 0.
ame_heatmap_plot <- function(d, group_label = "Language",
                             title = "Effect of SFT condition on accuracy, by group (average marginal effect)",
                             caption = NULL) {
  lim <- max(abs(d$estimate_pp), na.rm = TRUE)
  d$cell <- sprintf("%+.1f%s", d$estimate_pp, ifelse(d$significant, "*", ""))
  ggplot2::ggplot(d, ggplot2::aes(x = by_level, y = condition, fill = estimate_pp)) +
    ggplot2::geom_tile(color = "white") +
    ggplot2::geom_text(ggplot2::aes(label = cell), size = 3) +
    ggplot2::scale_fill_gradient2(low = HEATMAP_LOW, mid = HEATMAP_MID, high = HEATMAP_HIGH, midpoint = 0,
                                  limits = c(-lim, lim), name = "AME (pp)") +
    ggplot2::scale_y_discrete(labels = .ame_condition_labels) +
    ggplot2::facet_wrap(~ scope_label, nrow = 1) +
    ggplot2::labs(x = paste0(group_label, " (ordered by base-model accuracy)"), y = NULL, title = title,
                  caption = .ame_wrap_caption(c("* 95% CI excludes 0 (delta method; random effects held at fitted values)",
                                                caption))) +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(panel.grid = ggplot2::element_blank(),
                   axis.text.x = ggplot2::element_text(angle = 45, hjust = 1),
                   plot.caption = ggplot2::element_text(hjust = 0))
}

# By-group AMEs as dodged points + 95% CIs, one color per group, one facet per scope.
ame_by_group_plot <- function(d, group_label = "Model",
                              title = "Effect of SFT condition on accuracy, by group (average marginal effect)",
                              caption = NULL) {
  dodge <- ggplot2::position_dodge(width = 0.7)
  ggplot2::ggplot(d, ggplot2::aes(x = estimate_pp, y = condition, color = by_level)) +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = conf.low_pp, xmax = conf.high_pp), width = 0.3,
                           orientation = "y", position = dodge) +
    ggplot2::geom_point(size = 2.2, position = dodge) +
    ggplot2::scale_color_brewer(palette = "Dark2", name = group_label,
                                labels = function(x) sub("^.*/", "", x)) +
    ggplot2::scale_y_discrete(labels = .ame_condition_labels) +
    ggplot2::facet_wrap(~ scope_label, nrow = 1) +
    ggplot2::labs(x = AME_XLAB, y = NULL, title = title, caption = .ame_wrap_caption(caption)) +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(legend.position = "bottom", plot.caption = ggplot2::element_text(hjust = 0))
}

# What a by-group AME figure can and cannot show, by analysis. unadjusted: one shared SFT
# effect, so group differences are baseline (logistic-curve) differences only.
# interaction: group-specific effects, with the joint Wald test of "no difference" for
# `group` per scope (from pooled_glmer_interaction_tests<tag>.csv) when `tests` is given.
ame_group_caption <- function(analysis, tests = NULL, group = NULL) {
  if (identical(analysis, "unadjusted")) {
    return(paste("Single SFT effect for all groups (no interaction in the fit):",
                 "differences between groups reflect baselines only."))
  }
  cap <- "Group-specific (condition-specific) SFT effects from the interaction fit."
  if (!is.null(tests) && !is.null(group)) {
    t <- tests[tests$term_group == group & !is.na(tests$p.value), , drop = FALSE]
    if (nrow(t) > 0) {
      t <- t[order(match(t$scope, names(SCOPE_LABELS))), , drop = FALSE]
      p <- ifelse(t$p.value < 0.001, "p < 0.001", sprintf("p = %.2g", t$p.value))
      cap <- paste0(cap, "\nJoint Wald test, no ", group, " difference -- ",
                    paste(paste0(unname(SCOPE_LABELS[t$scope]), ": ", p), collapse = "; "), ".")
    }
  }
  paste0(cap, "\nConditions trained for only some models (Gemma teacher: Qwen3-8B only) are averaged over those models' rows;",
         " conditions not run for a language are left blank (no estimate) and excluded from that condition's average.")
}

# --- Low- vs. High/Mid-resource contrasts ------------------------------------------------
# Readers of results/pooled-lmer/pooled_glmer_resource_contrasts<tag>.csv (written by
# pooled-lmer.R --ames-interaction via resource_contrasts_for_fit()); driven by
# notebooks/pooled-lmer-ames.R --analysis=interaction. Each row: a condition's SFT effect in
# the Low-resource languages minus the same in the High/Mid-resource ones.

.p_label <- function(p) ifelse(p < 0.001, "p < 0.001", sprintf("p = %.2g", p))

# One scale's per-condition rows (no "(joint)"), ready to plot: *_pp columns (x100 on the
# accuracy scale, unchanged on log-odds), `condition` / `scope_label` factors ordered as in
# ame_plot_data(), `significant` (95% CI excludes 0), and `label` (each group's effect + p).
resource_contrast_plot_data <- function(contrasts_df, scale = "accuracy", scopes = NULL) {
  d <- contrasts_df[contrasts_df$scale == scale & contrasts_df$term != "(joint)", , drop = FALSE]
  if (!is.null(scopes)) d <- d[d$scope %in% scopes, , drop = FALSE]
  if (nrow(d) == 0) stop("no resource-contrast rows with scale = '", scale, "'",
                         if (!is.null(scopes)) paste0(" in scopes ", paste(scopes, collapse = ", ")))
  cond <- sub("^condition", "", d$term)
  cond_levels <- c(CONDITION_LEVELS[CONDITION_LEVELS %in% cond], sort(setdiff(unique(cond), CONDITION_LEVELS)))
  d$condition <- factor(cond, levels = rev(cond_levels))
  scope_levels <- names(SCOPE_LABELS)[names(SCOPE_LABELS) %in% d$scope]
  d$scope_label <- factor(unname(SCOPE_LABELS[d$scope]), levels = unname(SCOPE_LABELS[scope_levels]))
  k <- if (identical(scale, "accuracy")) 100 else 1
  for (col in c("estimate", "conf.low", "conf.high", "estimate_a", "estimate_b")) d[[paste0(col, "_pp")]] <- k * d[[col]]
  d$significant <- d$conf.low > 0 | d$conf.high < 0
  d$label <- sprintf("%s %+.1f vs. %s %+.1f; %s", d$group_a, d$estimate_a_pp, d$group_b, d$estimate_b_pp,
                     .p_label(d$p.value))
  rownames(d) <- NULL
  d
}

# Caption: each scope's joint test over all conditions, the languages in each group, and
# the conditions whose groups lost a language (never run there, e.g. Yoruba).
resource_contrast_caption <- function(contrasts_df, scale = "accuracy") {
  d <- contrasts_df[contrasts_df$scale == scale, , drop = FALSE]
  joint <- d[d$term == "(joint)" & !is.na(d$p.value), , drop = FALSE]
  joint <- joint[order(match(joint$scope, names(SCOPE_LABELS))), , drop = FALSE]
  per <- d[d$term != "(joint)", , drop = FALSE]
  split_langs <- function(x) unique(unlist(strsplit(stats::na.omit(x), ",", fixed = TRUE)))
  all_a <- split_langs(per$levels_a)
  all_b <- split_langs(per$levels_b)
  lines <- character(0)
  if (nrow(joint) > 0) {
    lines <- c(lines, paste0("Joint test, all conditions (df = ", joint$df[1], ") -- ",
                             paste(paste0(unname(SCOPE_LABELS[joint$scope]), ": ", .p_label(joint$p.value)), collapse = "; "), "."))
  }
  lines <- c(lines, paste0(per$group_a[1], " = ", paste(all_a, collapse = ", "), "; ",
                           per$group_b[1], " = ", paste(all_b, collapse = ", "), "."))
  dropped <- lapply(seq_len(nrow(per)), function(i) {
    setdiff(c(all_a, all_b), c(split_langs(per$levels_a[i]), split_langs(per$levels_b[i])))
  })
  for (lang in sort(unique(unlist(dropped)))) {
    conds <- unique(sub("^condition", "", per$term[vapply(dropped, function(x) lang %in% x, logical(1))]))
    lines <- c(lines, paste0(lang, " excluded for: ", paste(conds, collapse = "; "), " (not run there)."))
  }
  lines <- c(lines, paste("Per-condition p-values are unadjusted. Resource level coincides with base-model accuracy",
                          "(Low languages start lower), so a difference may reflect headroom rather than resources."))
  paste(lines, collapse = "\n")
}

# One point + 95% CI per condition (Low minus High/Mid), one facet per scope.
resource_contrast_forest_plot <- function(d, title = "Does the SFT effect differ by language resource level?",
                                          caption = NULL, scale = "accuracy") {
  xlab <- if (identical(scale, "accuracy")) {
    "Low- minus High/Mid-resource change in accuracy (percentage points)"
  } else {
    "Low- minus High/Mid-resource SFT effect (log-odds)"
  }
  ggplot2::ggplot(d, ggplot2::aes(x = estimate_pp, y = condition)) +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = conf.low_pp, xmax = conf.high_pp), width = 0.25, orientation = "y") +
    ggplot2::geom_point(ggplot2::aes(shape = significant), size = 3, fill = "white") +
    ggplot2::geom_text(ggplot2::aes(label = label), vjust = -1.1, size = 2.8, color = "grey30") +
    ggplot2::scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 21),
                                labels = c(`TRUE` = "95% CI excludes 0", `FALSE` = "n.s."), name = NULL) +
    ggplot2::scale_y_discrete(labels = .ame_condition_labels) +
    ggplot2::facet_wrap(~ scope_label, nrow = 1) +
    ggplot2::labs(x = xlab, y = NULL, title = title,
                  subtitle = "Labels: each group's SFT effect, then the p-value of their difference",
                  caption = .ame_wrap_caption(caption)) +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(legend.position = "bottom", plot.caption = ggplot2::element_text(hjust = 0))
}

# notebooks/pooled-lmer-ames.R's flags (parsed with parse_forest_args(); scopes is
# list-valued, overwrite is a bare flag).
AME_DEFAULT_ARGS <- list(tag = NULL, in_path = NULL, out_dir = NULL, scopes = NULL, overwrite = FALSE,
                         analysis = "unadjusted")
