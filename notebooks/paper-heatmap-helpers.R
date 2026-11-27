# Helpers for notebooks/paper-heatmap-3panel.R -- the paper's three-panel
# intervention x behavior heatmap (Pooled | Global MMLU | Global PIQA)
# estimates/p-values come from pooled_csw_dv_coefs_<tag>.csv, and cell color is
# oriented per (scope, behavior) by the behavior -> accuracy fit that the paper's forest
# figure (forest-3panel-adjusted_vif-dropped-en2xx_final.pdf) draws, via the existing
# behavior_orientation()/heatmap_fill_values() in pooled-lmer-plot-helpers.R.
#
# Requires pooled-lmer-helpers.R (CONDITION_LEVELS) and pooled-lmer-plot-helpers.R sourced first.
# Base R only; tested in tests/test-paper-heatmap-helpers.R.

# Rows shown
PAPER_HEATMAP_ROW_LABELS <- c(
  "accuracy_rating" = "Accuracy of code-switching",
  "switch_reasoning_answer" = "Switches language between end of reasoning and beginning of final answer",
  "m_index" = "M-Index",
  "memory" = "Memory",
  "burstiness" = "Burstiness",
  "fluency_rating" = "Fluency of code-switching",
  "i_index" = "I-Index",
  "switch_prompt_reasoning" = "Switches language between end of prompt and beginning of reasoning",
  "intra_reasoning_csw" = "Code-switching occurs within reasoning section of model response"
)

PAPER_HEATMAP_MATRIX_ROW_LABELS <- c(
  "matrix_english" = "Matrix language is English",
  "matrix_other" = "Matrix language is other"
)

# Legend wording (paper-heatmap-3panel.R's hand-built legend row). The color bar is
# labeled only at its ends; the stars test the SFT -> behavior effect (sig_stars() on the
# DV fit's p-value), while hatching flags a n.s. behavior -> accuracy effect.
PAPER_HEATMAP_FILL_TITLE <- "Effect of SFT on behavior (scaled within each row)"
PAPER_HEATMAP_FILL_LABELS <- c("Associated with\nlower accuracy", "Associated with\nhigher accuracy")
PAPER_HEATMAP_HATCH_KEY <- "Behavior's\neffect on accuracy not significant (p ≥ .05)"
PAPER_HEATMAP_STARS_KEY <- "Effect of SFT on behavior:\n* p < .05    ** p < .01    *** p < .001"

PAPER_HEATMAP_SCOPE_LABELS <- c("pooled" = "Pooled", "global-mmlu" = "Global MMLU", "global-piqa" = "Global PIQA")

# One row per (scope, shown dv, condition) from the `dv:<dv>_vif-dropped` fits, with
# `fill_value` (row-scaled, oriented so + = toward higher accuracy on that dataset), `sig`
# (stars), `label` (factor; levels bottom -> top by the pooled behavior -> accuracy
# estimate, the forest figure's row order), `condition` (factor, CONDITION_LEVELS order)
# and `panel` (factor, PAPER_HEATMAP_SCOPE_LABELS order). Errors rather than plotting a
# misleading figure if a cell is duplicated, a shown dv is missing, or unoriented.
# `dv_analysis_suffix` picks which DV fits: "_vif-dropped" (the refits) or "" (the full
# `dv:<dv>` fits, e.g. a --vif-mode=off run that has no refits). `omit_dvs` drops rows
# (e.g. one the orienting fit has no term for) before the missing/unoriented checks.
# `scopes` picks the panels (e.g. "global-mmlu" alone); rows keep the pooled-based order.
paper_heatmap_data <- function(dv_coefs, orient_coefs, mt_variant = "en2xx",
                               orient_analysis = "adjusted_vif-dropped", include_matrix = FALSE,
                               dv_analysis_suffix = "_vif-dropped", omit_dvs = character(0),
                               scopes = names(PAPER_HEATMAP_SCOPE_LABELS)) {
  bad_scopes <- setdiff(scopes, names(PAPER_HEATMAP_SCOPE_LABELS))
  if (length(bad_scopes) > 0) stop("scopes not among ", paste(names(PAPER_HEATMAP_SCOPE_LABELS), collapse = ", "),
                                   ": ", paste(bad_scopes, collapse = ", "))
  row_labels <- c(PAPER_HEATMAP_ROW_LABELS, if (include_matrix) PAPER_HEATMAP_MATRIX_ROW_LABELS)
  bad_omit <- setdiff(omit_dvs, names(row_labels))
  if (length(bad_omit) > 0) stop("omit_dvs not among the heatmap rows: ", paste(bad_omit, collapse = ", "))
  row_labels <- row_labels[!names(row_labels) %in% omit_dvs]
  dvs <- names(row_labels)
  d <- dv_coefs[dv_coefs$mt_variant == mt_variant &
                  dv_coefs$analysis == paste0("dv:", dv_coefs$dv, dv_analysis_suffix) &
                  dv_coefs$dv %in% dvs & dv_coefs$scope %in% scopes &
                  grepl("^condition", dv_coefs$term), , drop = FALSE]
  if ("effect" %in% names(d)) d <- d[d$effect == "fixed", , drop = FALSE]
  d$condition <- sub("^condition", "", d$term)
  if (anyDuplicated(d[, c("scope", "dv", "condition")])) stop("Duplicate (scope, dv, condition) cells in the selected fits")
  for (s in scopes) {
    missing <- setdiff(dvs, d$dv[d$scope == s])
    if (length(missing) > 0) stop("Scope '", s, "' is missing dv(s): ", paste(missing, collapse = ", "))
  }

  orient <- behavior_orientation(orient_coefs, mt_variant = mt_variant, analysis = orient_analysis)
  unoriented <- setdiff(paste(d$scope, d$dv), paste(orient$scope, orient$dv))
  if (length(unoriented) > 0) stop("No orientation entry for: ", paste(unoriented, collapse = ", "))
  d <- heatmap_fill_values(d, value_col = "estimate", row_col = "dv", p_col = "p.value",
                           scale = "row", orient = orient)

  pooled <- orient[orient$scope == "pooled" & orient$dv %in% dvs, ]
  row_levels <- pooled$dv[order(pooled$benefit_est)]
  d$label <- factor(unname(row_labels[d$dv]), levels = unname(row_labels[row_levels]))
  d$condition <- factor(d$condition, levels = intersect(CONDITION_LEVELS, d$condition))
  d$panel <- factor(unname(PAPER_HEATMAP_SCOPE_LABELS[d$scope]),
                    levels = unname(PAPER_HEATMAP_SCOPE_LABELS[intersect(names(PAPER_HEATMAP_SCOPE_LABELS), scopes)]))
  rownames(d) <- NULL
  d
}

# Diagonal stripes ("dashed shading") for cells whose behavior has a non-significant
# effect on accuracy in that scope. `n_lines` parallel lines per tile, in
# data units on the discrete axes (tile = [i - 0.5, i + 0.5]), each carrying its cell's
# fill_value (for coloring) and panel (for faceting). Zero rows if nothing is n.s.
hatch_segments <- function(d, n_lines = 5) {
  cells <- d[!is.na(d$benefit_ns) & d$benefit_ns, , drop = FALSE]
  c_off <- -1 + 2 * seq_len(n_lines) / (n_lines + 1)
  # Line y' = x' - c clipped to the unit square.
  x0 <- pmax(c_off, 0); y0 <- pmax(-c_off, 0)
  x1 <- pmin(1 + c_off, 1); y1 <- pmin(1 - c_off, 1)
  i <- rep(seq_len(nrow(cells)), each = n_lines)
  k <- rep(seq_len(n_lines), times = nrow(cells))
  xi <- as.integer(cells$condition)[i] - 0.5
  yi <- as.integer(cells$label)[i] - 0.5
  data.frame(x = xi + x0[k], xend = xi + x1[k], y = yi + y0[k], yend = yi + y1[k],
             fill_value = cells$fill_value[i], panel = cells$panel[i])
}

# Default --out basename:
# heatmap-3panel-oriented[_vif-dropped]-en2xx_<orient_tag>[_<scopes>][_matrix][_hatched][_narrative][_est][_focused].pdf
paper_heatmap_out_name <- function(orient_tag = "final", dv_analysis = c("vif-dropped", "full"),
                                   matrix = FALSE, hatched = FALSE, scopes = names(PAPER_HEATMAP_SCOPE_LABELS),
                                   narrative = FALSE, estimates = FALSE, focused = FALSE) {
  dv_analysis <- match.arg(dv_analysis)
  all_scopes <- setequal(scopes, names(PAPER_HEATMAP_SCOPE_LABELS))
  paste0("heatmap-3panel-oriented", if (dv_analysis == "vif-dropped") "_vif-dropped" else "",
         "-en2xx_", orient_tag, if (!all_scopes) paste0("_", paste(scopes, collapse = "-")) else "",
         if (matrix) "_matrix" else "", if (hatched) "_hatched" else "", if (narrative) "_narrative" else "",
         if (estimates) "_est" else "", if (focused) "_focused" else "", ".pdf")
}
check_output_path <- function(path, force = FALSE) {
  if (file.exists(path) && !isTRUE(force)) stop("Output exists: ", path, " -- pass --force to overwrite")
  invisible(path)
}

# --- Narrative style (paper-heatmap-3panel.R --narrative) ---------------------------------
# A single-panel layout: rows split by whether the
# behavior predicts accuracy at all, columns split into translation tasks vs. reasoning
# demonstrations, and an arrow on each row
# giving the direction of the behavior that predicts higher accuracy.

PAPER_HEATMAP_SHORT_ROW_LABELS <- c(
  "accuracy_rating" = "Code-switching accuracy",
  "switch_reasoning_answer" = "Switch: reasoning → answer",
  "m_index" = "Multilingual Index",
  "memory" = "Memory",
  "burstiness" = "Burstiness",
  "fluency_rating" = "Code-switching fluency",
  "i_index" = "Integration Index",
  "switch_prompt_reasoning" = "Switch: prompt → reasoning",
  "intra_reasoning_csw" = "Code-switching within reasoning",
  "matrix_english" = "Matrix language is English",
  "matrix_other" = "Matrix language is other"
)

# Condition names as in the paper's appendix legend
PAPER_HEATMAP_SHORT_CONDITIONS <- c(
  "Base reasoning model" = "No-SFT baseline",
  "Fine-tune for reasoning in English" = "English reasoning",
  "Fine-tune to translate reasoning prompts into English" = "Translated prompts",
  "Fine-tune to perform machine translation" = "Machine translation",
  "Fine-tune to perform native-language reasoning" = "Native reasoning",
  "Fine-tune to perform strategically code-switched reasoning" = "Strategic CSW",
  "Fine-tune to perform synthetically code-switched reasoning" = "Synthetic CSW"
)
PAPER_HEATMAP_TRANSLATION_CONDITIONS <- c("Fine-tune to translate reasoning prompts into English",
                                          "Fine-tune to perform machine translation")
PAPER_HEATMAP_COND_GROUPS <- c("Translation demonstrations", "Reasoning demonstrations")
PAPER_HEATMAP_ROW_GROUPS <- c("sig" = "Predicts accuracy", "ns" = "No clear link to accuracy (p ≥ .05)")

PAPER_HEATMAP_NARRATIVE_FILL_TITLE <- "Effect of SFT vs. no-SFT baseline (scaled within each row)"
PAPER_HEATMAP_NARRATIVE_FILL_LABELS <- c("Shifts behavior toward\nlower accuracy", "Shifts behavior toward\nhigher accuracy")
PAPER_HEATMAP_ARROW_KEY <- "↑ / ↓: higher / lower values of the\nbehavior predict higher accuracy"

# "(Gemma demonstrations)" variants keep the base name plus "(Gemma)"; unknown names pass through.
paper_condition_short <- function(x) {
  x <- as.character(x)
  gemma <- grepl(" \\(Gemma demonstrations\\)$", x)
  base <- sub(" \\(Gemma demonstrations\\)$", "", x)
  out <- ifelse(base %in% names(PAPER_HEATMAP_SHORT_CONDITIONS), PAPER_HEATMAP_SHORT_CONDITIONS[base], base)
  unname(ifelse(gemma, paste(out, "(Gemma)"), out))
}

paper_condition_group <- function(x) {
  factor(ifelse(as.character(x) %in% PAPER_HEATMAP_TRANSLATION_CONDITIONS,
                PAPER_HEATMAP_COND_GROUPS[1], PAPER_HEATMAP_COND_GROUPS[2]),
         levels = PAPER_HEATMAP_COND_GROUPS)
}

# --show-estimates cell text: the unscaled SFT effect (2 significant digits, signed, with a
# typographic minus) followed by its stars; blank where the effect isn't significant. The
# rows are on different scales (ratings, indices, log-odds), so compare these within a row only.
paper_cell_label <- function(estimate, sig) {
  show <- !is.na(sig) & nzchar(sig) & !is.na(estimate)
  num <- sub("^-", "\u2212", formatC(signif(estimate, 2), format = "fg", digits = 2, flag = "+"))
  ifelse(show, paste0(num, sig), "")
}

# White stars on dark blue (fill > threshold) cells, black elsewhere (including NA): the
# orange end (HEATMAP_LOW) is light enough that black reads better on it.
paper_text_colour <- function(fill_value, threshold = 0.6) {
  ifelse(!is.na(fill_value) & fill_value > threshold, "white", "black")
}

# Adds row_group, short_label (row order kept from paper_heatmap_data(), plus ↑/↓ from the
# orienting fit's sign), cond_short, cond_group and text_colour (black on faded n.s. rows) to paper_heatmap_data()'s
# output. 
paper_heatmap_narrative <- function(d) {
  if (length(unique(d$scope)) != 1) stop("paper_heatmap_narrative() needs exactly one scope (use --scopes=<one>)")
  arrow <- ifelse(d$orient > 0, "↑", "↓")
  lab <- paste(unname(PAPER_HEATMAP_SHORT_ROW_LABELS[d$dv]), arrow)
  lvl_dv <- d$dv[match(levels(d$label), d$label)]
  lvl <- lab[match(lvl_dv, d$dv)]
  d$short_label <- factor(lab, levels = lvl)
  d$row_group <- factor(ifelse(!is.na(d$benefit_ns) & d$benefit_ns, PAPER_HEATMAP_ROW_GROUPS[["ns"]],
                               PAPER_HEATMAP_ROW_GROUPS[["sig"]]),
                        levels = unname(PAPER_HEATMAP_ROW_GROUPS))
  d$cond_short <- factor(paper_condition_short(d$condition), levels = paper_condition_short(levels(d$condition)))
  d$cond_group <- paper_condition_group(d$condition)
  d$text_colour <- ifelse(d$row_group == PAPER_HEATMAP_ROW_GROUPS[["ns"]], "black", paper_text_colour(d$fill_value))
  d
}

# --- Focused style (paper-heatmap-3panel.R --focused) -------------------------------------
# Only behaviors that significantly predict accuracy,
# split into a top block (higher values predict higher accuracy) and a bottom block (higher
# values predict lower accuracy), with rows ordered by the open-domain MT
# effect and estimates printed to 2 decimals.

# --focused cell text: the unscaled SFT effect to 2 decimals (signed, typographic minus); 
# effects that round to zero print as "+<0.01"/"−<0.01"
# Blank where the effect isn't significant.
paper_cell_label_2dp <- function(estimate, sig) {
  show <- !is.na(sig) & nzchar(sig) & !is.na(estimate)
  sign <- ifelse(!is.na(estimate) & estimate < 0, "−", "+")
  num  <- sprintf("%.2f", abs(estimate))
  ifelse(show, paste0(sign, num, "\n", sig), "")
}

# --focused column names and display order
PAPER_HEATMAP_FOCUSED_CONDITIONS <- c(
  "Fine-tune to perform machine translation" = "Open-domain machine translation to English",
  "Fine-tune to translate reasoning prompts into English" = "Reasoning prompt translation into English",
  "Fine-tune to perform native-language reasoning" = "Native reasoning",
  "Fine-tune to perform synthetically code-switched reasoning" = "Synthetic CSW",
  "Fine-tune for reasoning in English" = "English reasoning",
  "Fine-tune to perform strategically code-switched reasoning" = "Strategic CSW"
)
# Facet levels for the two row blocks (top, bottom)
PAPER_HEATMAP_DIRECTION_BLOCKS <- c("up" = "Higher values predict higher accuracy",
                                    "down" = "Higher values predict lower accuracy")

# Adds block, focus_label (short row label, no arrow) and cond_focus to paper_heatmap_narrative()
# output, keeping only rows whose behavior significantly predicts accuracy. focus_label levels
# run bottom -> top (ggplot's y order): within each block, rows go from most beneficial (top) to
# most harmful (bottom) by the open-domain MT cell's oriented fill_value; the up block is on top.
# Conditions outside PAPER_HEATMAP_FOCUSED_CONDITIONS (Gemma variants) follow, short-named.
paper_heatmap_focused <- function(d) {
  mt_cond <- names(PAPER_HEATMAP_FOCUSED_CONDITIONS)[1]
  if (!mt_cond %in% d$condition) stop("paper_heatmap_focused() orders rows by the machine translation column, which is missing")
  d <- d[!(!is.na(d$benefit_ns) & d$benefit_ns), , drop = FALSE]
  d$block <- factor(ifelse(d$orient > 0, PAPER_HEATMAP_DIRECTION_BLOCKS[["up"]], PAPER_HEATMAP_DIRECTION_BLOCKS[["down"]]),
                    levels = unname(PAPER_HEATMAP_DIRECTION_BLOCKS))
  lab <- unname(PAPER_HEATMAP_SHORT_ROW_LABELS[d$dv])
  mt <- d[d$condition == mt_cond, , drop = FALSE]
  # Top -> bottom: up block first, then descending MT benefit; reversed for the y-axis.
  top_to_bottom <- unname(PAPER_HEATMAP_SHORT_ROW_LABELS[mt$dv[order(as.integer(mt$block), -mt$fill_value)]])
  d$focus_label <- factor(lab, levels = rev(top_to_bottom))
  conds <- levels(droplevels(factor(d$condition, levels = levels(d$condition))))
  named <- intersect(names(PAPER_HEATMAP_FOCUSED_CONDITIONS), conds)
  others <- setdiff(conds, named)
  short <- function(x) ifelse(x %in% named, PAPER_HEATMAP_FOCUSED_CONDITIONS[x], paper_condition_short(x))
  d$cond_focus <- factor(unname(short(as.character(d$condition))),
                         levels = unname(c(PAPER_HEATMAP_FOCUSED_CONDITIONS[named], paper_condition_short(others))))
  rownames(d) <- NULL
  d
}
