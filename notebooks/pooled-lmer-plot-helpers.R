SCOPE_LABELS <- c("pooled" = "Pooled", "global-mmlu" = "Global MMLU", "global-piqa" = "Global PIQA")

DV_LABELS <- c(
  cmi = "Code-Mixing Index (CMI)", m_index = "Multilingual Index (M-Index)",
  i_index = "Integration Index (I-Index)", burstiness = "Burstiness", memory = "Memory",
  accuracy_rating = "Accuracy of code-switching", fluency_rating = "Fluency of code-switching",
  switch_prompt_reasoning = "Switches language prompt -> reasoning",
  switch_reasoning_answer = "Switches language reasoning -> answer",
  intra_reasoning_csw = "Code-switches within reasoning",
  matrix_english = "Matrix language is English", matrix_other = "Matrix language is other"
)
DV_LABELS_BOUNDARY <- DV_LABELS
DV_LABELS_BOUNDARY[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")] <- paste(
  DV_LABELS[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")], "(within CSW)"
)
DV_LABELS_BOUNDARY[["memory"]] <- paste(DV_LABELS[["memory"]], "(within defined)")
DV_LABELS_BOUNDARY <- DV_LABELS
DV_LABELS_BOUNDARY[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")] <- paste(
  DV_LABELS[c("cmi", "m_index", "i_index", "burstiness", "accuracy_rating", "fluency_rating")], "(within CSW)"
)
DV_LABELS_BOUNDARY[["memory"]] <- paste(DV_LABELS[["memory"]], "(within defined)")
DV_HEATMAP_ORDER <- c("i_index", "fluency_rating", "memory", "burstiness", "cmi", "m_index", "accuracy_rating",
                      "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
                      "matrix_english", "matrix_other")
SIGN_FLIP_DVS <- c("i_index", "fluency_rating")

LOG_ODDS_XLAB <- "Change in log odds of correct final answer"

scope_label_with_r2 <- function(scope, summary_df, mt_variant = "(none)", analysis = "unadjusted") {
  vapply(scope, function(s) {
    base <- unname(SCOPE_LABELS[s])
    hit <- summary_df$scope == s & summary_df$mt_variant == mt_variant & summary_df$analysis == analysis
    row <- summary_df[hit, , drop = FALSE]
    if (nrow(row) == 0 || is.na(row$R2m[1]) || is.na(row$R2c[1])) return(base)
    sprintf("%s\nR2m=%.2f, R2c=%.2f", base, row$R2m[1], row$R2c[1])
  }, character(1), USE.NAMES = FALSE)
}

HEATMAP_LOW <- "#E69F00"
HEATMAP_MID <- "white"
HEATMAP_HIGH <- "#0072B2"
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

mt_title_label <- function(mt_variant) {
  if (identical(mt_variant, "none")) "no MT term" else paste0("mt: ", mt_variant)
}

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

CSW_TERMS <- CSW_DVS
COVARIATE_TERMS <- c(
  "train_exs", "mt",
  paste0("dataset", DATASET_LEVELS[-1]),
  paste0("model", MODEL_LEVELS[-1])
)

BOUNDARY_TERMS <- c(
  "cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w", "fluency_w", "accuracy_w",
  "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
  "rated_csw", "empty_reasoning"
)

BOUNDARY_TERM_TO_DV <- c(
  cmi_w = "cmi", m_index_w = "m_index", i_index_w = "i_index", burstiness_w = "burstiness",
  memory_w = "memory", fluency_w = "fluency_rating", accuracy_w = "accuracy_rating",
  switch_prompt_reasoning = "switch_prompt_reasoning",
  switch_reasoning_answer = "switch_reasoning_answer",
  intra_reasoning_csw = "intra_reasoning_csw"
)

heatmap_dv_labels <- function(coding) if (identical(coding, "boundary")) DV_LABELS_BOUNDARY else DV_LABELS

BOUNDARY_TERM_TO_DV <- c(
  cmi_w = "cmi", m_index_w = "m_index", i_index_w = "i_index", burstiness_w = "burstiness",
  memory_w = "memory", fluency_w = "fluency_rating", accuracy_w = "accuracy_rating",
  switch_prompt_reasoning = "switch_prompt_reasoning",
  switch_reasoning_answer = "switch_reasoning_answer",
  intra_reasoning_csw = "intra_reasoning_csw"
)

MATRIX_TERM_TO_DV <- c(
  "matrix_langMatrix language English" = "matrix_english",
  "matrix_langMatrix language other" = "matrix_other"
)

heatmap_dv_labels <- function(coding) if (identical(coding, "boundary")) DV_LABELS_BOUNDARY else DV_LABELS

BEHAVIOR_TERMS <- c(CSW_TERMS, COVARIATE_TERMS, BOUNDARY_TERMS)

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

heatmap_fill_values <- function(df, value_col = "estimate", row_col = "dv", p_col = "p.value",
                                scale = "row", sign_flip = SIGN_FLIP_DVS,
                                orient = NULL, scope_col = "scope") {
  values <- df[[value_col]]
  df$sig <- sig_stars(df[[p_col]])

  if (!is.null(orient)) {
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

heatmap_row_factor <- function(dv_values, order = DV_HEATMAP_ORDER, labels = DV_LABELS, wrap = 20) {
  present_values <- unique(dv_values)
  present <- order[order %in% present_values]
  extra <- setdiff(present_values, present)
  levels_raw <- c(present, extra)
  level_labels <- c(stringr::str_wrap(unname(labels[present]), width = wrap), extra)
  factor(dv_values, levels = levels_raw, labels = level_labels)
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

heatmap_geometry <- function(n_facets, n_rows = 7) {
  baseline_rows <- 7
  height <- 6 + 0.6 * max(0, n_rows - baseline_rows)
  list(width = 5 * n_facets + 4, height = max(6, height))
}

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

TAXONOMY_CSW_MEAN_MEASURES <- c("cmi", "m_index", "i_index", "burstiness", "memory",
                                "fluency_rating", "accuracy_rating")
TAXONOMY_SHARE_MEASURES <- c("intra_reasoning_csw", "switch_prompt_reasoning", "switch_reasoning_answer",
                             "matrix_same", "matrix_english", "matrix_other")
TAXONOMY_HEATMAP_MEASURES <- c(TAXONOMY_SHARE_MEASURES, TAXONOMY_CSW_MEAN_MEASURES)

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

taxonomy_language_order <- function(langs) {
  langs <- unique(as.character(langs))
  langs[order(taxonomy_resource_level(langs), langs)]
}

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

TAXONOMY_FILL_LEGEND <- "Min–max\nnormalized\nacross languages"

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

