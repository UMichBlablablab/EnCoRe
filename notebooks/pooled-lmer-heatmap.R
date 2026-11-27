#!/usr/bin/env Rscript
#
# Standalone heatmap reader for results/pooled-lmer/pooled_csw_dv_coefs.csv -- the
# CSW-metric-as-DV coefficients notebooks/pooled-lmer.R writes. 
#
# Purpose: show how each fine-tuning condition affects CSW metrics (rows) across
# conditions (columns), faceted by scope/dataset
#
# A --coding=boundary run's CSV adds three binomial (log-odds) rows for the boundary-switch
# flags, labelled and ordered last via DV_LABELS/DV_HEATMAP_ORDER (pooled-lmer-plot-helpers.R).
# Such a CSV (detected by coefs_coding()) labels its seven CSW-metric rows "(within CSW)"
# (DV_LABELS_BOUNDARY), since those DVs are fit only on code-switched traces there.
#
# Run with the conda `r` env's Rscript (R is not on PATH in this environment):
#   Rscript notebooks/pooled-lmer-heatmap.R [flags]
#
# Flags (all optional; see notebooks/pooled-lmer-plot-helpers.R's HEATMAP_DEFAULT_ARGS):
#   --list                  print every (scope, mt_variant, analysis, dv) fit present in
#                           the CSV and exit; ignores every other flag except --tag/--in
#   --mt-variant=en2xx       en2xx | directional | mean_both | none   (default: en2xx)
#   --rows=dv                which column of the CSV becomes heatmap rows (default: "dv",
#                            i.e. one row per CSW metric)
#   --cols=condition         a regex over `term`, e.g. "condition"; only matching terms
#                            become heatmap columns (default: "condition")
#   --facet=scope|dv|none    which column names the facets (default: "scope")
#   --scale=row|global|none  row: color scaled within each row (default, matches
#                            pooled-lmer.R's own dv-heatmap-*.pdf); global: one scale
#                            across every row; none: raw (unscaled) estimates
#   --sign-flip=i_index,fluency_rating   rows to negate before coloring (default:
#                            SIGN_FLIP_DVS; --sign-flip=none disables flipping)
#   --include-vif-dropped    include "*_vif-dropped" refits (default: off, matching
#                            pooled-lmer.R's own figures)
#   --tag=smoke              read results/pooled-lmer/pooled_csw_dv_coefs_<tag>.csv
#                            instead of the untagged file, and suffix the output filename
#   --in=<path>              read this coefficients CSV instead of the --tag-resolved one
#   --out=<path>             write the plot here instead of the derived figures/ path
#   --width=<inches> / --height=<inches>   override the derived ggsave dimensions
#
#   --orient-by=<path|auto|none>   default: none (--sign-flip's static list is used, as
#                            always). Orients each cell's color per (scope, dv) using a
#                            behavior->accuracy fit's coefficient signs instead: blue always
#                            means "this intervention moved this behavior in the direction
#                            that predicts higher accuracy on THIS dataset" -- e.g.
#                            burstiness helps on Global MMLU but hurts on Global PIQA, which
#                            a single --sign-flip list can't represent. "auto" resolves to
#                            results/pooled-lmer/pooled_glmer_coefs_behavior_effect_on_accuracy_4_weekly_slideshow.csv
#                            (the coefficients behind behavior-forest-adjusted-en2xx_..._
#                            slideshow.pdf); any other value is a literal path to a
#                            pooled_glmer_coefs*.csv-shaped file. Overrides --sign-flip.
#                            A --coding=boundary fit works too: its cmi_w/fluency_w/...
#                            slopes orient the cmi/fluency_rating/... rows and each switch
#                            flag orients its own row (BOUNDARY_TERM_TO_DV). "auto" is a
#                            dropna fit, so a warning is raised if its coding differs from
#                            the DV CSV's -- pass the matching run's CSV explicitly.
#                            Cells whose orientation rests on a non-significant
#                            behavior->accuracy effect (p >= --orient-alpha) get a dagger
#                            appended to their significance stars; the subtitle shows the
#                            orienting fit's regression formula ("[dv] ~ [predictors]").
#   --orient-analysis=adjusted   which `analysis` rows of --orient-by's CSV define the
#                            per-(scope,dv) sign (default: "adjusted", not a _vif-dropped
#                            refit, which drops a different behavior per scope).
#   --orient-alpha=0.05      p-value threshold for the dagger mark above.
#   --orient-mt-variant=<v>  mt_variant to read from --orient-by (default: same as
#                            --mt-variant, since both fits are normally run together).
#
# Output: figures/pooled-lmer/heatmap-<mt-variant>[-rows-<rows>][-cols-<cols>][-<scale>]
# [-oriented][_<tag>].pdf 
#
# Example -- the default figure, re-rendered with a tighter cutoff's coefficients:
#   Rscript notebooks/pooled-lmer-heatmap.R --tag=stepvif --mt-variant=en2xx
#
# Example -- global (cross-metric) color scaling, no sign-flipping:
#   Rscript notebooks/pooled-lmer-heatmap.R --scale=global --sign-flip=none
#
# Example -- orient per dataset by the behavior->accuracy fit instead of the static
# --sign-flip list (figures/pooled-lmer/heatmap-en2xx-oriented.pdf):
#   Rscript notebooks/pooled-lmer-heatmap.R --orient-by=auto

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(stringr)
})

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())

# Selection/filter/naming helpers + heatmap_fill_values()/heatmap_row_factor()/
# heatmap_plot(); see notebooks/pooled-lmer-plot-helpers.R's header and
# tests/test-pooled-lmer-plot-helpers.R.
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))

results_dir <- file.path(repo_root, "results", "pooled-lmer")
fig_dir <- file.path(repo_root, "figures", "pooled-lmer")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

args <- parse_heatmap_args(commandArgs(trailingOnly = TRUE))
tag_suffix <- if (!is.null(args$tag) && nzchar(args$tag)) paste0("_", args$tag) else ""

coefs_path <- if (!is.null(args$in_path)) args$in_path else file.path(results_dir, paste0("pooled_csw_dv_coefs", tag_suffix, ".csv"))
if (!file.exists(coefs_path)) stop("Coefficients CSV not found: ", coefs_path, " -- has notebooks/pooled-lmer.R been run (with --tag='", args$tag, "' if set)?")
coefs_df <- read.csv(coefs_path, stringsAsFactors = FALSE)

if (isTRUE(args$list)) {
  cat("Fits available in", coefs_path, ":\n")
  print(available_fits(coefs_df), row.names = FALSE)
  quit(save = "no", status = 0)
}

sel <- resolve_heatmap_selection(coefs_df, args)
heat <- sel$df %>%
  filter(str_detect(term, "^condition")) %>%
  mutate(
    condition = sub("^condition", "", term),
    scope_label = factor(SCOPE_LABELS[scope], levels = unname(SCOPE_LABELS))
  )
if (nrow(heat) == 0) {
  stop("No rows remain for scale='", args$scale, "', cols='", args$cols, "' -- nothing to plot.")
}

# --orient-by: read a behavior->accuracy fit's coefficients and orient each cell's color
# per (scope, dv) instead of the static --sign-flip list. NULL (the default) leaves every
# existing invocation byte-identical.
orient_path <- resolve_orient_by_path(args$orient_by, results_dir)
orient_tbl <- NULL
orient_caption_info <- NULL
subtitle <- NULL
if (!is.null(orient_path)) {
  if (!file.exists(orient_path)) {
    stop("Orientation coefficients CSV not found: ", orient_path,
         " -- has notebooks/pooled-lmer.R been run to produce it (see --orient-by's header comment)?")
  }
  orient_coefs_df <- read.csv(orient_path, stringsAsFactors = FALSE)
  orient_mt_variant <- if (!is.null(args$orient_mt_variant) && nzchar(args$orient_mt_variant)) {
    args$orient_mt_variant
  } else {
    args$mt_variant
  }
  # Orienting boundary-coded DV rows by a dropna fit (or vice versa) compares a
  # within-CSW effect with a whole-sample one -- e.g. --orient-by=auto always resolves
  # to a dropna fit. Allowed, but flagged.
  if (!identical(coefs_coding(coefs_df), coefs_coding(orient_coefs_df))) {
    warning("--orient-by coefficients are ", coefs_coding(orient_coefs_df), "-coded but ", coefs_path,
            " is ", coefs_coding(coefs_df), "-coded -- pass --orient-by=<path> to a fit from the same --coding run.")
  }
  orient_tbl <- behavior_orientation(orient_coefs_df, mt_variant = orient_mt_variant,
                                     analysis = args$orient_analysis, alpha = args$orient_alpha)
  orient_caption_info <- list(analysis = args$orient_analysis, mt_variant = orient_mt_variant, alpha = args$orient_alpha)

  fit_summary_path <- orientation_fit_summary_path(orient_path)
  if (file.exists(fit_summary_path)) {
    fit_summary_df <- read.csv(fit_summary_path, stringsAsFactors = FALSE)
    subtitle <- orientation_formula_subtitle(fit_summary_df, orient_mt_variant, args$orient_analysis)
  } else {
    warning("Orientation fit-summary CSV not found (no formula subtitle drawn): ", fit_summary_path)
  }
}

heat <- heatmap_fill_values(heat, value_col = "estimate", row_col = sel$rows, p_col = "p.value",
                            scale = sel$scale, sign_flip = sel$sign_flip, orient = orient_tbl)
# A --coding=boundary CSV's CSW-metric rows are within-CSW fits (dv_fit_data()), so they
# get DV_LABELS_BOUNDARY's "(within CSW)" labels; a dropna CSV keeps DV_LABELS.
heat[[sel$rows]] <- heatmap_row_factor(heat[[sel$rows]], labels = heatmap_dv_labels(coefs_coding(coefs_df)))

label_col <- "sig"
if (!is.null(orient_tbl)) {
  heat$sig_label <- orientation_sig_labels(heat$sig, heat$benefit_ns)
  label_col <- "sig_label"
}

facet_col <- switch(sel$facet, scope = "scope_label", dv = sel$rows, "none" = NULL)

p <- heatmap_plot(
  heat,
  title = paste0("Effect of training intervention on code-switching behavior (", mt_title_label(args$mt_variant), ")"),
  caption = heatmap_caption(sel$scale, sel$sign_flip, orient_info = orient_caption_info),
  fill_label = HEATMAP_FILL_LABEL,
  x_col = "condition", y_col = sel$rows, fill_col = "fill_value", label_col = label_col,
  facet_col = facet_col, limits = heatmap_fill_limits(sel$scale), subtitle = subtitle
)

n_facets <- if (is.null(facet_col)) 1 else length(unique(heat[[facet_col]]))
geom <- heatmap_geometry(n_facets = n_facets, n_rows = length(unique(heat[[sel$rows]])))
width <- if (!is.null(args$width)) args$width else geom$width
height <- if (!is.null(args$height)) args$height else geom$height

out_path <- if (!is.null(args$out_path)) args$out_path else file.path(fig_dir, heatmap_output_basename(args))

device <- if (!is.null(orient_tbl)) grDevices::cairo_pdf else NULL
ggsave(out_path, plot = p, width = width, height = height, dpi = 300, limitsize = FALSE, device = device)
cat("Saved:", out_path, "\n")
cat("\nDone.\n")
