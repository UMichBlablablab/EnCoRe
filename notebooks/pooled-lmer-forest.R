#!/usr/bin/env Rscript
#
# Standalone forest plot reader for the precomputed coefficient CSVs
# notebooks/pooled-lmer.R writes to results/pooled-lmer/. This script 
# reads pooled_glmer_coefs.csv (and pooled_csw_dv_coefs.csv for the CSW-metric-as-DV
# fits) and renders exactly one selected fit as a forest plot, with every fixed-effect
# term shown by default. This script can plot any of the 147 fits pooled-lmer.R
# produces in seconds.
#
# Run with the conda `r` env's Rscript (see notebooks/pooled-lmer.R's header for why):
#   Rscript notebooks/pooled-lmer-forest.R [flags]
#
# Flags (all optional; see notebooks/pooled-lmer-plot-helpers.R's FOREST_DEFAULT_ARGS):
#   --list                 print every fit present in the CSVs (scope, mt_variant,
#                          analysis, dv, formula, n_obs, converged, max_vif) and exit;
#                          ignores every other flag except --tag/--in
#   --scope=pooled          pooled | global-mmlu | global-piqa   (default: pooled)
#   --mt-variant=en2xx       en2xx | directional | mean_both | (none)   (default: en2xx;
#                            (none) is the only value valid for --analysis=unadjusted)
#   --analysis=adjusted      unadjusted | adjusted | adjusted_vif-dropped |
#                            dv:<metric> | dv:<metric>_vif-dropped   (default: adjusted)
#   --dv=cmi                 shorthand for --analysis=dv:cmi (or dv:cmi_vif-dropped via
#                            --analysis directly); one of the 7 CSW metrics
#   --terms=all              all | condition | behavior | csw | <regex over term>
#   --exp                    plot odds ratios (log10 x-axis, reference line at 1)
#                            instead of log-odds; refused for a --dv fit (gaussian)
#   --tag=smoke              read results/pooled-lmer/pooled_*_<tag>.csv instead of the
#                            untagged files, and suffix the output filename with it
#   --in=<path>              read this coefficients CSV instead of the --tag-resolved one
#   --out=<path>             write the plot here instead of the derived figures/ path
#   --width=<inches>         override the derived ggsave width
#   --height=<inches>        override the derived ggsave height
#
# Example: 
#   Rscript notebooks/pooled-lmer-forest.R \
#       --scope=pooled --mt-variant=en2xx --analysis=adjusted_vif-dropped

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(stringr)
})

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())

# Selection/filter/naming helpers + the shared forest_plot() plotting function; see
# notebooks/pooled-lmer-plot-helpers.R's header and tests/test-pooled-lmer-plot-helpers.R.
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))

results_dir <- file.path(repo_root, "results", "pooled-lmer")
fig_dir <- file.path(repo_root, "figures", "pooled-lmer")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

args <- parse_forest_args(commandArgs(trailingOnly = TRUE))
tag_suffix <- if (!is.null(args$tag) && nzchar(args$tag)) paste0("_", args$tag) else ""

sel <- resolve_selection(args)

coefs_csv_name <- if (sel$uses_dv_csv) "pooled_csw_dv_coefs" else "pooled_glmer_coefs"
summary_csv_name <- if (sel$uses_dv_csv) "pooled_csw_dv_fit_summary" else "pooled_lmer_fit_summary"
coefs_path <- if (!is.null(args$in_path)) args$in_path else file.path(results_dir, paste0(coefs_csv_name, tag_suffix, ".csv"))
summary_path <- file.path(results_dir, paste0(summary_csv_name, tag_suffix, ".csv"))

if (!file.exists(coefs_path)) stop("Coefficients CSV not found: ", coefs_path, " -- has notebooks/pooled-lmer.R been run (with --tag='", args$tag, "' if set)?")
coefs_df <- read.csv(coefs_path, stringsAsFactors = FALSE)

if (isTRUE(args$list)) {
  fits <- available_fits(coefs_df)
  if (file.exists(summary_path)) {
    summary_df <- read.csv(summary_path, stringsAsFactors = FALSE)
    join_cols <- intersect(c("scope", "mt_variant", "analysis", "dv"), names(fits))
    display_cols <- intersect(c("formula", "n_obs", "converged", "max_vif", "R2m", "R2c"), names(summary_df))
    fits <- fits %>% left_join(summary_df %>% select(all_of(join_cols), all_of(display_cols)), by = join_cols)
  }
  cat("Fits available in", coefs_path, ":\n")
  print(fits, row.names = FALSE)
  quit(save = "no", status = 0)
}

fit_df <- select_fit(coefs_df, sel$scope, sel$mt_variant, sel$analysis)
fit_df <- filter_terms(fit_df, args$terms)
if (nrow(fit_df) == 0) {
  stop("No terms remain after --terms='", args$terms, "' -- nothing to plot.")
}

subtitle <- NULL
if (file.exists(summary_path)) {
  summary_df <- read.csv(summary_path, stringsAsFactors = FALSE)
  hit <- summary_df$scope == sel$scope & summary_df$mt_variant == sel$mt_variant & summary_df$analysis == sel$analysis
  if (sel$uses_dv_csv) hit <- hit & summary_df$dv == sel$dv
  srow <- summary_df[hit, , drop = FALSE]
  if (nrow(srow) == 1) {
    subtitle <- str_wrap(paste0(srow$formula[1], "  (n = ", srow$n_obs[1], ")"), width = 90)
  }
}

fit_df <- fit_df %>% mutate(scope_label = factor(SCOPE_LABELS[scope], levels = unname(SCOPE_LABELS)))

xlab <- fit_xlab(sel, exp = args$exp)
if (isTRUE(args$exp)) {
  fit_df <- to_odds_ratio(fit_df)
}

p <- forest_plot(fit_df, fit_title(sel), xlab, subtitle = subtitle)
if (isTRUE(args$exp)) {
  p <- p + scale_x_log10() + geom_vline(xintercept = 1, linetype = "dashed", color = "red")
}

geom <- forest_geometry(nrow(fit_df))
width <- if (!is.null(args$width)) args$width else geom$width
height <- if (!is.null(args$height)) args$height else geom$height

out_path <- if (!is.null(args$out_path)) args$out_path else file.path(fig_dir, fit_output_basename(sel, args$terms, args$exp, args$tag))
ggsave(out_path, plot = p, width = width, height = height, dpi = 300, limitsize = FALSE)
cat("Saved:", out_path, "\n")
cat("\nDone.\n")
