#!/usr/bin/env Rscript
#
# Plots the average marginal effects (AMEs) of SFT condition on accuracy that
# notebooks/pooled-lmer.R writes to results/pooled-lmer/pooled_glmer_ames<tag>.csv
# (ames_for_fit() in pooled-lmer-helpers.R, from
# correct ~ dataset + model + condition + (1|language) + (1|id))..
#
# Unlike a log-odds coefficient, this is on the accuracy scale.
#
# Figures (figures/pooled-lmer/, or --out-dir):
#   ame-condition<_tag>.pdf                       overall AME per condition, by scope
#   ame-condition-by-language-heatmap<_tag>.pdf    condition x language heatmap, by scope
#   ame-condition-by-language<_tag>.pdf            same, as dodged points + CIs
#   ame-condition-by-model<_tag>.pdf               condition AMEs per base model, by scope
#   ame-condition-by-resource-interaction<_tag>.pdf   (--analysis=interaction only) per condition,
#                                                  Low- minus High/Mid-resource SFT effect + 95% CI,
#                                                  from pooled_glmer_resource_contrasts<_tag>.csv
# Existing figures are not overwritten unless --overwrite is passed.
#
# Run with the conda `r` env's Rscript (see notebooks/pooled-lmer.R's header):
#   Rscript notebooks/pooled-lmer-ames.R [flags]
#
# Flags (all optional):
#   --tag=ames          read pooled_glmer_ames_<tag>.csv and suffix figure names with it
#   --in=<path>         read this AMEs CSV instead of the --tag-resolved one
#   --out-dir=<dir>     write figures here (default: figures/pooled-lmer/)
#   --scopes=a,b        restrict to these scopes (pooled, global-mmlu, global-piqa)
#   --analysis=unadjusted|interaction   which fit's AMEs to plot (default: unadjusted).
#                       "interaction" = the --ames-interaction fit (condition:model +
#                       condition:language), whose by-group AMEs are group-specific SFT
#                       effects; its figure names get "-interaction" before the tag and its
#                       by-group captions quote pooled_glmer_interaction_tests<_tag>.csv.
#                       Unadjusted by-group figures are captioned as baseline-only.
#   --overwrite         replace figures that already exist

suppressPackageStartupMessages({
  library(ggplot2)
  library(stringr)
})

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))

args <- parse_forest_args(commandArgs(trailingOnly = TRUE), AME_DEFAULT_ARGS,
                          list_valued = "scopes", bare_flags = "overwrite")
tag_suffix <- if (!is.null(args$tag) && nzchar(args$tag)) paste0("_", args$tag) else ""
results_dir <- file.path(repo_root, "results", "pooled-lmer")
in_path <- if (!is.null(args$in_path)) args$in_path else file.path(results_dir, paste0("pooled_glmer_ames", tag_suffix, ".csv"))
fig_dir <- if (!is.null(args$out_dir)) args$out_dir else file.path(repo_root, "figures", "pooled-lmer")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

if (!file.exists(in_path)) stop("AMEs CSV not found: ", in_path, " -- run notebooks/pooled-lmer.R (without --skip-ames) first")
ames_df <- read.csv(in_path, stringsAsFactors = FALSE, check.names = FALSE)
if (!"analysis" %in% names(ames_df)) ames_df$analysis <- "unadjusted"
cat("Read", nrow(ames_df), "AME rows from", in_path, "\n")
analysis <- args$analysis
if (!analysis %in% c("unadjusted", "interaction")) stop("--analysis must be unadjusted or interaction, not '", analysis, "'")

tests_path <- file.path(dirname(in_path), sub("^pooled_glmer_ames", "pooled_glmer_interaction_tests", basename(in_path)))
int_tests <- if (analysis == "interaction" && file.exists(tests_path)) read.csv(tests_path, stringsAsFactors = FALSE) else NULL

save_plot <- function(p, name, width, height) {
  path <- file.path(fig_dir, name)
  if (file.exists(path) && !isTRUE(args$overwrite)) {
    cat("Exists, skipping (pass --overwrite to replace):", path, "\n")
    return(invisible(NULL))
  }
  ggsave(path, plot = p, width = width, height = height, limitsize = FALSE, device = grDevices::cairo_pdf)
  cat("Saved:", path, "\n")
}

has_block <- function(by) {
  any(ames_df$by == by & ames_df$analysis == analysis & (is.null(args$scopes) | ames_df$scope %in% args$scopes))
}
name_for <- function(by, kind = "forest") ame_output_basename(by, args$tag, kind = kind, analysis = analysis)
title_sfx <- if (analysis == "interaction") " [interaction fit]" else ""

# Overall AMEs, with the "(all)" rows printed as a table too.
if (has_block("(all)")) {
  d <- ame_plot_data(ames_df, "(all)", args$scopes, analysis = analysis)
  tbl <- d[order(d$scope, -as.integer(d$condition)), ]
  cat("\nOverall AMEs (", analysis, "; accuracy points vs. Base reasoning model):\n", sep = "")
  cat(sprintf("  %-12s %-62s %+6.1f [%+6.1f, %+6.1f]  %5.1f -> %5.1f\n", tbl$scope, tbl$condition,
              tbl$estimate_pp, tbl$conf.low_pp, tbl$conf.high_pp, tbl$p_ref_pp, tbl$p_focal_pp), sep = "")
  n_scope <- length(unique(d$scope))
  save_plot(ame_forest_plot(d, title = paste0("Effect of SFT condition on accuracy (average marginal effect)", title_sfx)),
            name_for("(all)"), width = 3.5 * n_scope + 3, height = 0.7 * length(unique(d$condition)) + 2)
}
if (!is.null(int_tests)) {
  cat("\nJoint Wald tests (interaction fit):\n")
  print(int_tests, row.names = FALSE, digits = 3)
}

if (has_block("language")) {
  d <- ame_plot_data(ames_df, "language", args$scopes, analysis = analysis)
  n_scope <- length(unique(d$scope))
  n_cond <- length(unique(d$condition))
  cap <- ame_group_caption(analysis, int_tests, group = "condition x language")
  ttl <- paste0("Effect of SFT condition on accuracy, by language (average marginal effect)", title_sfx)
  save_plot(ame_heatmap_plot(d, group_label = "Language", title = ttl, caption = cap), name_for("language", "heatmap"),
            width = 0.6 * length(unique(d$by_level)) * n_scope + 4, height = 0.6 * n_cond + 3)
  save_plot(ame_by_group_plot(d, group_label = "Language", title = ttl, caption = cap), name_for("language"),
            width = 3.5 * n_scope + 3, height = 1.1 * n_cond + 3)
}

if (has_block("model")) {
  d <- ame_plot_data(ames_df, "model", args$scopes, analysis = analysis)
  n_scope <- length(unique(d$scope))
  cap <- ame_group_caption(analysis, int_tests, group = "condition x model")
  ttl <- paste0("Effect of SFT condition on accuracy, by model (average marginal effect)", title_sfx)
  save_plot(ame_by_group_plot(d, group_label = "Model", title = ttl, caption = cap), name_for("model"),
            width = 3.5 * n_scope + 3, height = 0.9 * length(unique(d$condition)) + 3)
}

# --analysis=interaction: Low- vs. High/Mid-resource contrasts per condition, from
# pooled_glmer_resource_contrasts<_tag>.csv next to the AMEs CSV 
contrasts_path <- file.path(dirname(in_path), sub("^pooled_glmer_ames", "pooled_glmer_resource_contrasts", basename(in_path)))
if (analysis == "interaction" && file.exists(contrasts_path)) {
  contrasts_df <- read.csv(contrasts_path, stringsAsFactors = FALSE, check.names = FALSE)
  d <- resource_contrast_plot_data(contrasts_df, scale = "accuracy", scopes = args$scopes)
  n_scope <- length(unique(d$scope))
  save_plot(resource_contrast_forest_plot(d, caption = resource_contrast_caption(contrasts_df[contrasts_df$scope %in% d$scope, ])),
            name_for("resource"), width = 4.5 * n_scope + 3, height = 0.9 * length(unique(d$condition)) + 3.5)
} else if (analysis == "interaction") {
  cat("No resource contrasts CSV (", contrasts_path, ") -- skipping the resource-level figure.\n", sep = "")
}
