#!/usr/bin/env Rscript
# Figure 2: regression of accuracy on code-switching behaviors in CoRe.
#   Rscript notebooks/taxonomy-lmer-recoded.R [--in-dir=taxonomy-lmer] [--tag=TAG]
# Writes results/taxonomy-lmer/*_<tag>.csv and figures/taxonomy-lmer/*_<tag>.pdf. Existing files are
# kept; if the coefficient CSV exists it is replotted, not refit.
suppressPackageStartupMessages({
  library(broom.mixed)
  library(car)
  library(dplyr)
  library(ggplot2)
  library(jsonlite)
  library(lme4)
  library(stringr)
})

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))

args <- parse_taxonomy_args(commandArgs(trailingOnly = TRUE))
in_dir <- if (startsWith(args$in_dir, "/")) args$in_dir else file.path(repo_root, args$in_dir)
results_dir <- file.path(repo_root, "results", "taxonomy-lmer")
fig_dir <- file.path(repo_root, "figures", "taxonomy-lmer")
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

out_files <- c(
  coefs = file.path(results_dir, taxonomy_output_name("taxonomy_glmer_coefs_boundary", "csv", args$tag)),
  summary = file.path(results_dir, taxonomy_output_name("taxonomy_glmer_fit_summary_boundary", "csv", args$tag)),
  heat = file.path(results_dir, taxonomy_output_name("taxonomy_heatmap_summary_boundary", "csv", args$tag)),
  forest = file.path(fig_dir, taxonomy_output_name("taxonomy_behaviors_forest_boundary", "pdf", args$tag)),
  heatmap = file.path(fig_dir, taxonomy_output_name("taxonomy_behaviors_heatmap_boundary", "pdf", args$tag))
)
existing <- out_files[file.exists(out_files)]
if (length(existing) == length(out_files)) {
  cat("All outputs already exist; nothing to do.\n")
  quit(save = "no")
}
if (length(existing) > 0) cat("Keeping existing outputs (not overwritten):", paste(existing, collapse = ", "), "\n")

files <- sort(list.files(in_dir, pattern = "-scored-lmer\\.jsonl$", full.names = TRUE))
if (length(files) == 0) stop("no recoded files in ", in_dir, " -- run scripts/recode_taxonomy_rows.py first")
df <- bind_rows(lapply(files, function(f) {
  d <- read_jsonl_flat(f)
  d$content <- NULL
  d$instance_lid <- as.character(d$instance_lid)
  d
}))
df <- prepare_taxonomy_df(df)
df <- recode_boundary(df)
df <- derive_matrix_lang(df)
cat(sprintf("Loaded %d traces from %d files (%d languages, %d models, %d questions)\n",
            nrow(df), length(files), length(unique(df$language)), nlevels(df$model), length(unique(df$id))))
cat(sprintf("intra_reasoning_csw = %.1f%%, switch_prompt_reasoning = %.1f%%, switch_reasoning_answer = %.1f%%\n",
            100 * mean(df$intra_reasoning_csw), 100 * mean(df$switch_prompt_reasoning),
            100 * mean(df$switch_reasoning_answer)))

FOREST_EXCLUDE_TERMS <- "empty_reasoning"

if (file.exists(out_files[["coefs"]])) {
  cat("Reading existing", out_files[["coefs"]], "(not refitting)\n")
  coefs <- read.csv(out_files[["coefs"]], stringsAsFactors = FALSE)
} else {
predictors <- TAXONOMY_BOUNDARY_PREDICTORS
if (matrix_lang_qualifies(df, "taxonomy")) predictors <- c(predictors, "matrix_lang")
fi <- build_formula(DEFAULT_DV, predictors, DEFAULT_GROUPS, df)
if (length(fi$dropped) > 0) cat("auto-dropped:", paste(fi$dropped, collapse = "; "), "\n")
cat("formula:", fi$formula_str, "\n")

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
fit_fn <- function(f) glmer(f, data = df, family = binomial(link = "logit"), control = GLMER_CONTROL)

vif_info_of <- function(model) {
  vif_out <- tryCatch(car::vif(model), error = function(e) { cat("  VIF skipped:", conditionMessage(e), "\n"); NULL })
  if (!is.null(vif_out)) print(vif_out)
  summarize_vif(vif_out, VIF_THRESHOLD)
}

tidy_fit <- function(model, analysis, fi, vif_info) {
  tidy(model, effects = "fixed", conf.int = TRUE, conf.level = 0.95) %>%
    filter(term != "(Intercept)") %>%
    mutate(analysis = analysis, formula = fi$formula_str, n = nobs(model),
           vif = unname(vif_info$values[term]))
}

model <- fit_fn(fi$formula)
print(summary(model))
vif_info <- vif_info_of(model)
fits <- list(list(model = model, fi = fi, vif = vif_info, analysis = "adjusted"))

drop_term <- choose_vif_drop_term(vif_info, fi$kept_fixed)
if (!is.na(drop_term)) {
  cat(sprintf("VIF (%s) > %.2f flagged: %s -- refitting without '%s'\n",
              vif_info$rule, vif_info$threshold, vif_info$flagged_str, drop_term))
  kept <- setdiff(fi$kept_fixed, drop_term)
  fi2 <- list(formula_str = format_formula(DEFAULT_DV, kept, fi$kept_groups), kept_fixed = kept,
              kept_groups = fi$kept_groups)
  fi2$formula <- as.formula(fi2$formula_str)
  model2 <- fit_fn(fi2$formula)
  print(summary(model2))
  fits[[2]] <- list(model = model2, fi = fi2, vif = vif_info_of(model2), analysis = "adjusted_vif-dropped")
}

coefs <- bind_rows(lapply(fits, function(x) tidy_fit(x$model, x$analysis, x$fi, x$vif)))
fit_summary <- bind_rows(lapply(fits, function(x) data.frame(
  analysis = x$analysis, formula = x$fi$formula_str, n = nobs(x$model),
  n_language = length(unique(df$language)), n_id = length(unique(df$id)),
  AIC = AIC(x$model), vif_rule = x$vif$rule, vif_threshold = x$vif$threshold,
  vif_flagged = x$vif$flagged_str, stringsAsFactors = FALSE
)))
write.csv(coefs, out_files[["coefs"]], row.names = FALSE)
cat("Saved:", out_files[["coefs"]], "\n")
if (!file.exists(out_files[["summary"]])) {
  write.csv(fit_summary, out_files[["summary"]], row.names = FALSE)
  cat("Saved:", out_files[["summary"]], "\n")
}
}

if (!file.exists(out_files[["forest"]])) {
  plotted_analysis <- if ("adjusted_vif-dropped" %in% coefs$analysis) "adjusted_vif-dropped" else "adjusted"
  behavior <- coefs %>%
    filter(analysis == plotted_analysis,
           term %in% setdiff(c(BOUNDARY_TERMS, names(MATRIX_TERM_TO_DV)), FOREST_EXCLUDE_TERMS)) %>%
    mutate(scope_label = "Taxonomy corpus (CoRe)")
  p <- forest_plot(behavior, "Code-switching behaviors and accuracy (taxonomy corpus)", LOG_ODDS_XLAB,
                   subtitle = sprintf("n = %d; %s", behavior$n[1], plotted_analysis))
  ggsave(out_files[["forest"]], plot = p, width = 8, height = 6, dpi = 300)
  cat("Saved:", out_files[["forest"]], "\n")
}

heat <- taxonomy_heatmap_summary(df)
if (!file.exists(out_files[["heat"]])) {
  write.csv(heat, out_files[["heat"]], row.names = FALSE)
  cat("Saved:", out_files[["heat"]], "\n")
}

hp <- taxonomy_heatmap_plot(heat)
if (!file.exists(out_files[["heatmap"]])) {
  ggsave(out_files[["heatmap"]], plot = hp, width = 6.5, height = 3.6, device = cairo_pdf)
  cat("Saved:", out_files[["heatmap"]], "\n")
}
