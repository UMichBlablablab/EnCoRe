#!/usr/bin/env Rscript
#
# Paper Figure 2 (taxonomy / CoRe corpus), recoded with the SFT output-analysis
# definitions used by notebooks/pooled-lmer.R --coding=boundary. This script sits
# alongside notebooks/lme-model-final-final.Rmd (the original Figure 2) and does not
# replace it. Differences from the Rmd:
#
#   - Input is taxonomy-lmer-recoded/ (scripts/recode_taxonomy_rows.py), not
#     taxonomy-lmer/. Metrics come from the fixed get_csw_metrics.py. Code-switching
#     within the reasoning (c_i = intra_reasoning_csw) is decided by instance-level LID,
#     with the monolingual override. Every trace is kept (about 5,780 rather than the
#     Rmd's 2,911 rows that survived drop_na on every metric and rating).
#   - Right panel: the SFT accuracy model, with the terms that don't exist here removed
#     (condition, train_exs and mt; every taxonomy trace is an untuned "Baseline"):
#       correct ~ dataset + model + switch_prompt_reasoning + switch_reasoning_answer +
#                 intra_reasoning_csw + empty_reasoning + c_i*z(metric)... +
#                 matrix_lang + (1 | language) + (1 | id)
#     Each metric is z-scored among code-switched traces and set to 0 elsewhere
#     (recode_boundary()). id is the question (taxonomy_question_id()). The model is
#     refit once with the worst VIF offender dropped, as pooled-lmer.R --vif-mode=once
#     does; both fits are written out, and the refit is the one plotted.
#   - Left panel: per-language means and shares (taxonomy_heatmap_summary()), one tile
#     per cell. The Rmd drew one tile per trace, so each of its cells showed the last
#     trace drawn.
#
# Run (CPU only, a few minutes):
#   Rscript notebooks/taxonomy-lmer-recoded.R
#   # MMLU ProX Lite re-scored data (scripts/rescore_mmlu_prox_taxonomy.py):
#   Rscript notebooks/taxonomy-lmer-recoded.R \
#       --in-dir=taxonomy-lmer-recoded-rescored --tag=rescored
# --tag=<t> appends _<t> to every output name below.
# Outputs. Each is written only if it doesn't already exist; nothing is overwritten.
# If the coefficient CSV already exists, it is read back and the model is not refit,
# so a re-run only re-plots.
#   results/taxonomy-lmer/taxonomy_glmer_coefs_boundary.csv
#   results/taxonomy-lmer/taxonomy_glmer_fit_summary_boundary.csv
#   results/taxonomy-lmer/taxonomy_heatmap_summary_boundary.csv
#   figures/taxonomy-lmer/taxonomy_behaviors_forest_boundary.pdf
#   figures/taxonomy-lmer/taxonomy_behaviors_heatmap_boundary.pdf
# (A first run also wrote figures/taxonomy-lmer/taxonomy_behaviors_boundary.pdf, where
# empty_reasoning's CI stretched the x-axis. It is superseded by the _forest_ file.)
#
# empty_reasoning stays in the model as a control but is not plotted: only 6 traces
# have an empty <think>, all of them incorrect, so its coefficient is quasi-separated
# (SE of about 1e4).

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

# --- Load + recode -----------------------------------------------------------------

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

# --- Right panel: accuracy model -----------------------------------------------------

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

# pooled-lmer.R --vif-mode=once: drop the single term choose_vif_drop_term() picks, refit.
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
  # The VIF refit when there is one, else the full model -- the same one pooled-lmer.R plots.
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

# --- Left panel: per-language summary heatmap ---------------------------------------

heat <- taxonomy_heatmap_summary(df)
if (!file.exists(out_files[["heat"]])) {
  write.csv(heat, out_files[["heat"]], row.names = FALSE)
  cat("Saved:", out_files[["heat"]], "\n")
}

# Paper style (resource-level panels, starred within-CSW rows); the same plot
# notebooks/taxonomy-heatmap-paper.R replots from the CSV above.
hp <- taxonomy_heatmap_plot(heat)
if (!file.exists(out_files[["heatmap"]])) {
  ggsave(out_files[["heatmap"]], plot = hp, width = 6.5, height = 3.6, device = cairo_pdf)
  cat("Saved:", out_files[["heatmap"]], "\n")
}
