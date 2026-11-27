# Helpers for notebooks/paper-effect-mediation-4panel.R
# Requires paper_condition_short() (paper-heatmap-helpers.R)

# "conditionFine-tune to perform machine translation" -> "Machine translation".
.paper_task_label <- function(term) paper_condition_short(sub("^condition", "", term))

.paper_sig <- function(lo, hi) lo > 0 | hi < 0

# Low resource languages - High/Mid resource languages difference in each SFT task's accuracy gain, 
# in percentage points:
# `contrasts_df` is results/pooled-lmer/pooled_glmer_resource_contrasts_<tag>.csv. Keeps one
# scope x analysis on `scale`, drops the "(joint)" test row. Returns term, task (short
# label), estimate, conf.low, conf.high (all x100) and sig (interval excludes 0).
paper_resource_contrast_by_task <- function(contrasts_df, scope = "pooled", analysis = "interaction",
                                            scale = "accuracy") {
  d <- contrasts_df[contrasts_df$scope == scope & contrasts_df$analysis == analysis &
                      contrasts_df$scale == scale & contrasts_df$term != "(joint)", , drop = FALSE]
  if (!nrow(d)) stop("No rows for scope '", scope, "', analysis '", analysis, "', scale '", scale, "'")
  out <- data.frame(term = d$term, task = .paper_task_label(d$term), estimate = 100 * d$estimate,
                    conf.low = 100 * d$conf.low, conf.high = 100 * d$conf.high, stringsAsFactors = FALSE)
  out$sig <- .paper_sig(out$conf.low, out$conf.high)
  out
}

# ACME (the part of an SFT task's effect on accuracy predicted by the code-switching
# behaviors), in percentage points: `mediation_df` is
# results/pooled-lmer/pooled_glmer_mediation_<tag>.csv. With by = "(all)" returns one row per
# task (or only `term`, if given); with by = "language" / "model" returns one row per level
# of that grouping for the single task `term`. The interval is the cluster-bootstrap one
# (boot.conf.*) when every kept row has it, otherwise the delta-method one (conf.*); the
# `interval` column says which. Returns by_level, term, task, estimate, conf.low, conf.high
# (all x100), interval and sig (interval excludes 0).
paper_acme <- function(mediation_df, by = "(all)", term = NULL, scope = "pooled") {
  if (by != "(all)" && is.null(term)) stop("Pass the task `term` to show when by = '", by, "'")
  keep <- mediation_df$scope == scope & mediation_df$effect == "ACME" & mediation_df$by == by
  if (!is.null(term)) keep <- keep & mediation_df$term %in% term
  d <- mediation_df[keep, , drop = FALSE]
  if (!nrow(d)) stop("No rows for scope '", scope, "', by '", by, "'", if (!is.null(term)) paste0(", term '", term, "'"))
  boot <- !anyNA(d$boot.conf.low) && !anyNA(d$boot.conf.high)
  lo <- if (boot) d$boot.conf.low else d$conf.low
  hi <- if (boot) d$boot.conf.high else d$conf.high
  out <- data.frame(by_level = d$by_level, term = d$term, task = .paper_task_label(d$term),
                    estimate = 100 * d$estimate, conf.low = 100 * lo, conf.high = 100 * hi,
                    interval = if (boot) "bootstrap" else "delta", stringsAsFactors = FALSE)
  out$sig <- .paper_sig(out$conf.low, out$conf.high)
  out
}

# Display order of the tasks (first = top): by descending Low - High/Mid contrast.
# `contrast` and `acme` are the outputs of paper_resource_contrast_by_task() and
# paper_acme()
paper_task_order <- function(contrast, acme) {
  unmatched <- union(setdiff(contrast$task, acme$task), setdiff(acme$task, contrast$task))
  if (length(unmatched)) stop("Task(s) not in both the contrast and the ACME rows: ", paste(unmatched, collapse = ", "))
  contrast$task[order(-contrast$estimate)]
}

# Default figure filename, e.g. "effect-mediation-4panel_ames-resource_mediation-boot500.pdf".
paper_effect_mediation_out_name <- function(contrasts_tag, mediation_tag) {
  tags <- c(contrasts_tag, mediation_tag)
  tags <- tags[nzchar(tags)]
  paste0(paste(c("effect-mediation-4panel", tags), collapse = "_"), ".pdf")
}
