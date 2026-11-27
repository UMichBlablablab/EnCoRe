# Helper functions for notebooks/paper-accuracy-by-language.R.

PAPER_ACC_CONDITIONS <- c("baseline", "mt")

# Wilson score interval for k successes out of n (same as prop.test(correct = FALSE)).
wilson_ci <- function(k, n, conf = 0.95) {
  z <- stats::qnorm(1 - (1 - conf) / 2)
  p <- k / n
  centre <- (p + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
  list(lo = centre - half, hi = centre + half)
}

# Raw accuracy per language x condition, pooled over models: `acc_df` is
# results/accuracy-appendix/accuracy_by_cell.csv (one row per dataset x condition x
# language x model, with n and n_correct). Sums n and n_correct over models within
# `dataset` and recomputes the Wilson interval. Returns language, condition (factor in
# `conditions` order), n, n_correct, acc, acc_lo, acc_hi.
paper_accuracy_by_language <- function(acc_df, dataset = "global-mmlu", conditions = PAPER_ACC_CONDITIONS) {
  d <- acc_df[acc_df$dataset == dataset & acc_df$condition %in% conditions, , drop = FALSE]
  if (!nrow(d)) stop("No rows for dataset '", dataset, "' and conditions ", paste(conditions, collapse = ", "))
  incomplete <- names(which(tapply(d$condition, d$language, function(x) !all(conditions %in% x))))
  if (length(incomplete)) {
    stop("Language(s) missing one of the conditions (", paste(conditions, collapse = ", "), "): ",
         paste(incomplete, collapse = ", "))
  }
  out <- stats::aggregate(cbind(n, n_correct) ~ language + condition, data = d, FUN = sum)
  out$acc <- out$n_correct / out$n
  ci <- wilson_ci(out$n_correct, out$n)
  out$acc_lo <- ci$lo
  out$acc_hi <- ci$hi
  out$condition <- factor(out$condition, levels = conditions)
  out <- out[order(out$language, out$condition), ]
  rownames(out) <- NULL
  out
}

PAPER_MT_TERM <- "conditionFine-tune to perform machine translation"

# Model-based gain of one SFT task over the base model per language, in percentage points:
# `ames_df` is results/pooled-lmer/pooled_glmer_ames_<tag>.csv (average marginal effects on
# the accuracy scale, written by notebooks/pooled-lmer.R). Keeps the by-language rows of one
# scope x analysis x term. Returns language, estimate, conf.low, conf.high (all x100) and
# sig (TRUE when the interval excludes 0).
paper_gain_by_language <- function(ames_df, scope = "pooled", analysis = "interaction", term = PAPER_MT_TERM) {
  d <- ames_df[ames_df$scope == scope & ames_df$analysis == analysis &
                 ames_df$by == "language" & ames_df$term == term, , drop = FALSE]
  if (!nrow(d)) stop("No rows for scope '", scope, "', analysis '", analysis, "', term '", term, "'")
  out <- data.frame(language = d$by_level, estimate = 100 * d$estimate,
                    conf.low = 100 * d$conf.low, conf.high = 100 * d$conf.high,
                    stringsAsFactors = FALSE)
  out$sig <- out$conf.low > 0 | out$conf.high < 0
  out
}

# Low vs. High/Mid resource split
PAPER_RESOURCE_SPLIT <- c(am = "Low", ig = "Low", sw = "Low", yo = "Low",
                          hi = "High/Mid", id = "High/Mid", ms = "High/Mid")
PAPER_RESOURCE_GROUPS <- c("Low", "High/Mid")

PAPER_LANGUAGE_NAMES <- c(am = "Amharic", ig = "Igbo", sw = "Swahili", yo = "Yoruba",
                          hi = "Hindi", id = "Indonesian", ms = "Malay")

.check_languages <- function(lang, known) {
  bad <- setdiff(lang, names(known))
  if (length(bad)) stop("Unknown language code(s): ", paste(bad, collapse = ", "))
}

# Resource group of each language code, as a factor (Low, High/Mid).
paper_resource_group <- function(lang) {
  lang <- as.character(lang)
  .check_languages(lang, PAPER_RESOURCE_SPLIT)
  factor(unname(PAPER_RESOURCE_SPLIT[lang]), levels = PAPER_RESOURCE_GROUPS)
}

# Readable name of each language code.
paper_language_label <- function(lang) {
  lang <- as.character(lang)
  .check_languages(lang, PAPER_LANGUAGE_NAMES)
  unname(PAPER_LANGUAGE_NAMES[lang])
}

# Display order of `lang`: Low before High/Mid, and by descending `gain` within a group.
paper_language_order <- function(lang, gain) {
  lang <- as.character(lang)
  lang[order(paper_resource_group(lang), -gain)]
}

PAPER_ACC_VARIANTS <- c("raw", "gain", "both")

# Default figure filename, e.g. "accuracy-by-language-raw_ames-resource.pdf".
paper_accuracy_by_language_out_name <- function(variant, tag) {
  if (!variant %in% PAPER_ACC_VARIANTS) {
    stop("Unknown variant '", variant, "' (expected one of ", paste(PAPER_ACC_VARIANTS, collapse = ", "), ")")
  }
  suffix <- if (nzchar(tag)) paste0("_", tag) else ""
  paste0("accuracy-by-language-", variant, suffix, ".pdf")
}
