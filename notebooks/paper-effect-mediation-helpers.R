PAPER_MT_TERM <- "conditionFine-tune to perform machine translation"
PAPER_LANGUAGE_NAMES <- c(am = "Amharic", ig = "Igbo", sw = "Swahili", yo = "Yoruba",
                          ms = "Malay", id = "Indonesian", hi = "Hindi")
PAPER_RESOURCE_LEVEL <- c(am = "Low", ig = "Low", sw = "Low", yo = "Low",
                          ms = "Mid", id = "Mid", hi = "High")
PAPER_TASK_NAMES <- c(
  "Fine-tune to perform machine translation" = "Open-domain MT",
  "Fine-tune to translate reasoning prompts into English" = "Reasoning prompt translation",
  "Fine-tune to perform native-language reasoning" = "Native reasoning",
  "Fine-tune for reasoning in English" = "English reasoning",
  "Fine-tune to perform strategically code-switched reasoning" = "Strategic code-switching",
  "Fine-tune to perform synthetically code-switched reasoning" = "Synthetic code-switching"
)

.paper_task_label <- function(term) {
  condition <- sub("^condition", "", term)
  if (!all(condition %in% names(PAPER_TASK_NAMES))) stop("Unknown SFT task: ", paste(condition, collapse = ", "))
  unname(PAPER_TASK_NAMES[condition])
}

.paper_sig <- function(lo, hi) lo > 0 | hi < 0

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

paper_token_change <- function(token_df) {
  data.frame(task = .paper_task_label(token_df$condition), estimate = token_df$pct_change,
             conf.low = token_df$pct_lo, conf.high = token_df$pct_hi,
             sig = .paper_sig(token_df$pct_lo, token_df$pct_hi), stringsAsFactors = FALSE)
}

paper_task_order <- function(acme, tokens) {
  if (!setequal(acme$task, tokens$task)) stop("Task(s) missing from the ACME or the token rows")
  acme$task[order(-acme$estimate)]
}

.lookup_language <- function(lang, table) {
  lang <- as.character(lang)
  bad <- setdiff(lang, names(table))
  if (length(bad)) stop("Unknown language code(s): ", paste(bad, collapse = ", "))
  unname(table[lang])
}

paper_language_label <- function(lang) .lookup_language(lang, PAPER_LANGUAGE_NAMES)

paper_resource_group <- function(lang) {
  factor(.lookup_language(lang, PAPER_RESOURCE_LEVEL), levels = c("Low", "Mid", "High"))
}
