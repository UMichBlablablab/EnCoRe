prep_token_data <- function(df) {
  if (!"gen_tokens" %in% names(df) || anyNA(df$gen_tokens)) stop("Every row needs a gen_tokens count")
  base <- "Base reasoning model"
  df$condition <- factor(df$condition, levels = c(base, sort(setdiff(unique(as.character(df$condition)), base))))
  df$qid <- paste(as.character(df$dataset), df$id, sep = "::")
  for (v in c("model", "dataset", "language")) df[[v]] <- factor(df[[v]])
  df
}

fit_token_model <- function(d) {
  lme4::lmer(log1p(gen_tokens) ~ condition + dataset + model + (1 | language) + (1 | qid), data = d, REML = TRUE)
}

token_ratios <- function(fit) {
  co <- summary(fit)$coefficients
  terms <- grep("^condition", rownames(co), value = TRUE)
  b <- co[terms, "Estimate"]
  se <- co[terms, "Std. Error"]
  data.frame(condition = sub("^condition", "", terms), estimate_log = b, se_log = se,
             pct_change = 100 * (exp(b) - 1), pct_lo = 100 * (exp(b - 1.96 * se) - 1),
             pct_hi = 100 * (exp(b + 1.96 * se) - 1), p.value = 2 * pnorm(-abs(b / se)),
             stringsAsFactors = FALSE, row.names = NULL)
}
