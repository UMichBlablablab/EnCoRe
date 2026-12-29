#!/usr/bin/env Rscript
# Mixed-effects models on the pooled Global MMLU + Global PIQA evaluation outputs.
# Writes results/pooled-lmer/*_<tag>.csv and figures/pooled-lmer/*_<tag>.pdf.
#   Rscript notebooks/pooled-lmer.R [flags]        (the README lists the commands behind the paper)
#
# Data
#   --mmlu-dir=DIR --piqa-dir=DIR      evaluation outputs (see shell/fetch-encore.sh)
#   --coding=dropna|boundary           boundary keeps rows without code-switching (paper setting)
#   --datasets= --models= --languages= --conditions=   comma-separated subsets
#   --scopes=pooled,global-mmlu,global-piqa
# Model terms
#   --mt-variant=en2xx|directional|mean_both|none|all
#   --train-exs=log1p|raw              --normalize=auto|none
#   --include-matrix-lang              --dv=correct
#   --predictors=a,b  --groups=language,id  --add-covariates=a,b  --drop-covariates=a,b
#   --dv-models=a,b                    outcomes for the SFT task -> behavior models
#   --vif-cutoff=4  --vif-mode=off|once|step   refits after a VIF drop get the suffix _vif-dropped
#   --family=auto|binomial|gaussian    --fast-glmer (nAGQ=0)
# What to fit
#   --skip-unadjusted --skip-adjusted --skip-dv-models --skip-ames --skip-r2 --ames-interaction
#   --mediation  --mediation-boot=B    mediation analysis; needs --drop-covariates=train_exs
# Running
#   --tag=LABEL                        suffix of every output file; an existing tag is overwritten
#   --cores=N  --save-models=DIR  --reuse-models  --print-formulas (print the models and exit)
#
# Smoke test (under a minute):
#   Rscript notebooks/pooled-lmer.R --models=Qwen/Qwen3-8B --languages=id,sw,yo --mt-variant=en2xx --tag=smoke
repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
script_dir <- tryCatch(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))),
                       error = function(e) file.path(repo_root, "notebooks"))

source(file.path(script_dir, "pooled-lmer-helpers.R"))

source(file.path(script_dir, "pooled-lmer-plot-helpers.R"))

args <- parse_args(commandArgs(trailingOnly = TRUE), DEFAULT_ARGS)
cat("Resolved arguments:\n")
str(args)

if (isTRUE(args$print_formulas)) {
  cat("\n", paste(preview_formulas(args), collapse = "\n"), "\n", sep = "")
  quit(save = "no", status = 0)
}

suppressPackageStartupMessages({
  library(broom.mixed)
  library(car)
  library(dplyr)
  library(ggplot2)
  library(jsonlite)
  library(lme4)
  library(lmerTest)
  library(stringr)
  library(tidyr)
})

tag_suffix <- if (!is.null(args$tag) && nzchar(args$tag)) paste0("_", args$tag) else ""

fig_dir <- file.path(repo_root, "figures", "pooled-lmer")
results_dir <- file.path(repo_root, "results", "pooled-lmer")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(results_dir, showWarnings = FALSE, recursive = TRUE)
assert_no_saved_models(args$save_models, args$tag, reuse = args$reuse_models)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LMER_CONTROL <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

mmlu_dir <- if (!is.null(args$mmlu_dir) && nzchar(args$mmlu_dir)) {
  if (startsWith(args$mmlu_dir, "/")) args$mmlu_dir else file.path(repo_root, args$mmlu_dir)
} else {
  file.path(repo_root, "postprocessed-results-test")
}

piqa_dir <- if (!is.null(args$piqa_dir) && nzchar(args$piqa_dir)) {
  if (startsWith(args$piqa_dir, "/")) args$piqa_dir else file.path(repo_root, args$piqa_dir)
} else {
  file.path(repo_root, "postprocessed-results-global-piqa-nonparallel")
}

DATASET_DIRS <- list(
  "global-mmlu" = mmlu_dir,
  "global-piqa" = piqa_dir
)

datasets_to_load <- intersect(names(DATASET_DIRS), args$datasets)
if (length(datasets_to_load) == 0) {
  stop("--datasets matched none of: ", paste(names(DATASET_DIRS), collapse = ", "))
}

raw_parts <- list()
for (ds in datasets_to_load) {
  d <- DATASET_DIRS[[ds]]
  if (!dir.exists(d)) stop("Could not find ", d, " for dataset '", ds, "'.")
  files <- list.files(d, pattern = "\\.jsonl$", full.names = TRUE)
  cat("Loading", length(files), "files for dataset '", ds, "' from", d, "\n")
  part <- lapply(files, read_jsonl_flat) %>% bind_rows()
  part$content <- NULL
  part$dataset <- ds
  cat("  ->", nrow(part), "rows\n")
  raw_parts[[ds]] <- part
}
raw_df <- bind_rows(raw_parts)
cat("Total rows loaded:", nrow(raw_df), "\n")

if (!is.null(args$models)) {
  bad <- setdiff(args$models, unique(raw_df$model))
  if (length(bad) > 0) cat("Warning: --models value(s) not present in data:", paste(bad, collapse = "; "), "\n")
  raw_df <- raw_df %>% filter(model %in% args$models)
}
if (!is.null(args$languages)) {
  bad <- setdiff(args$languages, unique(raw_df$language))
  if (length(bad) > 0) cat("Warning: --languages value(s) not present in data:", paste(bad, collapse = "; "), "\n")
  raw_df <- raw_df %>% filter(language %in% args$languages)
}
if (!is.null(args$conditions)) {
  bad <- setdiff(args$conditions, unique(raw_df$condition))
  if (length(bad) > 0) cat("Warning: --conditions value(s) not present in data:", paste(bad, collapse = "; "), "\n")
  raw_df <- raw_df %>% filter(condition %in% args$conditions)
}
cat("Rows after --models/--languages/--conditions filters:", nrow(raw_df), "\n")
if (nrow(raw_df) == 0) stop("No rows remain after subsetting -- check --models/--languages/--conditions.")

mt_quality <- read.csv(file.path(repo_root, "data", "mt_quality.csv"), comment.char = "#", stringsAsFactors = FALSE)

diff_tbl <- raw_df %>%
  distinct(language, mt_old = mt) %>%
  left_join(mt_quality %>% select(language, mt_en2xx), by = "language") %>%
  mutate(changed = abs(mt_old - mt_en2xx) > 1e-9)

cat("\nMT-quality join: comparing existing `mt` field (baked in at prep_lmer_data.py\n")
cat("time) against data/mt_quality.csv's mt_en2xx column, per language:\n")
print(diff_tbl)
if (any(diff_tbl$changed)) {
  cat("Corrected", sum(diff_tbl$changed), "language(s) vs the in-file `mt` value:\n")
  print(diff_tbl %>% filter(changed))
} else {
  cat("No corrections vs the in-file `mt` value for the languages present.\n")
}

raw_df <- raw_df %>%
  select(-mt) %>%
  left_join(mt_quality %>% select(language, mt_en2xx, mt_xx2en, mt_mean), by = "language")

if (any(is.na(raw_df$mt_en2xx))) {
  missing_langs <- unique(raw_df$language[is.na(raw_df$mt_en2xx)])
  stop("data/mt_quality.csv has no row for language(s): ", paste(missing_langs, collapse = ", "))
}

raw_df$mt_directional <- raw_df$mt_en2xx

bad_mt_condition <- setdiff(unique(raw_df$condition), names(MT_APPLIED))
if (length(bad_mt_condition) > 0) {
  stop("condition value(s) missing from MT_APPLIED: ", paste(bad_mt_condition, collapse = "; "))
}

if ("mt_used" %in% names(raw_df)) {
  mismatch <- raw_df %>%
    distinct(condition, mt_used) %>%
    mutate(expected = MT_APPLIED[as.character(condition)]) %>%
    filter(is.na(mt_used) | mt_used != expected)
  if (nrow(mismatch) > 0) {
    cat("Warning: MT_APPLIED disagrees with the postprocessed `mt_used` field for:\n")
    print(mismatch)
  }
}

bad_condition <- setdiff(unique(raw_df$condition), CONDITION_LEVELS)
if (length(bad_condition) > 0) {
  stop("condition value(s) not in CONDITION_LEVELS: ", paste(bad_condition, collapse = "; "))
}
bad_model <- setdiff(unique(raw_df$model), MODEL_LEVELS)
if (length(bad_model) > 0) {
  stop("model value(s) not in MODEL_LEVELS: ", paste(bad_model, collapse = "; "))
}

raw_df$condition <- factor(raw_df$condition, levels = CONDITION_LEVELS)
raw_df$model <- factor(raw_df$model, levels = MODEL_LEVELS)
raw_df$dataset <- factor(raw_df$dataset, levels = DATASET_LEVELS)
raw_df$language <- as.factor(raw_df$language)
raw_df$id <- as.factor(paste(as.character(raw_df$dataset), raw_df$id, sep = "::"))

raw_df$train_exs <- if (identical(args$train_exs, "log1p")) log1p(raw_df$train_exs) else raw_df$train_exs

cat("\nCondition x language coverage after subsetting:\n")
print(table(raw_df$condition, raw_df$language, useNA = "ifany"))

compute_vif_info <- function(model, cutoff = VIF_THRESHOLD) {
  vif_out <- tryCatch(car::vif(model), error = function(e) {
    cat("  VIF skipped:", conditionMessage(e), "\n"); NULL
  })
  if (!is.null(vif_out)) print(vif_out)
  summarize_vif(vif_out, cutoff)
}

.r2_warned <- FALSE
compute_r2 <- function(model, enabled = TRUE) {
  if (!enabled) return(parse_r2(NULL))
  if (!requireNamespace("MuMIn", quietly = TRUE)) {
    if (!.r2_warned) {
      warning("MuMIn is not installed -- R2m/R2c will be NA. Install with: ",
              "install.packages('MuMIn', repos='https://cloud.r-project.org')")
      .r2_warned <<- TRUE
    }
    return(parse_r2(NULL))
  }
  r2_out <- tryCatch(
    suppressWarnings(suppressMessages(MuMIn::r.squaredGLMM(model))),
    error = function(e) { cat("  R2 skipped:", conditionMessage(e), "\n"); NULL }
  )
  parse_r2(r2_out)
}

fit_diagnostics <- function(model, formula_info, scope, mt_variant, analysis,
                            vif_info = NULL, r2 = NULL, vif_mode = "once",
                            normalize = "auto", zscored = character(0),
                            vif_dropped_terms = "") {
  if (is.null(vif_info)) vif_info <- compute_vif_info(model)
  if (is.null(r2)) r2 <- parse_r2(NULL)
  re <- tryCatch(ranef(model), error = function(e) NULL)
  n_group_levels <- function(g) if (!is.null(re) && g %in% names(re)) nrow(re[[g]]) else NA_integer_
  conv_msgs <- model@optinfo$conv$lme4$messages
  data.frame(
    scope = scope,
    mt_variant = ifelse(is.na(mt_variant), "(none)", mt_variant),
    analysis = analysis,
    formula = formula_info$formula_str,
    dropped_terms = paste(formula_info$dropped, collapse = "; "),
    n_obs = nobs(model),
    n_language_groups = n_group_levels("language"),
    n_id_groups = n_group_levels("id"),
    converged = is.null(conv_msgs),
    singular = isSingular(model),
    AIC = AIC(model),
    BIC = BIC(model),
    max_vif = vif_info$max_vif,
    vif_flagged = vif_info$flagged_str,
    vif_rule = ifelse(is.na(vif_info$rule), "", vif_info$rule),
    vif_cutoff = vif_info$cutoff,
    vif_threshold = vif_info$threshold,
    vif_mode = vif_mode,
    vif_dropped_terms = vif_dropped_terms,
    R2m = r2$R2m,
    R2c = r2$R2c,
    r2_variant = r2$r2_variant,
    normalize = normalize,
    zscored_terms = paste(zscored, collapse = "; "),
    stringsAsFactors = FALSE
  )
}

maybe_refit_dropping_vif <- function(model, formula_info, dv, fit_fn, scope, mt_variant, analysis,
                                     cutoff = VIF_THRESHOLD, mode = "once", vif_info = NULL) {
  if (identical(mode, "off")) return(NULL)
  if (is.null(vif_info)) vif_info <- compute_vif_info(model, cutoff)
  if (length(vif_info$flagged) == 0) return(NULL)

  mt_label <- ifelse(is.na(mt_variant), "(none)", mt_variant)
  cat(sprintf(
    "\n[ %s / %s / %s ] VIF (%s) > %.2f flagged: %s\n",
    scope, mt_label, analysis, vif_info$rule, vif_info$threshold, vif_info$flagged_str
  ))

  current_fi <- formula_info
  current_model <- model
  current_vif <- vif_info
  dropped_terms <- character(0)
  dropped_values <- numeric(0)
  max_iterations <- length(formula_info$kept_fixed)

  repeat {
    term <- choose_vif_drop_term(current_vif, current_fi$kept_fixed)
    if (is.na(term)) break
    remaining_fixed <- setdiff(current_fi$kept_fixed, term)
    if (length(remaining_fixed) == 0) {
      cat("  cannot drop '", term, "' -- no fixed terms would remain; skipping refit.\n", sep = "")
      break
    }
    cat("  refitting with '", term, "' dropped (VIF ", sprintf("%.2f", current_vif$values[[term]]), ")...\n", sep = "")

    rhs <- paste(c(remaining_fixed, paste0("(1 | ", current_fi$kept_groups, ")")), collapse = " + ")
    new_formula_str <- paste(dv, "~", rhs)
    new_fi <- list(
      formula = as.formula(new_formula_str),
      formula_str = new_formula_str,
      dropped = c(current_fi$dropped, sprintf("%s (VIF %.2f > %.2f)", term, current_vif$values[[term]], current_vif$threshold)),
      kept_fixed = remaining_fixed,
      kept_groups = current_fi$kept_groups
    )
    refit_model <- tryCatch(fit_fn(new_fi$formula), error = function(e) {
      cat("  refit failed:", conditionMessage(e), "-- skipping.\n"); NULL
    })
    if (is.null(refit_model)) break
    cat("  refit formula:", new_fi$formula_str, "\n")

    dropped_terms <- c(dropped_terms, term)
    dropped_values <- c(dropped_values, current_vif$values[[term]])
    current_model <- refit_model
    current_fi <- new_fi

    if (identical(mode, "once") || length(dropped_terms) >= max_iterations) break
    current_vif <- compute_vif_info(current_model, cutoff)
    if (length(current_vif$flagged) == 0) break
  }

  if (length(dropped_terms) == 0) return(NULL)
  names(dropped_values) <- dropped_terms
  list(
    model = current_model, formula_info = current_fi,
    dropped_term = dropped_terms[1], dropped_terms = dropped_terms,
    trail = format_vif_drops(dropped_terms, dropped_values)
  )
}

tidy_fit <- function(model, scope, mt_variant, analysis) {
  tidy(model, conf.int = TRUE, conf.level = 0.95) %>%
    filter(!str_detect(term, "\\(Intercept\\)")) %>%
    filter(!str_detect(term, "^sd__")) %>%
    mutate(scope = scope, mt_variant = ifelse(is.na(mt_variant), "(none)", mt_variant), analysis = analysis) %>%
    relocate(scope, mt_variant, analysis)
}

fit_saved <- function(scope, analysis, mt_variant, fit_fn) {
  fit_or_load(model_rds_path(args$save_models, args$tag, scope, analysis, mt_variant),
              fit_fn, reuse = args$reuse_models)
}
saving_refit_fn <- function(fit_fn, scope, analysis, mt_variant, full_fixed) {
  function(f) fit_saved(scope, vif_refit_label(analysis, full_fixed, f), mt_variant, function() fit_fn(f))
}

cores_split <- split_cores(args$cores, length(args$scopes))

fit_scope <- function(scope) {
  all_coefs <- list()
  all_summaries <- list()
  all_dv_coefs <- list()
  all_dv_summaries <- list()
  all_ames <- list()
  all_int_tests <- list()
  all_resource <- list()
  all_mediation <- list()
  scope_out <- function() {
    list(coefs = all_coefs, summaries = all_summaries,
         dv_coefs = all_dv_coefs, dv_summaries = all_dv_summaries, ames = all_ames,
         int_tests = all_int_tests, resource = all_resource, mediation = all_mediation)
  }

  scope_df <- if (identical(scope, "pooled")) raw_df else raw_df %>% filter(as.character(dataset) == scope)
  if (nrow(scope_df) == 0) {
    cat("\n=== scope:", scope, "-- no rows, skipping ===\n")
    return(scope_out())
  }
  scope_df <- droplevels(scope_df)
  cat("\n=== scope:", scope, "(", nrow(scope_df), "rows ) ===\n")

  if (!isTRUE(args$skip_unadjusted)) {
    candidate_fixed_unadj <- resolve_predictors(
      if (!is.null(args$predictors)) args$predictors else UNADJUSTED_PREDICTORS,
      add = args$add_covariates, drop = args$drop_covariates, dv = args$dv
    )
    scope_df_unadj <- attach_mt(scope_df, candidate_fixed_unadj, args$mt_variant)
    fi <- build_formula(
      dv = args$dv,
      candidate_fixed = candidate_fixed_unadj,
      groups = args$groups,
      data = scope_df_unadj
    )
    cat("\n[", scope, "/ unadjusted ] formula:", fi$formula_str, "\n")
    if (length(fi$dropped) > 0) cat("  dropped:", paste(fi$dropped, collapse = "; "), "\n")

    nz <- normalize_predictors(scope_df_unadj, fi$kept_fixed, dv = args$dv, mode = args$normalize)
    fit_data <- nz$data
    family_unadj <- dv_family(fit_data, args$dv, args$family)
    fit_fn_unadj <- function(f) {
      if (identical(family_unadj, "binomial")) {
        glmer(f, data = fit_data, family = binomial(link = "logit"), control = GLMER_CONTROL, nAGQ = glmer_nagq(args))
      } else {
        lmer(f, data = fit_data, control = LMER_CONTROL)
      }
    }
    m <- fit_saved(scope, "unadjusted", NA_character_, function() fit_fn_unadj(fi$formula))
    print(summary(m))
    key <- paste(scope, "unadjusted", sep = "::")
    vif_info <- compute_vif_info(m, args$vif_cutoff)
    r2 <- compute_r2(m, enabled = !args$skip_r2)
    all_coefs[[key]] <- tidy_fit(m, scope, NA_character_, "unadjusted")
    if (!isTRUE(args$skip_ames)) all_ames[[key]] <- ames_for_fit(m, scope, "unadjusted")

    if (isTRUE(args$ames_interaction) && identical(family_unadj, "binomial")) {
      fi_int <- interaction_formula_info(fi)
      cat("\n[", scope, "/ interaction ] formula:", fi_int$formula_str, "\n")
      m_int <- tryCatch(
        fit_saved(scope, "interaction", NA_character_, function() fit_fn_unadj(fi_int$formula)),
        error = function(e) { cat("  interaction fit failed:", conditionMessage(e), "-- skipping.\n"); NULL }
      )
      if (!is.null(m_int)) {
        int_key <- paste(scope, "interaction", sep = "::")
        all_coefs[[int_key]] <- tidy_fit(m_int, scope, NA_character_, "interaction")
        all_summaries[[int_key]] <- fit_diagnostics(
          m_int, fi_int, scope, NA_character_, "interaction",
          r2 = compute_r2(m_int, enabled = !args$skip_r2), vif_mode = args$vif_mode,
          normalize = args$normalize, zscored = nz$zscored
        )
        all_ames[[int_key]] <- ames_for_fit(m_int, scope, "interaction", support = c("model", "language"))
        tests <- rbind(
          wald_test_terms(m_int, interaction_coef_pattern("condition", "model"), "condition x model"),
          wald_test_terms(m_int, interaction_coef_pattern("condition", "language"), "condition x language")
        )
        tests$scope <- scope
        all_int_tests[[int_key]] <- tests
        print(tests)
        resource <- resource_contrasts_for_fit(m_int, scope, "interaction", support = c("model", "language"))
        all_resource[[int_key]] <- resource
        if (nrow(resource) > 0) {
          print(resource[c("scale", "term", "levels_a", "levels_b", "estimate", "std.error", "df", "p.value")],
                row.names = FALSE, digits = 3)
        }
      }
    }
    all_summaries[[key]] <- fit_diagnostics(
      m, fi, scope, NA_character_, "unadjusted",
      vif_info = vif_info, r2 = r2, vif_mode = args$vif_mode,
      normalize = args$normalize, zscored = nz$zscored
    )

    vif_refit <- maybe_refit_dropping_vif(
      m, fi, args$dv, saving_refit_fn(fit_fn_unadj, scope, "unadjusted", NA_character_, fi$kept_fixed),
      scope, NA_character_, "unadjusted",
      cutoff = args$vif_cutoff, mode = args$vif_mode, vif_info = vif_info
    )
    if (!is.null(vif_refit)) {
      refit_key <- paste(scope, "unadjusted_vif-dropped", sep = "::")
      refit_r2 <- compute_r2(vif_refit$model, enabled = !args$skip_r2)
      all_coefs[[refit_key]] <- tidy_fit(vif_refit$model, scope, NA_character_, "unadjusted_vif-dropped")
      all_summaries[[refit_key]] <- fit_diagnostics(
        vif_refit$model, vif_refit$formula_info, scope, NA_character_, "unadjusted_vif-dropped",
        r2 = refit_r2, vif_mode = args$vif_mode, normalize = args$normalize, zscored = nz$zscored,
        vif_dropped_terms = vif_refit$trail
      )
    }
  }

  if (identical(args$coding, "boundary")) {
    behaviors_df <- recode_boundary(scope_df)
    cat(sprintf(
      "\n[%s] --coding=boundary: %d of %d rows kept (100%%; every row is coded, none dropped)\n",
      scope, nrow(behaviors_df), nrow(scope_df)
    ))
  } else {
    behaviors_df <- scope_df %>%
      drop_na(i_index, m_index, cmi, memory, burstiness, fluency_rating, accuracy_rating)
    cat(sprintf(
      "\n[%s] rows surviving drop_na for CSW metrics: %d of %d (%.1f%%)\n",
      scope, nrow(behaviors_df), nrow(scope_df), 100 * nrow(behaviors_df) / nrow(scope_df)
    ))
  }
  if (nrow(behaviors_df) == 0) {
    cat("  no rows survive -- skipping adjusted models for this scope.\n")
    return(scope_out())
  }

  csw_df <- behaviors_df

  include_matrix_lang_here <- FALSE
  if (isTRUE(args$include_matrix_lang)) {
    behaviors_df <- derive_matrix_lang(behaviors_df)
    csw_df <- derive_matrix_lang(csw_df)
    include_matrix_lang_here <- matrix_lang_qualifies(behaviors_df, scope)
  }

  for (mt_variant in args$mt_variant) {
    base_predictors <- if (!is.null(args$predictors)) {
      args$predictors
    } else if (identical(args$coding, "boundary")) {
      BOUNDARY_PREDICTORS
    } else {
      ADJUSTED_PREDICTORS
    }
    include_mt <- !identical(mt_variant, "none")
    if (include_mt) {
      behaviors_df$mt <- behaviors_df[[MT_VARIANT_COL[[mt_variant]]]]
    } else {
      behaviors_df$mt <- NULL
    }
    if (!isTRUE(args$skip_adjusted)) {
      candidate_fixed <- resolve_predictors(
        base_predictors,
        add = c(args$add_covariates, if (include_mt) "mt", if (include_matrix_lang_here) "matrix_lang"),
        drop = args$drop_covariates, dv = args$dv
      )

      fi <- build_formula(
        dv = args$dv, candidate_fixed = candidate_fixed,
        groups = args$groups, data = behaviors_df
      )
      cat("\n[", scope, "/ adjusted /", mt_variant, "] formula:", fi$formula_str, "\n")
      if (length(fi$dropped) > 0) cat("  dropped:", paste(fi$dropped, collapse = "; "), "\n")

      normalize_skip <- if (identical(args$coding, "boundary")) BOUNDARY_SKIP_NORMALIZE else character(0)
      nz <- normalize_predictors(behaviors_df, fi$kept_fixed, dv = args$dv, mode = args$normalize, skip = normalize_skip)
      fit_data <- nz$data
      family_adj <- dv_family(fit_data, args$dv, args$family)
      fit_fn_adj <- function(f) {
        if (identical(family_adj, "binomial")) {
          glmer(f, data = fit_data, family = binomial(link = "logit"), control = GLMER_CONTROL, nAGQ = glmer_nagq(args))
        } else {
          lmer(f, data = fit_data, control = LMER_CONTROL)
        }
      }
      m <- fit_saved(scope, "adjusted", mt_variant, function() fit_fn_adj(fi$formula))
      print(summary(m))
      cat("Singular fit?", isSingular(m), "\n")

      key <- paste(scope, "adjusted", mt_variant, sep = "::")
      vif_info <- compute_vif_info(m, args$vif_cutoff)
      r2 <- compute_r2(m, enabled = !args$skip_r2)
      all_coefs[[key]] <- tidy_fit(m, scope, mt_variant, "adjusted")
      all_summaries[[key]] <- fit_diagnostics(
        m, fi, scope, mt_variant, "adjusted",
        vif_info = vif_info, r2 = r2, vif_mode = args$vif_mode,
        normalize = args$normalize, zscored = nz$zscored
      )

      if (isTRUE(args$mediation) && identical(family_adj, "binomial")) {
        boot_refit <- function(d) {
          suppressMessages(glmer(fi$formula, data = d, family = binomial(link = "logit"),
                                 control = GLMER_CONTROL, nAGQ = glmer_nagq(args)))
        }
        t0 <- Sys.time()
        med <- mediation_for_fit(m, scope, "adjusted", mt_variant,
                                 boot = args$mediation_boot, data = fit_data, refit = boot_refit,
                                 cores = cores_split$inner)
        all_mediation[[key]] <- med
        cat(sprintf("\n[%s / adjusted / %s] mediation (%d bootstrap refits, %.1f min):\n", scope, mt_variant,
                    args$mediation_boot, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
        print(med[med$by == "(all)", c("contrast", "effect", "estimate", "conf.low", "conf.high",
                                       "boot.conf.low", "boot.conf.high", "n_units")],
              row.names = FALSE, digits = 3)
      }

      vif_refit <- maybe_refit_dropping_vif(
        m, fi, args$dv, saving_refit_fn(fit_fn_adj, scope, "adjusted", mt_variant, fi$kept_fixed),
        scope, mt_variant, "adjusted",
        cutoff = args$vif_cutoff, mode = args$vif_mode, vif_info = vif_info
      )
      if (!is.null(vif_refit)) {
        refit_key <- paste(scope, "adjusted_vif-dropped", mt_variant, sep = "::")
        refit_r2 <- compute_r2(vif_refit$model, enabled = !args$skip_r2)
        all_coefs[[refit_key]] <- tidy_fit(vif_refit$model, scope, mt_variant, "adjusted_vif-dropped")
        all_summaries[[refit_key]] <- fit_diagnostics(
          vif_refit$model, vif_refit$formula_info, scope, mt_variant, "adjusted_vif-dropped",
          r2 = refit_r2, vif_mode = args$vif_mode, normalize = args$normalize, zscored = nz$zscored,
          vif_dropped_terms = vif_refit$trail
        )
      }
    }

    if (!isTRUE(args$skip_dv_models)) {
      dv_base_predictors <- if (!is.null(args$predictors)) args$predictors else DV_MODEL_PREDICTORS
      if (include_mt) {
        csw_df$mt <- csw_df[[MT_VARIANT_COL[[mt_variant]]]]
      } else {
        csw_df$mt <- NULL
      }

      dv_list <- resolve_dv_list(args)
      if (any(MATRIX_LANG_DVS %in% dv_list)) csw_df <- derive_matrix_dvs(csw_df)
      fit_one_dv <- function(dv) {
        dv_data <- dv_fit_data(csw_df, dv, args$coding)
        why <- dv_check(dv_data, dv)
        if (!is.na(why)) {
          cat(sprintf("\n[ %s / dv:%s / %s ] skipped -- DV unusable: %s\n", scope, dv, mt_variant, why))
          return(NULL)
        }
        out <- list(coefs = list(), summaries = list())

        dv_candidate_fixed <- resolve_predictors(
          dv_base_predictors, add = c(args$add_covariates, if (include_mt) "mt"),
          drop = args$drop_covariates, dv = dv
        )
        fi_dv <- build_formula(
          dv = dv,
          candidate_fixed = dv_candidate_fixed,
          groups = args$groups,
          data = dv_data
        )
        cat("\n[", scope, "/ dv:", dv, "/", mt_variant, "] formula:", fi_dv$formula_str, "\n")
        if (length(fi_dv$dropped) > 0) cat("  dropped:", paste(fi_dv$dropped, collapse = "; "), "\n")

        nz_dv <- normalize_predictors(dv_data, fi_dv$kept_fixed, dv = dv, mode = args$normalize)
        fit_data_dv <- nz_dv$data
        family_dv <- dv_family(fit_data_dv, dv)
        fit_fn_dv <- function(f) {
          if (identical(family_dv, "binomial")) {
            glmer(f, data = fit_data_dv, family = binomial(link = "logit"), control = GLMER_CONTROL, nAGQ = glmer_nagq(args))
          } else {
            lmer(f, data = fit_data_dv, control = LMER_CONTROL)
          }
        }

        analysis_label <- paste0("dv:", dv)
        m_dv <- fit_saved(scope, analysis_label, mt_variant, function() tryCatch(
          fit_fn_dv(fi_dv$formula),
          error = function(e) { cat("  ", family_dv, " fit failed: ", conditionMessage(e), " -- skipping.\n", sep = ""); NULL }
        ))
        if (is.null(m_dv)) return(NULL)
        print(summary(m_dv))
        cat("Singular fit?", isSingular(m_dv), "\n")

        key_dv <- paste(scope, analysis_label, mt_variant, sep = "::")
        vif_info_dv <- compute_vif_info(m_dv, args$vif_cutoff)
        r2_dv <- compute_r2(m_dv, enabled = !args$skip_r2)
        out$coefs[[key_dv]] <- tidy_fit(m_dv, scope, mt_variant, analysis_label) %>%
          mutate(dv = dv) %>%
          relocate(dv, .after = analysis)
        out$summaries[[key_dv]] <- fit_diagnostics(
          m_dv, fi_dv, scope, mt_variant, analysis_label,
          vif_info = vif_info_dv, r2 = r2_dv, vif_mode = args$vif_mode,
          normalize = args$normalize, zscored = nz_dv$zscored
        ) %>%
          mutate(dv = dv) %>%
          relocate(dv, .after = analysis)

        vif_refit_dv <- maybe_refit_dropping_vif(
          m_dv, fi_dv, dv,
          saving_refit_fn(fit_fn_dv, scope, analysis_label, mt_variant, fi_dv$kept_fixed),
          scope, mt_variant, analysis_label,
          cutoff = args$vif_cutoff, mode = args$vif_mode, vif_info = vif_info_dv
        )
        if (!is.null(vif_refit_dv)) {
          refit_label <- paste0(analysis_label, "_vif-dropped")
          refit_key_dv <- paste(scope, refit_label, mt_variant, sep = "::")
          refit_r2_dv <- compute_r2(vif_refit_dv$model, enabled = !args$skip_r2)
          out$coefs[[refit_key_dv]] <- tidy_fit(vif_refit_dv$model, scope, mt_variant, refit_label) %>%
            mutate(dv = dv) %>%
            relocate(dv, .after = analysis)
          out$summaries[[refit_key_dv]] <- fit_diagnostics(
            vif_refit_dv$model, vif_refit_dv$formula_info, scope, mt_variant, refit_label,
            r2 = refit_r2_dv, vif_mode = args$vif_mode, normalize = args$normalize, zscored = nz_dv$zscored,
            vif_dropped_terms = vif_refit_dv$trail
          ) %>%
            mutate(dv = dv) %>%
            relocate(dv, .after = analysis)
        }
        out
      }

      for (res in par_map(dv_list, fit_one_dv, cores = cores_split$inner)) {
        if (is.null(res)) next
        all_dv_coefs[names(res$coefs)] <- res$coefs
        all_dv_summaries[names(res$summaries)] <- res$summaries
      }
    }
  }
  scope_out()
}

all_coefs <- list()
all_summaries <- list()
all_dv_coefs <- list()
all_dv_summaries <- list()
all_ames <- list()
all_int_tests <- list()
all_resource <- list()
all_mediation <- list()
for (res in par_map(args$scopes, fit_scope, cores = cores_split$outer)) {
  if (is.null(res)) next
  all_coefs[names(res$coefs)] <- res$coefs
  all_summaries[names(res$summaries)] <- res$summaries
  all_dv_coefs[names(res$dv_coefs)] <- res$dv_coefs
  all_dv_summaries[names(res$dv_summaries)] <- res$dv_summaries
  all_ames[names(res$ames)] <- res$ames
  all_int_tests[names(res$int_tests)] <- res$int_tests
  all_resource[names(res$resource)] <- res$resource
  all_mediation[names(res$mediation)] <- res$mediation
}

coefs_df <- bind_rows(all_coefs)
summary_df <- bind_rows(all_summaries)

coefs_path <- file.path(results_dir, paste0("pooled_glmer_coefs", tag_suffix, ".csv"))
summary_path <- file.path(results_dir, paste0("pooled_lmer_fit_summary", tag_suffix, ".csv"))
write.csv(coefs_df, coefs_path, row.names = FALSE)
write.csv(summary_df, summary_path, row.names = FALSE)
cat("\nSaved:", coefs_path, "\n")
cat("Saved:", summary_path, "\n")

ames_df <- bind_rows(all_ames)
if (nrow(ames_df) > 0) {
  ames_path <- file.path(results_dir, paste0("pooled_glmer_ames", tag_suffix, ".csv"))
  write.csv(ames_df, ames_path, row.names = FALSE)
  cat("Saved:", ames_path, "\n")
}
int_tests_df <- bind_rows(all_int_tests)
if (nrow(int_tests_df) > 0) {
  int_tests_path <- file.path(results_dir, paste0("pooled_glmer_interaction_tests", tag_suffix, ".csv"))
  write.csv(int_tests_df[c("scope", "term_group", "df", "chisq", "p.value")], int_tests_path, row.names = FALSE)
  cat("Saved:", int_tests_path, "\n")
}
resource_df <- bind_rows(all_resource)
if (nrow(resource_df) > 0) {
  resource_path <- file.path(results_dir, paste0("pooled_glmer_resource_contrasts", tag_suffix, ".csv"))
  write.csv(resource_df, resource_path, row.names = FALSE)
  cat("Saved:", resource_path, "\n")
}

mediation_df <- bind_rows(all_mediation)
if (nrow(mediation_df) > 0) {
  mediation_path <- file.path(results_dir, paste0("pooled_glmer_mediation", tag_suffix, ".csv"))
  write.csv(mediation_df, mediation_path, row.names = FALSE)
  cat("Saved:", mediation_path, "\n")
}

dv_coefs_df <- bind_rows(all_dv_coefs)
dv_summary_df <- bind_rows(all_dv_summaries)
if (nrow(dv_coefs_df) > 0) {
  dv_coefs_path <- file.path(results_dir, paste0("pooled_csw_dv_coefs", tag_suffix, ".csv"))
  dv_summary_path <- file.path(results_dir, paste0("pooled_csw_dv_fit_summary", tag_suffix, ".csv"))
  write.csv(dv_coefs_df, dv_coefs_path, row.names = FALSE)
  write.csv(dv_summary_df, dv_summary_path, row.names = FALSE)
  cat("Saved:", dv_coefs_path, "\n")
  cat("Saved:", dv_summary_path, "\n")
}

if (nrow(coefs_df) > 0) {
  coefs_df <- coefs_df %>% mutate(scope_label = factor(SCOPE_LABELS[scope], levels = unname(SCOPE_LABELS)))

  unadj_condition <- coefs_df %>% filter(analysis == "unadjusted", str_detect(term, "^condition"))
  if (nrow(unadj_condition) > 0) {
    r2_levels <- scope_label_with_r2(
      names(SCOPE_LABELS)[names(SCOPE_LABELS) %in% unique(unadj_condition$scope)],
      summary_df, mt_variant = "(none)", analysis = "unadjusted"
    )
    unadj_condition <- unadj_condition %>%
      mutate(scope_label = factor(
        scope_label_with_r2(scope, summary_df, mt_variant = "(none)", analysis = "unadjusted"),
        levels = r2_levels
      ))
    p <- forest_plot(unadj_condition, "Effect of training intervention on accuracy (unadjusted)", LOG_ODDS_XLAB)
    f <- file.path(fig_dir, paste0("condition-forest-unadjusted", tag_suffix, ".pdf"))
    ggsave(f, plot = p, width = 4 * length(unique(unadj_condition$scope_label)) + 4, height = 5, dpi = 300, limitsize = FALSE)
    cat("Saved:", f, "\n")
  }

  unadj_condition_vif <- coefs_df %>% filter(analysis == "unadjusted_vif-dropped", str_detect(term, "^condition"))
  if (nrow(unadj_condition_vif) > 0) {
    r2_levels_vif <- scope_label_with_r2(
      names(SCOPE_LABELS)[names(SCOPE_LABELS) %in% unique(unadj_condition_vif$scope)],
      summary_df, mt_variant = "(none)", analysis = "unadjusted_vif-dropped"
    )
    unadj_condition_vif <- unadj_condition_vif %>%
      mutate(scope_label = factor(
        scope_label_with_r2(scope, summary_df, mt_variant = "(none)", analysis = "unadjusted_vif-dropped"),
        levels = r2_levels_vif
      ))
    p <- forest_plot(
      unadj_condition_vif,
      "Effect of training intervention on accuracy (unadjusted, VIF-dropped refit)",
      LOG_ODDS_XLAB
    )
    f <- file.path(fig_dir, paste0("condition-forest-unadjusted_vif-dropped", tag_suffix, ".pdf"))
    ggsave(f, plot = p, width = 4 * length(unique(unadj_condition_vif$scope_label)) + 4, height = 5, dpi = 300, limitsize = FALSE)
    cat("Saved:", f, "\n")
  }

  for (mt_variant in args$mt_variant) {
    adj <- coefs_df %>% filter(analysis == "adjusted", mt_variant == !!mt_variant)
    if (nrow(adj) == 0) next

    adj_condition <- adj %>% filter(str_detect(term, "^condition"))
    if (nrow(adj_condition) > 0) {
      p <- forest_plot(
        adj_condition,
        paste0("Effect of training intervention on accuracy, adjusted for CSW behaviors (", mt_title_label(mt_variant), ")"),
        LOG_ODDS_XLAB
      )
      f <- file.path(fig_dir, paste0("condition-forest-adjusted-", mt_variant, tag_suffix, ".pdf"))
      ggsave(f, plot = p, width = 4 * length(unique(adj_condition$scope_label)) + 4, height = 5, dpi = 300, limitsize = FALSE)
      cat("Saved:", f, "\n")
    }

    adj_behavior <- adj %>% filter(term %in% BEHAVIOR_TERMS)
    if (nrow(adj_behavior) > 0) {
      p <- forest_plot(
        adj_behavior,
        paste0("Effect of CSW behaviors, MT quality, and covariates on accuracy (", mt_title_label(mt_variant), ")"),
        LOG_ODDS_XLAB
      )
      f <- file.path(fig_dir, paste0("behavior-forest-adjusted-", mt_variant, tag_suffix, ".pdf"))
      ggsave(f, plot = p, width = 4 * length(unique(adj_behavior$scope_label)) + 4, height = 5, dpi = 300, limitsize = FALSE)
      cat("Saved:", f, "\n")
    }
  }
}

if (nrow(dv_coefs_df) > 0) {
  dv_coefs_plot_df <- dv_coefs_df %>%
    filter(!grepl("_vif-dropped$", analysis)) %>%
    mutate(scope_label = factor(SCOPE_LABELS[scope], levels = unname(SCOPE_LABELS)))

  for (mt_variant in args$mt_variant) {
    dv_mt <- dv_coefs_plot_df %>% filter(mt_variant == !!mt_variant, str_detect(term, "^condition"))
    if (nrow(dv_mt) == 0) next

    for (dv_name in intersect(CSW_DVS, unique(dv_mt$dv))) {
      d <- dv_mt %>% filter(dv == dv_name)
      if (nrow(d) == 0) next
      p <- forest_plot(
        d,
        paste0("Effect of training intervention on ", DV_LABELS[[dv_name]], " (", mt_title_label(mt_variant), ")"),
        paste0("Change in ", DV_LABELS[[dv_name]], " vs. base reasoning model")
      )
      f <- file.path(fig_dir, paste0("condition-forest-dv-", dv_name, "-", mt_variant, tag_suffix, ".pdf"))
      ggsave(f, plot = p, width = 4 * length(unique(d$scope_label)) + 4, height = 5, dpi = 300, limitsize = FALSE)
      cat("Saved:", f, "\n")
    }

    heat <- dv_mt %>% mutate(condition = sub("^condition", "", term))
    heat <- heatmap_fill_values(heat, value_col = "estimate", row_col = "dv", p_col = "p.value",
                                scale = "row", sign_flip = SIGN_FLIP_DVS)
    heat$dv <- heatmap_row_factor(heat$dv, labels = heatmap_dv_labels(args$coding))

    p <- heatmap_plot(
      heat,
      title = paste0("Effect of training intervention on code-switching behavior (", mt_title_label(mt_variant), ")"),
      caption = heatmap_caption("row", SIGN_FLIP_DVS),
      fill_label = HEATMAP_FILL_LABEL,
      x_col = "condition", y_col = "dv", fill_col = "fill_value", label_col = "sig",
      facet_col = "scope_label", limits = heatmap_fill_limits("row")
    )

    geom <- heatmap_geometry(n_facets = length(unique(heat$scope_label)), n_rows = length(unique(heat$dv)))
    f <- file.path(fig_dir, paste0("dv-heatmap-", mt_variant, tag_suffix, ".pdf"))
    ggsave(f, plot = p, width = geom$width, height = geom$height, dpi = 300, limitsize = FALSE)
    cat("Saved:", f, "\n")
  }
}

cat("\nDone.\n")
