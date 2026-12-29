CONDITION_LEVELS <- c(
  "Base reasoning model",
  "Fine-tune for reasoning in English",
  "Fine-tune to translate reasoning prompts into English",
  "Fine-tune to perform machine translation",
  "Fine-tune to perform native-language reasoning",
  "Fine-tune to perform strategically code-switched reasoning",
  "Fine-tune to perform synthetically code-switched reasoning",
  "Fine-tune for reasoning in English (Gemma demonstrations)",
  "Fine-tune to perform native-language reasoning (Gemma demonstrations)",
  "Fine-tune to perform strategically code-switched reasoning (Gemma demonstrations)",
  "Fine-tune to perform synthetically code-switched reasoning (Gemma demonstrations)"
)

MODEL_LEVELS <- c(
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
  "microsoft/Phi-4-reasoning",
  "Qwen/Qwen3-8B"
)

DATASET_LEVELS <- c("global-mmlu", "global-piqa")

MT_APPLIED <- c(
  "Base reasoning model"                                       = FALSE,
  "Fine-tune for reasoning in English"                         = TRUE,
  "Fine-tune to translate reasoning prompts into English"      = FALSE,
  "Fine-tune to perform machine translation"                   = FALSE,
  "Fine-tune to perform native-language reasoning"             = TRUE,
  "Fine-tune to perform strategically code-switched reasoning" = FALSE,
  "Fine-tune to perform synthetically code-switched reasoning" = TRUE,
  "Fine-tune for reasoning in English (Gemma demonstrations)"                         = TRUE,
  "Fine-tune to perform native-language reasoning (Gemma demonstrations)"             = TRUE,
  "Fine-tune to perform strategically code-switched reasoning (Gemma demonstrations)" = FALSE,
  "Fine-tune to perform synthetically code-switched reasoning (Gemma demonstrations)" = TRUE
)

CSW_DVS <- c("cmi", "m_index", "i_index", "burstiness", "memory",
             "accuracy_rating", "fluency_rating")

BOUNDARY_CSW_DVS <- c(CSW_DVS, "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw")

MATRIX_LANG_DVS <- c("matrix_english", "matrix_other")

KNOWN_DV_MODELS <- unique(c(BOUNDARY_CSW_DVS, MATRIX_LANG_DVS))

resolve_dv_list <- function(args) {
  if (!is.null(args$dv_models)) return(args$dv_models)
  if (identical(args$coding, "boundary")) BOUNDARY_CSW_DVS else CSW_DVS
}

WORD_LID_METRIC_DVS <- c("cmi", "m_index", "i_index", "burstiness", "memory")

dv_fit_data <- function(data, dv, coding) {
  if (identical(coding, "boundary") && dv %in% WORD_LID_METRIC_DVS) {
    return(data[data$intra_reasoning_csw == 1, , drop = FALSE])
  }
  data
}

VIF_THRESHOLD <- 4
VIF_PREFERRED_DROPS <- c("train_exs", "mt")
VIF_MODES <- c("off", "once", "step")
NORMALIZE_MODES <- c("auto", "none")
FAMILY_MODES <- c("auto", "binomial", "gaussian")

DEFAULT_DV <- "correct"
DEFAULT_GROUPS <- c("language", "id")

UNADJUSTED_PREDICTORS <- c("dataset", "model", "condition")
ADJUSTED_PREDICTORS <- c(
  "dataset", "model", "condition", "train_exs",
  "cmi", "m_index", "i_index", "memory", "burstiness",
  "accuracy_rating", "fluency_rating"
)
DV_MODEL_PREDICTORS <- c("dataset", "model", "condition", "train_exs")

BOUNDARY_PREDICTORS <- c(
  "dataset", "model", "condition", "train_exs",
  "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
  "empty_reasoning",
  "cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w", "fluency_w", "accuracy_w"
)

BOUNDARY_SKIP_NORMALIZE <- c(
  "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
  "empty_reasoning",
  "cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w", "fluency_w", "accuracy_w"
)

CODING_MODES <- c("dropna", "boundary")

MT_NUMERIC_VARIANTS <- c("en2xx", "directional", "mean_both")
MT_VARIANTS <- c(MT_NUMERIC_VARIANTS, "none")

MT_VARIANT_COL <- c(en2xx = "mt_en2xx", directional = "mt_directional", mean_both = "mt_mean")

DEFAULT_ARGS <- list(
  datasets = c("global-mmlu", "global-piqa"),
  models = NULL,
  languages = NULL,
  conditions = NULL,
  scopes = c("pooled", "global-mmlu", "global-piqa"),
  mt_variant = MT_NUMERIC_VARIANTS,
  train_exs = "log1p",
  include_matrix_lang = FALSE,
  skip_unadjusted = FALSE,
  skip_dv_models = FALSE,
  skip_ames = FALSE,
  ames_interaction = FALSE,
  tag = NULL,
  mmlu_dir = NULL,
  piqa_dir = NULL,
  dv = DEFAULT_DV,
  predictors = NULL,
  groups = DEFAULT_GROUPS,
  add_covariates = character(0),
  drop_covariates = character(0),
  vif_cutoff = VIF_THRESHOLD,
  vif_mode = "once",
  normalize = "auto",
  family = "auto",
  skip_r2 = FALSE,
  coding = "dropna",
  cores = 1,
  save_models = NULL,
  reuse_models = FALSE,
  skip_adjusted = FALSE,
  fast_glmer = FALSE,
  print_formulas = FALSE,
  dv_models = NULL,
  mediation = FALSE,
  mediation_boot = 0
)

parse_args <- function(argv, defaults) {
  out <- defaults
  list_valued <- c("datasets", "models", "languages", "conditions", "scopes",
                    "predictors", "groups", "add_covariates", "drop_covariates", "dv_models")
  numeric_valued <- c("vif_cutoff", "cores", "mediation_boot")
  for (a in argv) {
    if (a == "--include-matrix-lang") { out$include_matrix_lang <- TRUE; next }
    if (a == "--skip-unadjusted") { out$skip_unadjusted <- TRUE; next }
    if (a == "--skip-dv-models") { out$skip_dv_models <- TRUE; next }
    if (a == "--skip-ames") { out$skip_ames <- TRUE; next }
    if (a == "--ames-interaction") { out$ames_interaction <- TRUE; next }
    if (a == "--skip-r2") { out$skip_r2 <- TRUE; next }
    if (a == "--reuse-models") { out$reuse_models <- TRUE; next }
    if (a == "--skip-adjusted") { out$skip_adjusted <- TRUE; next }
    if (a == "--fast-glmer") { out$fast_glmer <- TRUE; next }
    if (a == "--print-formulas") { out$print_formulas <- TRUE; next }
    if (a == "--mediation") { out$mediation <- TRUE; next }
    if (!grepl("^--[a-zA-Z0-9-]+=", a)) {
      stop("Unrecognized argument (expected --key=value or a known flag): ", a)
    }
    kv <- sub("^--", "", a)
    key <- gsub("-", "_", sub("=.*", "", kv))
    val <- sub("^[^=]*=", "", kv)
    if (key == "mt_variant") {
      out$mt_variant <- if (identical(val, "all")) {
        MT_NUMERIC_VARIANTS
      } else {
        strsplit(val, ",", fixed = TRUE)[[1]]
      }
    } else if (key %in% list_valued) {
      out[[key]] <- strsplit(val, ",", fixed = TRUE)[[1]]
    } else if (key %in% numeric_valued) {
      out[[key]] <- suppressWarnings(as.numeric(val))
    } else if (key %in% names(defaults)) {
      out[[key]] <- val
    } else {
      stop("Unknown flag: --", gsub("_", "-", key))
    }
  }
  if (!out$train_exs %in% c("log1p", "raw")) {
    stop("--train-exs must be 'log1p' or 'raw', got: ", out$train_exs)
  }
  bad_variant <- setdiff(out$mt_variant, MT_VARIANTS)
  if (length(bad_variant) > 0) {
    stop("--mt-variant must be one of ", paste(MT_NUMERIC_VARIANTS, collapse = "/"),
         "/none/all, got: ", paste(bad_variant, collapse = ","))
  }
  bad_scope <- setdiff(out$scopes, c("pooled", "global-mmlu", "global-piqa"))
  if (length(bad_scope) > 0) {
    stop("--scopes must be a subset of pooled/global-mmlu/global-piqa, got: ", paste(bad_scope, collapse = ","))
  }
  if (!is.finite(out$vif_cutoff) || out$vif_cutoff <= 1) {
    stop("--vif-cutoff must be a number > 1, got: ", out$vif_cutoff)
  }
  if (!out$vif_mode %in% VIF_MODES) {
    stop("--vif-mode must be one of ", paste(VIF_MODES, collapse = "/"), ", got: ", out$vif_mode)
  }
  if (!out$normalize %in% NORMALIZE_MODES) {
    stop("--normalize must be one of ", paste(NORMALIZE_MODES, collapse = "/"), ", got: ", out$normalize)
  }
  if (!out$family %in% FAMILY_MODES) {
    stop("--family must be one of ", paste(FAMILY_MODES, collapse = "/"), ", got: ", out$family)
  }
  if (!out$coding %in% CODING_MODES) {
    stop("--coding must be one of ", paste(CODING_MODES, collapse = "/"), ", got: ", out$coding)
  }
  if (length(out$cores) != 1 || !is.finite(out$cores) || out$cores < 1 || out$cores != round(out$cores)) {
    stop("--cores must be a positive integer, got: ", out$cores)
  }
  if (isTRUE(out$reuse_models) && is.null(out$save_models)) {
    stop("--reuse-models needs --save-models=<dir> to say where the saved models are")
  }
  if (is.null(out$dv) || !nzchar(out$dv)) {
    stop("--dv must be a non-empty column name")
  }
  bad_dv_models <- setdiff(out$dv_models, KNOWN_DV_MODELS)
  if (length(bad_dv_models) > 0) {
    stop("--dv-models must be a subset of ", paste(KNOWN_DV_MODELS, collapse = ","),
         ", got: ", paste(bad_dv_models, collapse = ","))
  }
  if (length(out$groups) == 0) {
    stop("--groups must name at least one grouping factor; (g)lmer requires a random effect")
  }
  if (!is.null(out$predictors) && out$dv %in% out$predictors) {
    stop("--dv='", out$dv, "' also appears in --predictors; remove it (or use --drop-covariates=", out$dv, ")")
  }
  if (length(out$mediation_boot) != 1 || !is.finite(out$mediation_boot) || out$mediation_boot < 0 ||
      out$mediation_boot != round(out$mediation_boot)) {
    stop("--mediation-boot must be a non-negative integer, got: ", out$mediation_boot)
  }
  if (out$mediation_boot > 0) out$mediation <- TRUE
  if (isTRUE(out$mediation)) {
    if (isTRUE(out$skip_adjusted)) stop("--mediation uses the adjusted fit; remove --skip-adjusted")
    base <- if (!is.null(out$predictors)) out$predictors
            else if (identical(out$coding, "boundary")) BOUNDARY_PREDICTORS
            else ADJUSTED_PREDICTORS
    kept <- setdiff(c(base, out$add_covariates), out$drop_covariates)
    if (!"condition" %in% kept) {
      stop("--mediation needs condition in the adjusted model; it is not among its predictors")
    }
    if ("train_exs" %in% kept) {
      stop("--mediation: train_exs is a function of condition and cannot stay in the adjusted model; ",
           "add --drop-covariates=train_exs")
    }
  }
  out
}

zscore <- function(x) {
  s <- sd(x, na.rm = TRUE)
  if (is.na(s) || s < 1e-8) return(x)
  (x - mean(x, na.rm = TRUE)) / s
}

dv_check <- function(data, dv) {
  col <- data[[dv]]
  if (is.null(col)) return("column not present")
  x <- suppressWarnings(as.numeric(col))
  n_ok <- sum(!is.na(x))
  if (n_ok == 0) return("all values NA")
  if (n_ok < 10) return(sprintf("only %d non-NA row(s)", n_ok))
  s <- sd(x, na.rm = TRUE)
  if (!is.finite(s) || s < 1e-8) return(sprintf("zero variance (constant %.6g)", x[!is.na(x)][1]))
  NA_character_
}

format_formula <- function(dv, fixed, groups) {
  paste(dv, "~", paste(c(fixed, paste0("(1 | ", groups, ")")), collapse = " + "))
}

build_formula <- function(dv, candidate_fixed, groups, data) {
  kept_fixed <- character(0)
  dropped <- character(0)
  for (t in candidate_fixed) {
    col <- data[[t]]
    if (is.null(col)) { dropped <- c(dropped, paste0(t, " (not present)")); next }
    if (is.factor(col) || is.character(col)) {
      lv <- unique(as.character(col)); lv <- lv[!is.na(lv)]
      if (length(lv) < 2) { dropped <- c(dropped, sprintf("%s (%d level[s]: %s)", t, length(lv), paste(lv, collapse = ","))); next }
    } else {
      s <- suppressWarnings(sd(as.numeric(col), na.rm = TRUE))
      if (is.na(s) || s < 1e-8) { dropped <- c(dropped, paste0(t, " (zero variance)")); next }
    }
    kept_fixed <- c(kept_fixed, t)
  }
  kept_groups <- character(0)
  for (g in groups) {
    col <- data[[g]]
    lv <- unique(as.character(col)); lv <- lv[!is.na(lv)]
    if (length(lv) < 2) { dropped <- c(dropped, sprintf("(1 | %s) (%d level[s])", g, length(lv))); next }
    kept_groups <- c(kept_groups, g)
  }
  if (length(kept_fixed) == 0) stop("build_formula: no fixed-effect terms survived for dv=", dv)
  formula_str <- format_formula(dv, kept_fixed, kept_groups)
  list(formula = as.formula(formula_str), formula_str = formula_str, dropped = dropped,
       kept_fixed = kept_fixed, kept_groups = kept_groups)
}

summarize_vif <- function(vif_out, cutoff = VIF_THRESHOLD) {
  if (is.null(vif_out)) {
    return(list(values = NULL, rule = NA_character_, cutoff = cutoff, threshold = NA_real_,
                flagged = character(0), max_vif = NA_real_, flagged_str = ""))
  }
  if (is.matrix(vif_out) && "GVIF^(1/(2*Df))" %in% colnames(vif_out)) {
    values <- setNames(suppressWarnings(as.numeric(vif_out[, "GVIF^(1/(2*Df))"])), rownames(vif_out))
    rule <- "gvif_adjusted"
  } else if (is.matrix(vif_out)) {
    values <- setNames(suppressWarnings(as.numeric(vif_out[, 1])), rownames(vif_out))
    rule <- "vif"
  } else {
    values <- vif_out
    rule <- "vif"
  }
  threshold <- if (identical(rule, "gvif_adjusted")) sqrt(cutoff) else cutoff
  ok <- !is.na(values)
  flagged <- names(values)[ok & values > threshold]
  flagged <- flagged[order(values[flagged], decreasing = TRUE)]
  max_vif <- if (any(ok)) max(values[ok]) else NA_real_
  flagged_str <- if (length(flagged) == 0) "" else paste(sprintf("%s=%.2f", flagged, values[flagged]), collapse = "; ")
  list(values = values, rule = rule, cutoff = cutoff, threshold = threshold,
       flagged = flagged, max_vif = max_vif, flagged_str = flagged_str)
}

choose_vif_drop_term <- function(vif_info, kept_fixed, prefer = VIF_PREFERRED_DROPS) {
  if (is.null(vif_info$values) || length(vif_info$flagged) == 0) return(NA_character_)
  flagged <- intersect(vif_info$flagged, kept_fixed)
  if (length(flagged) == 0) return(NA_character_)
  preferred <- intersect(prefer, flagged)
  term <- if (length(preferred) > 0) preferred[1] else names(sort(vif_info$values[flagged], decreasing = TRUE))[1]
  if (length(setdiff(kept_fixed, term)) == 0) return(NA_character_)
  term
}

format_vif_drops <- function(terms, values) {
  if (length(terms) == 0) return("")
  paste(sprintf("%s=%.2f", terms, values[terms]), collapse = "; ")
}

parse_r2 <- function(r2_out) {
  if (is.null(r2_out)) return(list(R2m = NA_real_, R2c = NA_real_, r2_variant = "unavailable"))
  m <- if (is.matrix(r2_out)) r2_out else matrix(r2_out, nrow = 1, dimnames = list(NULL, c("R2m", "R2c")))
  rn <- rownames(m)
  row_idx <- if (!is.null(rn) && "delta" %in% rn) which(rn == "delta") else 1
  variant <- if (is.null(rn) || !nzchar(rn[row_idx])) "single" else rn[row_idx]
  col_names <- colnames(m)
  r2m_col <- if (!is.null(col_names) && "R2m" %in% col_names) "R2m" else 1
  r2c_col <- if (!is.null(col_names) && "R2c" %in% col_names) "R2c" else 2
  list(R2m = as.double(m[row_idx, r2m_col]), R2c = as.double(m[row_idx, r2c_col]), r2_variant = variant)
}

resolve_predictors <- function(base, add = character(0), drop = character(0), dv = NULL) {
  out <- c(base, setdiff(add, base))
  out <- setdiff(out, drop)
  if (!is.null(dv)) out <- setdiff(out, dv)
  unique(out)
}

attach_mt <- function(data, predictors, mt_variant) {
  if (!"mt" %in% predictors) return(data)
  if (length(mt_variant) != 1 || !mt_variant %in% MT_NUMERIC_VARIANTS) {
    stop("attach_mt: 'mt' is a requested predictor, so mt_variant must be exactly one of ",
         paste(MT_NUMERIC_VARIANTS, collapse = "/"), ", got: ", paste(mt_variant, collapse = ","))
  }
  data$mt <- data[[MT_VARIANT_COL[[mt_variant]]]]
  data
}

normalize_predictors <- function(data, predictors, dv = NULL, mode = "auto", skip = character(0)) {
  if (identical(mode, "none")) return(list(data = data, zscored = character(0)))
  zscored <- character(0)
  for (p in predictors) {
    if (identical(p, dv)) next
    if (p %in% skip) next
    col <- data[[p]]
    if (is.null(col) || !is.numeric(col)) next
    new_col <- zscore(col)
    if (!isTRUE(all.equal(new_col, col))) {
      data[[p]] <- new_col
      zscored <- c(zscored, p)
    }
  }
  list(data = data, zscored = zscored)
}

BOUNDARY_REQUIRED_COLUMNS <- c(
  "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
  "empty_reasoning",
  "cmi", "m_index", "i_index", "burstiness", "memory",
  "fluency_rating", "accuracy_rating"
)

gate_and_zscore <- function(data, col, gate) {
  x <- data[[col]]
  gated <- data[[gate]] == 1
  out <- rep(0, nrow(data))
  if (any(gated)) {
    vals <- x[gated]
    s <- sd(vals, na.rm = TRUE)
    if (is.na(s) || s < 1e-8) {
      out[gated] <- 0
    } else {
      z <- (vals - mean(vals, na.rm = TRUE)) / s
      z[is.na(z)] <- 0
      out[gated] <- z
    }
  }
  out
}

recode_boundary <- function(df) {
  missing_cols <- setdiff(BOUNDARY_REQUIRED_COLUMNS, names(df))
  if (length(missing_cols) > 0) {
    stop(
      "recode_boundary: missing boundary columns (", paste(missing_cols, collapse = ", "),
      ") -- pass a directory built by scripts/recode_csw_rows.py, not the original ",
      "postprocessed-results-*/ directory"
    )
  }

  df$rated_csw <- as.integer(!is.na(df$fluency_rating) & !is.na(df$accuracy_rating))

  df$cmi_w <- gate_and_zscore(df, "cmi", "intra_reasoning_csw")
  df$m_index_w <- gate_and_zscore(df, "m_index", "intra_reasoning_csw")
  df$i_index_w <- gate_and_zscore(df, "i_index", "intra_reasoning_csw")
  df$burstiness_w <- gate_and_zscore(df, "burstiness", "intra_reasoning_csw")
  df$memory_w <- gate_and_zscore(df, "memory", "intra_reasoning_csw")
  df$fluency_w <- gate_and_zscore(df, "fluency_rating", "intra_reasoning_csw")
  df$accuracy_w <- gate_and_zscore(df, "accuracy_rating", "intra_reasoning_csw")

  check_cols <- c(
    "switch_prompt_reasoning", "switch_reasoning_answer", "intra_reasoning_csw",
    "rated_csw", "empty_reasoning",
    "cmi_w", "m_index_w", "i_index_w", "burstiness_w", "memory_w", "fluency_w", "accuracy_w"
  )
  na_cols <- check_cols[vapply(check_cols, function(col) any(is.na(df[[col]])), logical(1))]
  if (length(na_cols) > 0) {
    stop(
      "recode_boundary: unexpected NA remaining in ", paste(na_cols, collapse = ", "),
      " after gating -- check the scripts/recode_csw_rows.py output for this directory"
    )
  }

  df
}

derive_matrix_lang <- function(df) {
  top <- tolower(df$matrix_top_languages)
  lang <- tolower(as.character(df$language))
  out <- ifelse(!is.na(top) & top == lang, "Matrix language same",
                ifelse(!is.na(top) & top == "en", "Matrix language English", "Matrix language other"))
  df$matrix_lang <- factor(
    out, levels = c("Matrix language same", "Matrix language English", "Matrix language other")
  )
  df
}

matrix_lang_qualifies <- function(df, label) {
  tab <- table(droplevels(df$matrix_lang))
  frac <- tab / sum(tab)
  qualifying <- names(tab)[frac >= 0.01]
  cat(sprintf(
    "[matrix_lang] %s: levels/fractions = %s\n", label,
    paste(sprintf("%s=%.1f%%", names(frac), 100 * frac), collapse = ", ")
  ))
  if (length(qualifying) < 2) {
    cat(sprintf("[matrix_lang] %s: only %d level(s) with >=1%% of rows -- dropping.\n", label, length(qualifying)))
    return(FALSE)
  }
  TRUE
}

TAXONOMY_BOUNDARY_PREDICTORS <- setdiff(BOUNDARY_PREDICTORS, c("condition", "train_exs"))

taxonomy_question_id <- function(ids) {
  vapply(strsplit(ids, "__", fixed = TRUE), function(p) {
    paste0(p[1], "::", paste(p[4:length(p)], collapse = "__"))
  }, character(1))
}

prepare_taxonomy_df <- function(df) {
  df$correct <- as.integer(as.logical(df$correct))
  df$trace_id <- df$id
  df$dataset <- factor(vapply(strsplit(df$id, "__", fixed = TRUE), `[`, character(1), 1))
  df$model <- factor(df$model)
  df$id <- taxonomy_question_id(df$trace_id)
  df
}

parse_taxonomy_args <- function(argv) {
  out <- list(in_dir = "taxonomy-lmer-recoded", tag = "")
  for (a in argv) {
    kv <- regmatches(a, regexec("^--([a-z-]+)=(.*)$", a))[[1]]
    if (length(kv) == 3 && kv[2] == "in-dir") out$in_dir <- kv[3]
    else if (length(kv) == 3 && kv[2] == "tag") out$tag <- kv[3]
    else stop("taxonomy-lmer-recoded.R: unknown argument ", a, " (expected --in-dir= / --tag=)")
  }
  out
}

taxonomy_output_name <- function(stem, ext, tag) {
  paste0(stem, if (nzchar(tag)) paste0("_", tag) else "", ".", ext)
}

derive_matrix_lang <- function(df) {
  top <- tolower(df$matrix_top_languages)
  lang <- tolower(as.character(df$language))
  out <- ifelse(!is.na(top) & top == lang, "Matrix language same",
                ifelse(!is.na(top) & top == "en", "Matrix language English", "Matrix language other"))
  df$matrix_lang <- factor(
    out, levels = c("Matrix language same", "Matrix language English", "Matrix language other")
  )
  df
}

derive_matrix_dvs <- function(df) {
  df <- derive_matrix_lang(df)
  ml <- as.character(df$matrix_lang)
  df$matrix_english <- ifelse(ml == "Matrix language English", 1, ifelse(ml == "Matrix language same", 0, NA_real_))
  df$matrix_other <- ifelse(ml == "Matrix language other", 1, ifelse(ml == "Matrix language same", 0, NA_real_))
  df
}

matrix_lang_qualifies <- function(df, label) {
  tab <- table(droplevels(df$matrix_lang))
  frac <- tab / sum(tab)
  qualifying <- names(tab)[frac >= 0.01]
  cat(sprintf(
    "[matrix_lang] %s: levels/fractions = %s\n", label,
    paste(sprintf("%s=%.1f%%", names(frac), 100 * frac), collapse = ", ")
  ))
  if (length(qualifying) < 2) {
    cat(sprintf("[matrix_lang] %s: only %d level(s) with >=1%% of rows -- dropping.\n", label, length(qualifying)))
    return(FALSE)
  }
  TRUE
}

collapse_list_column <- function(x) {
  vapply(x, function(v) {
    if (is.null(v) || (length(v) == 1 && is.na(v))) NA_character_ else paste(v, collapse = ", ")
  }, character(1), USE.NAMES = FALSE)
}

read_jsonl_flat <- function(file) {
  lines <- readLines(file, warn = FALSE, encoding = "UTF-8")
  if (length(lines) == 0) return(NULL)

  lines <- gsub("\\bNaN\\b", "null", lines, perl = TRUE)
  df <- jsonlite::fromJSON(paste0("[", paste(lines, collapse = ","), "]"), simplifyDataFrame = TRUE)

  if (is.data.frame(df$matrix) && "top_languages" %in% names(df$matrix)) {
    top <- df$matrix$top_languages
    df$matrix_top_languages <- if (is.list(top)) collapse_list_column(top) else as.character(top)
    df$matrix$top_languages <- NULL
  } else {
    df$matrix_top_languages <- NA_character_
  }

  for (col in names(df)) {
    if (is.list(df[[col]]) && !is.data.frame(df[[col]])) df[[col]] <- collapse_list_column(df[[col]])
  }

  stopifnot(nrow(df) == length(lines))
  df
}

dv_family <- function(data, dv, override = "auto") {
  if (override %in% c("binomial", "gaussian")) return(override)
  col <- data[[dv]]
  if (is.logical(col)) return("binomial")
  x <- suppressWarnings(as.numeric(col))
  x <- x[!is.na(x)]
  if (length(x) > 0 && all(x %in% c(0, 1))) "binomial" else "gaussian"
}

model_rds_path <- function(dir, tag, scope, analysis, mt_variant) {
  if (is.null(dir)) return(NULL)
  tag_dir <- if (!is.null(tag) && nzchar(tag)) tag else "untagged"
  mt_label <- ifelse(is.na(mt_variant), "(none)", mt_variant)
  file.path(dir, tag_dir, paste0(gsub(":", "-", paste(scope, analysis, mt_label, sep = "__")), ".rds"))
}

fit_or_load <- function(path, fit_fn, reuse = FALSE) {
  if (is.null(path)) return(fit_fn())
  if (file.exists(path)) {
    if (!isTRUE(reuse)) {
      stop("Refusing to overwrite saved model ", path,
           " -- use a new --tag, or --reuse-models to load it instead of refitting.")
    }
    cat("  loaded saved model:", path, "\n")
    return(readRDS(path))
  }
  model <- fit_fn()
  if (is.null(model)) return(NULL)
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  tmp <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path))
  saveRDS(slim_model_env(model), tmp)
  file.rename(tmp, path)
  cat("  saved model:", path, "\n")
  model
}

slim_model_env <- function(model) {
  if (!methods::is(model, "merMod")) return(model)
  env <- new.env(parent = globalenv())
  fr <- model@frame
  df <- as.data.frame(lapply(fr, function(col) { attr(col, "terms") <- NULL; col }),
                      check.names = FALSE, stringsAsFactors = FALSE)
  f <- stats::formula(model)
  environment(f) <- env
  data_sym <- model@call$data
  if (is.name(data_sym)) assign(as.character(data_sym), df, envir = env)
  formula_sym <- model@call$formula
  if (is.name(formula_sym)) {
    assign(as.character(formula_sym), f, envir = env)
  } else if (inherits(formula_sym, "formula")) {
    model@call$formula <- f
  }
  if (!is.null(attr(fr, "terms"))) environment(attr(model@frame, "terms")) <- env
  if (!is.null(attr(fr, "formula"))) environment(attr(model@frame, "formula")) <- env
  model
}

split_cores <- function(total, n_outer) {
  outer <- max(1, min(total, n_outer))
  list(outer = outer, inner = max(1, floor(total / outer)))
}

par_map <- function(xs, fn, cores = 1) {
  if (cores <= 1 || length(xs) <= 1) return(lapply(xs, fn))
  run_one <- function(x) {
    item <- if (is.character(x) && length(x) == 1) x else "item"
    t0 <- Sys.time()
    message(sprintf("[par_map] started %s", item))
    on.exit(message(sprintf("[par_map] finished %s (%.1f min)", item,
                            as.numeric(difftime(Sys.time(), t0, units = "mins"))
    )))
    value <- NULL
    log <- utils::capture.output({
      value <- tryCatch(fn(x), error = function(e) {
        cat("  worker failed:", conditionMessage(e), "-- skipping.\n"); NULL
      })
    })
    list(value = value, log = log)
  }
  res <- parallel::mclapply(xs, run_one, mc.cores = cores, mc.preschedule = FALSE)
  lapply(res, function(r) {
    if (inherits(r, "try-error")) { cat("  worker crashed:", as.character(r), "\n"); return(NULL) }
    if (length(r$log) > 0) cat(r$log, sep = "\n")
    r$value
  })
}

vif_refit_label <- function(analysis, full_fixed, formula) {
  kept <- attr(stats::terms(formula), "term.labels")
  paste0(analysis, "_vif-minus-", paste(setdiff(full_fixed, kept), collapse = "+"))
}

assert_no_saved_models <- function(dir, tag, reuse = FALSE) {
  if (is.null(dir) || isTRUE(reuse)) return(invisible(NULL))
  tag_dir <- dirname(model_rds_path(dir, tag, "x", "x", NA))
  existing <- list.files(tag_dir, pattern = "\\.rds$")
  if (length(existing) > 0) {
    stop(tag_dir, " already has ", length(existing), " saved model(s); refusing to overwrite. ",
         "Use a new --tag, or --reuse-models to load them instead of refitting.")
  }
  invisible(NULL)
}

glmer_nagq <- function(args) if (isTRUE(args$fast_glmer)) 0L else 1L

.flag_drops <- function(scope, args) {
  n_datasets <- if (identical(scope, "pooled")) length(args$datasets) else 1
  one <- function(x) !is.null(x) && length(x) == 1
  drops <- c(
    dataset = if (n_datasets < 2) "single-dataset scope" else NA,
    model = if (one(args$models)) "one model selected" else NA,
    condition = if (one(args$conditions)) "one condition selected" else NA,
    language = if (one(args$languages)) "one language selected" else NA,
    mt = if (one(args$languages)) "one language selected; one MT score per language" else NA
  )
  drops[!is.na(drops)]
}

.preview_family <- function(dv, override = "auto") {
  if (identical(override, "binomial")) return("logistic (glmer)")
  if (identical(override, "gaussian")) return("linear (lmer)")
  if (dv %in% c("correct", setdiff(BOUNDARY_CSW_DVS, CSW_DVS), MATRIX_LANG_DVS)) return("logistic (glmer)")
  if (dv %in% CSW_DVS) return("linear (lmer)")
  "linear or logistic, decided from the data (logistic if 0/1)"
}

.preview_fit <- function(label, dv, candidate, groups, drops, family) {
  fixed <- setdiff(candidate, names(drops))
  kept_groups <- setdiff(groups, names(drops))
  dropped <- c(
    sprintf("%s (%s)", intersect(candidate, names(drops)), drops[intersect(candidate, names(drops))]),
    sprintf("(1 | %s) (%s)", intersect(groups, names(drops)), drops[intersect(groups, names(drops))])
  )
  out <- sprintf("[ %s ] %s   [%s]", label,
                 if (length(fixed) == 0) paste(dv, "~ (no fixed effects left -- the real run would stop here)")
                 else format_formula(dv, fixed, kept_groups),
                 family)
  if (length(dropped) > 0) out <- c(out, paste0("    dropped: ", paste(dropped, collapse = "; ")))
  out
}

preview_formulas <- function(args) {
  lines <- "Regressions these flags would fit (preview from flags only; nothing loaded or fit):"
  numeric_mt <- intersect(args$mt_variant, MT_NUMERIC_VARIANTS)
  for (scope in args$scopes) {
    if (!identical(scope, "pooled") && !scope %in% args$datasets) {
      lines <- c(lines, "", sprintf("=== scope: %s -- skipped (not in --datasets, so no rows) ===", scope))
      next
    }
    lines <- c(lines, "", sprintf("=== scope: %s ===", scope))
    drops <- .flag_drops(scope, args)

    if (!isTRUE(args$skip_unadjusted)) {
      cand <- resolve_predictors(
        if (!is.null(args$predictors)) args$predictors else UNADJUSTED_PREDICTORS,
        add = args$add_covariates, drop = args$drop_covariates, dv = args$dv
      )
      if ("mt" %in% cand && length(numeric_mt) != 1) {
        lines <- c(lines, sprintf("[ %s / unadjusted ] would stop with an error: 'mt' needs exactly one numeric --mt-variant", scope))
      } else {
        lines <- c(lines, .preview_fit(paste(scope, "/ unadjusted"), args$dv, cand, args$groups, drops,
                                       .preview_family(args$dv, args$family)))
      }
    }

    for (mt_variant in args$mt_variant) {
      include_mt <- !identical(mt_variant, "none")
      if (!isTRUE(args$skip_adjusted)) {
        base <- if (!is.null(args$predictors)) args$predictors
                else if (identical(args$coding, "boundary")) BOUNDARY_PREDICTORS
                else ADJUSTED_PREDICTORS
        matrix_lang <- isTRUE(args$include_matrix_lang)
        cand <- resolve_predictors(
          base, add = c(args$add_covariates, if (include_mt) "mt", if (matrix_lang) "matrix_lang"),
          drop = args$drop_covariates, dv = args$dv
        )
        lines <- c(lines, .preview_fit(sprintf("%s / adjusted / %s", scope, mt_variant), args$dv, cand,
                                       args$groups, drops, .preview_family(args$dv, args$family)))
        if (isTRUE(args$mediation)) {
          lines <- c(lines, paste0(
            "    mediation: ACME / ADE / Total Effect / Prop. Mediated of condition via the other terms, ",
            "delta-method CIs", if (args$mediation_boot > 0) sprintf(" + %d cluster-bootstrap refits", args$mediation_boot)
          ))
        }
        if (matrix_lang) {
          lines <- c(lines, "    note: matrix_lang is kept only if >= 2 of its levels each cover >= 1% of rows")
        }
      }
      if (!isTRUE(args$skip_dv_models)) {
        dv_base <- if (!is.null(args$predictors)) args$predictors else DV_MODEL_PREDICTORS
        for (dv in resolve_dv_list(args)) {
          cand <- resolve_predictors(dv_base, add = c(args$add_covariates, if (include_mt) "mt"),
                                     drop = args$drop_covariates, dv = dv)
          lines <- c(lines, .preview_fit(sprintf("%s / dv:%s / %s", scope, dv, mt_variant), dv, cand,
                                         args$groups, drops, .preview_family(dv)))
        }
      }
    }
  }
  c(lines, "",
    "Note: this preview uses the flags only. The real run also drops any predictor that is missing",
    "or constant in the loaded data (and skips an outcome with < 10 usable rows or no variation),",
    "picks linear vs logistic from the outcome's actual values, and after each fit may add a VIF",
    "refit (e.g. without train_exs), which depends on the fitted model and so can't be shown here.")
}

.ame_parts <- function(model) {
  is_mer <- methods::is(model, "merMod")
  beta <- if (is_mer) lme4::fixef(model) else stats::coef(model)
  beta <- beta[!is.na(beta)]
  mf <- stats::model.frame(model)
  tt <- stats::delete.response(stats::terms(model))
  contr <- attr(stats::model.matrix(model), "contrasts")
  V <- as.matrix(stats::vcov(model))[names(beta), names(beta), drop = FALSE]
  list(is_mer = is_mer, beta = beta, mf = mf, tt = tt, contr = contr, V = V)
}

.ame_X <- function(parts, frame) {
  X <- stats::model.matrix(parts$tt, frame, contrasts.arg = parts$contr)
  X[, names(parts$beta), drop = FALSE]
}

.ame_pred <- function(parts, frame, offset) {
  X <- .ame_X(parts, frame)
  p <- stats::plogis(drop(X %*% parts$beta) + offset)
  list(p = p, dp = X * (p * (1 - p)))
}

.ame_mean_grad <- function(pred, idx = seq_along(pred$p)) {
  list(mean = mean(pred$p[idx]), grad = colMeans(pred$dp[idx, , drop = FALSE]))
}

.ame_contrasts <- function(mf, focal, ref_level = NULL, delta = 1) {
  col <- mf[[focal]]
  if (is.numeric(col) || is.logical(col)) {
    vals <- unique(stats::na.omit(as.numeric(col)))
    if (all(vals %in% c(0, 1))) {
      set_val <- function(v) { f <- mf; f[[focal]] <- if (is.logical(col)) as.logical(v) else v; f }
      return(list(list(term = focal, contrast = "1 - 0", ref = set_val(0), alt = set_val(1))))
    }
    shifted <- mf
    shifted[[focal]] <- col + delta
    return(list(list(term = focal, contrast = paste0("+", format(delta)), ref = mf, alt = shifted)))
  }
  levs <- if (is.factor(col)) levels(col) else sort(unique(as.character(col)))
  ref <- if (is.null(ref_level)) levs[1] else ref_level
  if (!ref %in% levs) stop("compute_ames: ref_level '", ref, "' is not a level of ", focal)
  set_level <- function(v) { f <- mf; f[[focal]] <- factor(rep(v, nrow(f)), levels = levs); f }
  ref_frame <- set_level(ref)
  lapply(setdiff(levs, ref), function(v) {
    list(term = paste0(focal, v), contrast = paste(v, "-", ref), ref = ref_frame, alt = set_level(v),
         ref_value = ref, alt_value = v)
  })
}

.ame_offset <- function(model, parts, re) {
  eta_full <- if (parts$is_mer) {
    stats::predict(model, type = "link", re.form = if (re == "fitted") NULL else NA)
  } else {
    stats::predict(model, type = "link")
  }
  unname(eta_full - drop(.ame_X(parts, parts$mf) %*% parts$beta))
}

.ame_support_keep <- function(mf, focal, k, support) {
  keep <- rep(TRUE, nrow(mf))
  if (!is.null(support) && !is.null(k$alt_value)) {
    obs <- as.character(mf[[focal]])
    for (s in support) {
      s_col <- as.character(mf[[s]])
      ok <- intersect(unique(s_col[obs == k$alt_value]), unique(s_col[obs == k$ref_value]))
      keep <- keep & s_col %in% ok
    }
  }
  keep
}

compute_ames <- function(model, focal, ref_level = NULL, re = c("fitted", "none"),
                         conf.level = 0.95, delta = 1, by = NULL, support = NULL,
                         .keep_n = FALSE) {
  re <- match.arg(re)
  parts <- .ame_parts(model)
  mf <- parts$mf
  for (v in c(focal, by, support)) {
    if (!v %in% names(mf)) stop("compute_ames: '", v, "' is not a variable in the model frame")
  }
  offset <- .ame_offset(model, parts, re)

  subsets <- if (is.null(by)) {
    list(seq_len(nrow(mf)))
  } else {
    g <- mf[[by]]
    g_levels <- if (is.factor(g)) levels(droplevels(g)) else sort(unique(as.character(g)))
    stats::setNames(lapply(g_levels, function(l) which(as.character(g) == l)), g_levels)
  }

  rows <- lapply(.ame_contrasts(mf, focal, ref_level, delta), function(k) {
    pred_ref <- .ame_pred(parts, k$ref, offset)
    pred_alt <- .ame_pred(parts, k$alt, offset)
    keep <- .ame_support_keep(mf, focal, k, support)
    per_subset <- lapply(seq_along(subsets), function(i) {
      idx <- intersect(subsets[[i]], which(keep))
      if (length(idx) == 0) return(NULL)
      base <- .ame_mean_grad(pred_ref, idx)
      alt <- .ame_mean_grad(pred_alt, idx)
      g <- alt$grad - base$grad
      row <- data.frame(term = k$term, focal = focal, contrast = k$contrast,
                        estimate = alt$mean - base$mean,
                        std.error = sqrt(drop(t(g) %*% parts$V %*% g)),
                        p_ref = base$mean, p_focal = alt$mean, stringsAsFactors = FALSE)
      if (!is.null(by)) {
        row$by <- by
        row$by_level <- names(subsets)[i]
      }
      row$n <- length(idx)
      row
    })
    do.call(rbind, per_subset)
  })
  out <- do.call(rbind, rows)
  z <- stats::qnorm(1 - (1 - conf.level) / 2)
  out$conf.low <- out$estimate - z * out$std.error
  out$conf.high <- out$estimate + z * out$std.error
  out$re <- if (parts$is_mer) re else "none"
  if (is.null(by) && !isTRUE(.keep_n)) out$n <- NULL else out <- out[c(setdiff(names(out), "n"), "n")]
  rownames(out) <- NULL
  out
}

AME_COLUMNS <- c("scope", "analysis", "by", "by_level", "n", "term", "focal", "contrast",
                 "estimate", "std.error", "conf.low", "conf.high", "p_ref", "p_focal", "re")

.empty_ames <- function() {
  out <- as.data.frame(stats::setNames(rep(list(character(0)), length(AME_COLUMNS)), AME_COLUMNS),
                       stringsAsFactors = FALSE)
  num <- c("n", "estimate", "std.error", "conf.low", "conf.high", "p_ref", "p_focal")
  out[num] <- lapply(out[num], as.numeric)
  out
}

ames_for_fit <- function(model, scope, analysis, focal = "condition",
                         by_vars = c(NA, "language", "model"), re = "fitted", support = NULL) {
  if (is.null(model)) return(.empty_ames())
  fam <- tryCatch(stats::family(model), error = function(e) NULL)
  if (is.null(fam) || fam$family != "binomial" || fam$link != "logit") return(.empty_ames())
  mf_names <- names(stats::model.frame(model))
  if (!focal %in% mf_names) {
    warning("ames_for_fit: '", focal, "' not in the ", scope, "/", analysis, " fit -- no AMEs")
    return(.empty_ames())
  }
  blocks <- lapply(by_vars, function(b) {
    if (!is.na(b) && !b %in% mf_names) return(NULL)
    tryCatch({
      out <- if (is.na(b)) {
        a <- compute_ames(model, focal, re = re, support = support, .keep_n = TRUE)
        a$by <- "(all)"; a$by_level <- "(all)"
        a
        a
      } else {
        compute_ames(model, focal, re = re, by = b, support = support)
      }
      out$scope <- scope
      out$analysis <- analysis
      out[AME_COLUMNS]
    }, error = function(e) {
      warning("ames_for_fit: ", scope, "/", analysis, " by=", b, " failed: ", conditionMessage(e))
      NULL
    })
  })
  blocks <- Filter(Negate(is.null), blocks)
  if (length(blocks) == 0) return(.empty_ames())
  out <- do.call(rbind, blocks)
  rownames(out) <- NULL
  out
}

MEDIATION_EFFECTS <- c("ACME", "ADE", "Total Effect", "Prop. Mediated")

compute_mediation <- function(model, focal = "condition", ref_level = NULL,
                              unit = c("dataset", "id", "language", "model"), by = NULL,
                              re = c("fitted", "none"), conf.level = 0.95) {
  re <- match.arg(re)
  parts <- .ame_parts(model)
  mf <- parts$mf
  for (v in c(focal, by)) {
    if (!v %in% names(mf)) stop("compute_mediation: '", v, "' is not a variable in the model frame")
  }
  col <- mf[[focal]]
  if (!is.factor(col) && !is.character(col)) stop("compute_mediation: '", focal, "' must be a factor")
  unit <- intersect(unit, names(mf))
  if (length(unit) == 0) stop("compute_mediation: none of the `unit` columns is in the model frame")
  levs <- if (is.factor(col)) levels(col) else sort(unique(col))
  ref <- if (is.null(ref_level)) levs[1] else ref_level
  if (!ref %in% levs) stop("compute_mediation: ref_level '", ref, "' is not a level of ", focal)
  cond <- as.character(col)
  key <- do.call(paste, c(lapply(mf[unit], as.character), sep = "\r"))
  if (anyDuplicated(paste(key, cond, sep = "\r")) > 0) {
    stop("compute_mediation: more than one row per unit (", paste(unit, collapse = " x "),
         ") within a level of ", focal, " -- units cannot be matched across conditions")
  }
  offset <- .ame_offset(model, parts, re)
  pred_obs <- .ame_pred(parts, mf, offset)
  ref_rows <- which(cond == ref)
  z <- stats::qnorm(1 - (1 - conf.level) / 2)

  rows <- lapply(setdiff(levs, ref), function(v) {
    alt_rows <- which(cond == v)
    hit <- match(key[alt_rows], key[ref_rows])
    i1 <- alt_rows[!is.na(hit)]
    i0 <- ref_rows[hit[!is.na(hit)]]
    if (length(i0) == 0) return(NULL)
    cf <- mf[i0, , drop = FALSE]
    cf[[focal]] <- if (is.factor(col)) factor(rep(v, length(i0)), levels = levs) else rep(v, length(i0))
    pred_cf <- .ame_pred(parts, cf, offset[i0])
    subsets <- if (is.null(by)) {
      list(seq_along(i0))
    } else {
      g <- as.character(mf[[by]][i0])
      split(seq_along(i0), factor(g, levels = sort(unique(g))))
    }
    per_subset <- lapply(seq_along(subsets), function(s) {
      idx <- subsets[[s]]
      a00 <- .ame_mean_grad(pred_obs, i0[idx])
      a10 <- .ame_mean_grad(pred_cf, idx)
      a11 <- .ame_mean_grad(pred_obs, i1[idx])
      total <- a11$mean - a00$mean
      acme <- a11$mean - a10$mean
      g_total <- a11$grad - a00$grad
      g_acme <- a11$grad - a10$grad
      est <- c(acme, a10$mean - a00$mean, total, acme / total)
      grads <- list(g_acme, a10$grad - a00$grad, g_total, (g_acme * total - acme * g_total) / total^2)
      out <- data.frame(term = paste0(focal, v), focal = focal, contrast = paste(v, "-", ref),
                        effect = MEDIATION_EFFECTS, estimate = est,
                        std.error = vapply(grads, function(g) sqrt(drop(t(g) %*% parts$V %*% g)), numeric(1)),
                        p_ref = a00$mean, p_direct = a10$mean, p_focal = a11$mean,
                        stringsAsFactors = FALSE)
      if (!is.null(by)) {
        out$by <- by
        out$by_level <- names(subsets)[s]
      }
      out$n_units <- length(idx)
      out
    })
    do.call(rbind, per_subset)
  })
  out <- do.call(rbind, rows)
  if (is.null(out)) stop("compute_mediation: no unit is observed under both '", ref, "' and another level of ", focal)
  out$conf.low <- out$estimate - z * out$std.error
  out$conf.high <- out$estimate + z * out$std.error
  out$re <- if (parts$is_mer) re else "none"
  rownames(out) <- NULL
  out
}

cluster_boot_sample <- function(data, cluster = "id", drawn = NULL) {
  rows <- split(seq_len(nrow(data)), as.character(data[[cluster]]))
  if (is.null(drawn)) drawn <- sample(names(rows), length(rows), replace = TRUE)
  picked <- rows[drawn]
  out <- data[unlist(picked, use.names = FALSE), , drop = FALSE]
  labels <- rep(paste0(drawn, "_b", seq_along(drawn)), lengths(picked))
  out[[cluster]] <- if (is.factor(data[[cluster]])) factor(labels) else labels
  rownames(out) <- NULL
  out
}

MEDIATION_COLUMNS <- c("scope", "mt_variant", "analysis", "by", "by_level", "n_units", "term", "focal",
                       "contrast", "effect", "estimate", "std.error", "conf.low", "conf.high",
                       "boot.conf.low", "boot.conf.high", "boot.n", "p_ref", "p_direct", "p_focal", "re")

.empty_mediation <- function() {
  chr <- c("scope", "mt_variant", "analysis", "by", "by_level", "term", "focal", "contrast", "effect", "re")
  out <- as.data.frame(stats::setNames(rep(list(numeric(0)), length(MEDIATION_COLUMNS)), MEDIATION_COLUMNS))
  out[chr] <- lapply(out[chr], as.character)
  out
}

.mediation_blocks <- function(model, focal, by_vars, unit, re, warn = TRUE) {
  mf_names <- names(stats::model.frame(model))
  blocks <- lapply(by_vars, function(b) {
    if (!is.na(b) && !b %in% mf_names) return(NULL)
    tryCatch({
      out <- compute_mediation(model, focal, unit = unit, by = if (is.na(b)) NULL else b, re = re)
      if (is.na(b)) { out$by <- "(all)"; out$by_level <- "(all)" }
      out
    }, error = function(e) {
      if (warn) warning("mediation_for_fit: by=", b, " failed: ", conditionMessage(e))
      NULL
    })
  })
  do.call(rbind, Filter(Negate(is.null), blocks))
}

mediation_for_fit <- function(model, scope, analysis, mt_variant = NA_character_, focal = "condition",
                              by_vars = c(NA, "language", "model"),
                              unit = c("dataset", "id", "language", "model"), re = "fitted",
                              boot = 0, data = NULL, refit = NULL, cluster = "id", seed = 1,
                              cores = 1, conf.level = 0.95) {
  if (is.null(model)) return(.empty_mediation())
  fam <- tryCatch(stats::family(model), error = function(e) NULL)
  if (is.null(fam) || fam$family != "binomial" || fam$link != "logit") return(.empty_mediation())
  if (!focal %in% names(stats::model.frame(model))) {
    warning("mediation_for_fit: '", focal, "' not in the ", scope, "/", analysis, " fit -- no mediation")
    return(.empty_mediation())
  }
  if (boot > 0 && (is.null(data) || is.null(refit))) {
    stop("mediation_for_fit: boot > 0 needs `data` and `refit`")
  }
  out <- .mediation_blocks(model, focal, by_vars, unit, re)
  if (is.null(out)) return(.empty_mediation())
  out$boot.conf.low <- NA_real_
  out$boot.conf.high <- NA_real_
  out$boot.n <- NA_real_
  if (boot > 0) {
    key_of <- function(d) paste(d$by, d$by_level, d$term, d$effect, sep = "\r")
    old_seed <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
    set.seed(seed)
    clusters <- unique(as.character(data[[cluster]]))
    draws <- lapply(seq_len(boot), function(i) sample(clusters, length(clusters), replace = TRUE))
    if (!is.null(old_seed)) assign(".Random.seed", old_seed, envir = globalenv())
    reps <- par_map(draws, function(drawn) {
      tryCatch({
        est <- .mediation_blocks(refit(cluster_boot_sample(data, cluster, drawn)), focal, by_vars, unit, re,
                                 warn = FALSE)
        if (is.null(est)) NULL else stats::setNames(est$estimate, key_of(est))
      }, error = function(e) NULL)
    }, cores = cores)
    reps <- Filter(Negate(is.null), reps)
    alpha <- (1 - conf.level) / 2
    for (i in seq_len(nrow(out))) {
      k <- key_of(out[i, ])
      vals <- unlist(lapply(reps, function(r) unname(r[k])))
      vals <- vals[is.finite(vals)]
      out$boot.n[i] <- length(vals)
      if (length(vals) > 0) {
        q <- stats::quantile(vals, c(alpha, 1 - alpha), names = FALSE)
        out$boot.conf.low[i] <- q[1]
        out$boot.conf.high[i] <- q[2]
      }
    }
  }
  out$scope <- scope
  out$analysis <- analysis
  out$mt_variant <- mt_variant
  rownames(out) <- NULL
  out[MEDIATION_COLUMNS]
}

interaction_formula_info <- function(fi, interactions = c("condition:model", "condition:language"),
                                     to_fixed = "language") {
  move <- intersect(to_fixed, fi$kept_groups)
  kept_fixed <- c(fi$kept_fixed, setdiff(move, fi$kept_fixed))
  kept_groups <- setdiff(fi$kept_groups, move)
  if (length(kept_groups) == 0) stop("interaction_formula_info: no random-effect grouping factor left after moving ",
                                     paste(move, collapse = ", "), " to fixed")
  dropped <- fi$dropped
  for (it in interactions) {
    parts <- strsplit(it, ":", fixed = TRUE)[[1]]
    if (all(parts %in% kept_fixed)) kept_fixed <- c(kept_fixed, it)
    else dropped <- c(dropped, paste0(it, " (component not kept)"))
  }
  formula_str <- format_formula(sub(" ~.*$", "", fi$formula_str), kept_fixed, kept_groups)
  list(formula = stats::as.formula(formula_str), formula_str = formula_str, dropped = dropped,
       kept_fixed = kept_fixed, kept_groups = kept_groups)
}

wald_test_terms <- function(model, pattern, term_group = pattern) {
  b <- if (methods::is(model, "merMod")) lme4::fixef(model) else stats::coef(model)
  b <- b[!is.na(b) & grepl(pattern, names(b))]
  if (length(b) == 0) {
    return(data.frame(term_group = term_group, df = 0, chisq = NA_real_, p.value = NA_real_,
                      stringsAsFactors = FALSE))
  }
  V <- as.matrix(stats::vcov(model))[names(b), names(b), drop = FALSE]
  chisq <- drop(t(b) %*% solve(V, b))
  data.frame(term_group = term_group, df = length(b), chisq = chisq,
             p.value = stats::pchisq(chisq, length(b), lower.tail = FALSE), stringsAsFactors = FALSE)
}

interaction_coef_pattern <- function(a, b) {
  sprintf("^(%s[^:]*:%s[^:]*|%s[^:]*:%s[^:]*)$", a, b, b, a)
}

AME_RESOURCE_SPLIT <- c(am = "Low", ig = "Low", sw = "Low", yo = "Low",
                        hi = "High/Mid", id = "High/Mid", ms = "High/Mid")

language_resource_split <- function(lang, split = AME_RESOURCE_SPLIT) {
  lang <- as.character(lang)
  missing <- setdiff(unique(lang), names(split))
  if (length(missing) > 0) stop("no resource group for level(s): ", paste(missing, collapse = ", "))
  factor(unname(split[lang]), levels = unique(unname(split)))
}

RESOURCE_CONTRAST_COLUMNS <- c("scope", "analysis", "scale", "term", "focal", "contrast",
                               "group_a", "group_b", "levels_a", "levels_b", "n_a", "n_b",
                               "estimate_a", "estimate_b", "estimate", "std.error",
                               "conf.low", "conf.high", "statistic", "df", "p.value")

.group_contrast_finish <- function(rows, S, conf.level = 0.95) {
  if (length(rows) == 0) return(NULL)
  out <- do.call(rbind, rows)
  z <- stats::qnorm(1 - (1 - conf.level) / 2)
  out$conf.low <- out$estimate - z * out$std.error
  out$conf.high <- out$estimate + z * out$std.error
  out$statistic <- (out$estimate / out$std.error)^2
  out$df <- 1
  out$p.value <- stats::pchisq(out$statistic, 1, lower.tail = FALSE)
  chisq <- tryCatch(drop(t(out$estimate) %*% solve(S, out$estimate)), error = function(e) NA_real_)
  joint <- out[1, ]
  joint[setdiff(names(joint), c("focal", "group_a", "group_b"))] <- NA
  joint$term <- "(joint)"
  joint$contrast <- "all conditions"
  joint$statistic <- chisq
  joint$df <- nrow(out)
  joint$p.value <- stats::pchisq(chisq, nrow(out), lower.tail = FALSE)
  out <- rbind(out, joint)
  rownames(out) <- NULL
  out
}

.check_group_args <- function(mf, focal, by, support, groups) {
  for (v in c(focal, by, support)) {
    if (!v %in% names(mf)) stop("'", v, "' is not a variable in the model frame")
  }
  if (length(groups) != 2) stop("need exactly two groups, got: ", paste(groups, collapse = ", "))
}

ame_group_contrast <- function(model, focal, by, group_of = AME_RESOURCE_SPLIT,
                               groups = unique(unname(group_of)), re = "fitted",
                               support = NULL, conf.level = 0.95) {
  parts <- .ame_parts(model)
  mf <- parts$mf
  .check_group_args(mf, focal, by, support, groups)
  grp <- as.character(language_resource_split(mf[[by]], group_of))
  offset <- .ame_offset(model, parts, re)
  lvl <- as.character(mf[[by]])
  rows <- list()
  grads <- list()
  for (k in .ame_contrasts(mf, focal)) {
    keep <- .ame_support_keep(mf, focal, k, support)
    ia <- which(keep & grp == groups[1])
    ib <- which(keep & grp == groups[2])
    if (length(ia) == 0 || length(ib) == 0) next
    pr <- .ame_pred(parts, k$ref, offset)
    pa <- .ame_pred(parts, k$alt, offset)
    a <- .ame_mean_grad(list(p = pa$p - pr$p, dp = pa$dp - pr$dp), ia)
    b <- .ame_mean_grad(list(p = pa$p - pr$p, dp = pa$dp - pr$dp), ib)
    g <- a$grad - b$grad
    grads[[length(grads) + 1]] <- g
    rows[[length(rows) + 1]] <- data.frame(
      term = k$term, focal = focal, contrast = k$contrast, group_a = groups[1], group_b = groups[2],
      levels_a = paste(sort(unique(lvl[ia])), collapse = ","), levels_b = paste(sort(unique(lvl[ib])), collapse = ","),
      n_a = length(ia), n_b = length(ib), estimate_a = a$mean, estimate_b = b$mean,
      estimate = a$mean - b$mean, std.error = sqrt(drop(t(g) %*% parts$V %*% g)),
      stringsAsFactors = FALSE)
  }
  G <- do.call(rbind, grads)
  out <- .group_contrast_finish(rows, if (length(grads)) G %*% parts$V %*% t(G) else NULL, conf.level)
  if (is.null(out)) .empty_group_contrast() else out
}

.empty_group_contrast <- function() {
  cols <- setdiff(RESOURCE_CONTRAST_COLUMNS, c("scope", "analysis", "scale"))
  out <- as.data.frame(stats::setNames(rep(list(character(0)), length(cols)), cols), stringsAsFactors = FALSE)
  num <- c("n_a", "n_b", "estimate_a", "estimate_b", "estimate", "std.error", "conf.low", "conf.high",
           "statistic", "df", "p.value")
  out[num] <- lapply(out[num], as.numeric)
  out
}

.interaction_coef_name <- function(nms, a, b) {
  hit <- intersect(c(paste0(a, ":", b), paste0(b, ":", a)), nms)
  if (length(hit) > 0) hit[1] else NA_character_
}

logit_group_contrast <- function(model, focal, by, group_of = AME_RESOURCE_SPLIT,
                                 groups = unique(unname(group_of)), conf.level = 0.95) {
  parts <- .ame_parts(model)
  mf <- parts$mf
  .check_group_args(mf, focal, by, NULL, groups)
  by_col <- mf[[by]]
  by_levels <- if (is.factor(by_col)) levels(droplevels(by_col)) else sort(unique(as.character(by_col)))
  ref_by <- by_levels[1]
  grp <- stats::setNames(as.character(language_resource_split(by_levels, group_of)), by_levels)
  focal_levels <- if (is.factor(mf[[focal]])) levels(mf[[focal]]) else sort(unique(as.character(mf[[focal]])))
  beta <- parts$beta
  rows <- list()
  Ls <- list()
  for (c_lvl in focal_levels[-1]) {
    coef_of <- vapply(by_levels, function(l) {
      if (l == ref_by) "" else .interaction_coef_name(names(beta), paste0(focal, c_lvl), paste0(by, l))
    }, character(1))
    supported <- by_levels[!is.na(coef_of)]
    la <- supported[grp[supported] == groups[1]]
    lb <- supported[grp[supported] == groups[2]]
    if (length(la) == 0 || length(lb) == 0) next
    L <- stats::setNames(numeric(length(beta)), names(beta))
    La <- L
    Lb <- L
    for (l in setdiff(la, ref_by)) La[coef_of[[l]]] <- 1 / length(la)
    for (l in setdiff(lb, ref_by)) Lb[coef_of[[l]]] <- 1 / length(lb)
    L <- La - Lb
    Ls[[length(Ls) + 1]] <- L
    rows[[length(rows) + 1]] <- data.frame(
      term = paste0(focal, c_lvl), focal = focal, contrast = paste(c_lvl, "-", focal_levels[1]),
      group_a = groups[1], group_b = groups[2],
      levels_a = paste(sort(la), collapse = ","), levels_b = paste(sort(lb), collapse = ","),
      n_a = NA_real_, n_b = NA_real_, estimate_a = sum(La * beta), estimate_b = sum(Lb * beta),
      estimate = sum(L * beta), std.error = sqrt(drop(t(L) %*% parts$V %*% L)),
      stringsAsFactors = FALSE)
  }
  Lm <- do.call(rbind, Ls)
  out <- .group_contrast_finish(rows, if (length(Ls)) Lm %*% parts$V %*% t(Lm) else NULL, conf.level)
  if (is.null(out)) .empty_group_contrast() else out
}

resource_contrasts_for_fit <- function(model, scope, analysis, focal = "condition", by = "language",
                                       group_of = AME_RESOURCE_SPLIT, re = "fitted", support = NULL) {
  empty <- cbind(data.frame(scope = character(0), analysis = character(0), scale = character(0),
                            stringsAsFactors = FALSE), .empty_group_contrast())[RESOURCE_CONTRAST_COLUMNS]
  if (is.null(model)) return(empty)
  fam <- tryCatch(stats::family(model), error = function(e) NULL)
  if (is.null(fam) || fam$family != "binomial" || fam$link != "logit") return(empty)
  mf <- stats::model.frame(model)
  if (!all(c(focal, by) %in% names(mf))) return(empty)
  unmapped <- setdiff(unique(as.character(mf[[by]])), names(group_of))
  if (length(unmapped) > 0) {
    warning("resource_contrasts_for_fit: ", scope, "/", analysis, " has ", by,
            " level(s) with no resource group: ", paste(unmapped, collapse = ", "), " -- skipped")
    return(empty)
  }
  tag <- function(d, scale) {
    if (nrow(d) == 0) return(NULL)
    d$scope <- scope
    d$analysis <- analysis
    d$scale <- scale
    d[RESOURCE_CONTRAST_COLUMNS]
  }
  out <- rbind(
    tag(ame_group_contrast(model, focal, by, group_of, re = re, support = support), "accuracy"),
    tag(logit_group_contrast(model, focal, by, group_of), "log-odds")
  )
  if (is.null(out)) return(empty)
  rownames(out) <- NULL
  out
}
