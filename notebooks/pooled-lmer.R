#!/usr/bin/env Rscript
#
# Pooled Global MMLU + Global PIQA mixed-effects models of `correct`, with dataset,
# model, # training examples, condition, MT quality, and code-switching metrics
# (CMI, I-index, M-index, matrix language, burstiness, memory, fluency/accuracy
# ratings) as fixed effects, and sample id + language as the only remaining grouping
# factors (random intercepts).
#
# This is a new, standalone analysis alongside -- not a replacement for --
# notebooks/lme-model-final-final.Rmd and notebooks/global-piqa-interventions-forest.R,
# which keep modeling Global MMLU and Global PIQA separately with `model` as a random
# effect. Differences from those scripts, and why:
#
#   - `dataset` (global-mmlu / global-piqa) is a fixed effect here, so the two
#     benchmarks can be pooled into one fit ("pooled" scope) or refit separately
#     ("global-mmlu"/"global-piqa" scopes) from the same code path and compared
#     side by side.
#   - `model` moves from a random intercept (1 | model) to a fixed effect, since it
#     only has 3 levels -- too few to estimate a variance component well.
#   - `mt` (machine-translation quality for the language) is added as a fixed
#     effect. See data/mt_quality.csv 
#   - `matrix_lang` is dropped by default. --include-matrix-lang
#     re-adds it in every scope, kept only where matrix_lang_qualifies() finds >= 2
#     levels each covering >= 1% of that scope's rows.
#
# A second model family (new): gaussian lmer() fits with each code-switching metric
# (cmi, m_index, i_index, burstiness, memory, accuracy_rating, fluency_rating) as the
# outcome and the training condition as a predictor --
#   <metric> ~ dataset + model + condition + train_exs + mt + (1 | language) + (1 | id)
# -- fit per scope x mt-variant alongside the correctness models above. This is the
# pooled analogue of the per-benchmark CSW-metric-as-DV models in
# global-piqa-interventions-forest.R:330-341 and fig3-qwen3-8b-sw.R:205-211, but with
# this script's own random-effects convention: dataset and model are fixed effects,
# only language and id are random (the per-benchmark scripts keep model as
# (1 | model)). The metrics are left on their own raw scale here -- unlike
# `behaviors_df`, where the same 7 columns are z-scored because they are predictors
# there -- so a condition coefficient reads as "change in CMI / M-index / rating
# points vs. the baseline reasoning model". Skip with --skip-dv-models.
#
# VIF flagging + auto-drop-and-refit: every (g)lmer fit in this script -- the
# unadjusted/adjusted correctness models and the CSW-metric DV models -- has its
# fixed-effect VIFs checked after fitting via car::vif(), which returns a plain named
# vector when every fixed term has 1 df, or a matrix with a GVIF^(1/(2*Df)) column once
# any fixed term is a factor (nearly every fit here, since dataset/model/condition are).
# Per stepVIF (https://search.r-project.org/CRAN/refmans/pedometrics/html/stepVIF.html),
# that adjusted column is on a scale comparable to sqrt(VIF), so it is compared against
# sqrt(--vif-cutoff) rather than --vif-cutoff itself; a plain VIF is compared against the
# cutoff directly. summarize_vif() (notebooks/pooled-lmer-helpers.R) implements this rule
# and records which one applied in the `vif_rule`/`vif_threshold` fit-summary columns.
# NOTE: earlier versions of this script compared the adjusted column to the raw cutoff,
# under-flagging collinearity -- re-running with the same flags now flags more terms and
# produces more "_vif-dropped" rows than before.
#
# `--vif-mode=once` (default, backward compatible) refits once with the single most
# collinear flagged term dropped (preferring train_exs/mt, since they are the terms most
# often collinear with condition -- each condition occupies a narrow train_exs band by
# construction). `--vif-mode=step` iterates stepVIF-style -- drop, refit, recompute VIF,
# repeat -- until nothing is flagged or no fixed terms remain. `--vif-mode=off` never
# refits. Either way, a refit is saved alongside the original under an `analysis` value
# suffixed "_vif-dropped" so both are visible rather than only one silently reported. See
# VIF_THRESHOLD/VIF_PREFERRED_DROPS and maybe_refit_dropping_vif() below.
#
# R^2 (new): every fit also reports MuMIn::r.squaredGLMM()'s marginal (fixed-effects-only)
# and conditional (fixed+random) R^2 in the `R2m`/`R2c` fit-summary columns (`r2_variant`
# records which of MuMIn's theoretical/delta/single shapes was used). Requires the MuMIn
# package (not on the standard library path here -- install with
# `install.packages("MuMIn", repos="https://cloud.r-project.org")`); when it is missing,
# R2m/R2c are NA with one warning rather than a failed run. Skip (e.g. for speed, since
# r.squaredGLMM() fits a null model internally) with --skip-r2.
#
# Configurable outcome/predictors/groups (new): --dv, --predictors, --groups let you fit
# a different response, fixed-effect set, or random-intercept structure than the three
# hardcoded formulas below; --add-covariates/--drop-covariates layer manual additions/
# removals on top of whichever predictor set (built-in or --predictors) is in play --
# the same lever the automatic VIF drop uses, offered by hand. Every default reproduces
# today's exact formulas (see UNADJUSTED_PREDICTORS/ADJUSTED_PREDICTORS/
# DV_MODEL_PREDICTORS in notebooks/pooled-lmer-helpers.R). --normalize=auto (default)
# z-scores every numeric fixed-effect predictor, matching this script's existing
# convention (never the DV, so a CSW metric used as an outcome stays on its raw scale);
# --normalize=none disables it.
#
# MT-quality correction: the `mt` field baked into every postprocessed row (via
# `--mt` in the shell/output-analysis*/prep-lmer/**/*.sh leaf scripts) is eng->X
# chrF2++/chrf++ from data/seamless_eval.csv / data/nllb_eval.csv for six of seven
# languages, but Malay's value (63.5) matches neither file. data/mt_quality.csv
# fixes this (Malay -> 66.3, NLLB eng_Latn-zsm_Latn). This script re-derives `mt`
# from data/mt_quality.csv and never trusts the stale in-file value (see the
# printed diff at load time) -- the postprocessed JSONL itself is not modified,
# and prep_lmer_data.py's own --mt default is fixed separately in the leaf shell
# scripts (63.5 -> 66.3) for future re-runs.
#
# Which conditions actually use our MT pipeline: only three -- "reasoning in
# English", "native-language reasoning", and "synthetically code-switched
# reasoning" (see MT_APPLIED in notebooks/pooled-lmer-helpers.R, and `mt_used` in
# the postprocessed rows) -- and the pipeline (SeamlessM4T v2 / NLLB-200 3.3B for
# Malay; arxiv/colm2026_conference.tex:489-490) is used English->target ONLY. The
# two "into English" conditions ("machine translation", "translate reasoning
# prompts into English") do not run an MT model: they source examples from the
# NLLB parallel corpus and from Global MMLU's own English translations,
# respectively (arxiv/colm2026_conference.tex:221,223) -- neither is a
# target->English MT-pipeline output. Because of this, `--mt-variant=directional`
# (which used to pick a per-condition xx2en/en2xx column) now coincides with
# `en2xx` everywhere: there is no condition to assign the xx2en column to. It is
# kept only for backward compatibility with existing command lines; data/mt_quality.csv
# still carries mt_xx2en/mt_mean for completeness. `--mt-variant=none` fits with `mt`
# left out of the model entirely, to compare against a fit that includes it.
#
# Subsetting: --datasets / --models / --languages / --conditions filter the pooled
# data before any fit. Filtering to one model or one language makes that grouping
# factor (and, for the en2xx/mean_both mt variants, `mt` itself, which is a
# per-language constant) inestimable; every formula is built by a helper
# (build_formula()) that drops any fixed term with <2 remaining levels/zero
# variance and any grouping factor with <2 remaining levels, and prints what it
# dropped. This is what makes subsetting safe (see the collinearity notes in
# notebooks/fig3-qwen3-8b-sw.R and global-piqa-interventions-forest.R, which
# previously required a hand-edited formula for every subset).
#
# Run with the conda `r` env's Rscript (R is not on PATH in this environment;
# optparse is not installed there either, hence the hand-rolled --key=value parser):
#   Rscript notebooks/pooled-lmer.R [flags]
#
# Flags (all optional; comma-separated lists have no spaces):
#   --datasets=global-mmlu,global-piqa        (default: both)
#   --models=deepseek-ai/DeepSeek-R1-Distill-Llama-8B,...   (default: all 3)
#   --languages=am,hi,id,ig,ms,sw,yo          (default: all 7)
#   --conditions=Base reasoning model,...     (default: all 7; match full labels)
#   --scopes=pooled,global-mmlu,global-piqa   (default: all 3)
#   --mt-variant=en2xx|directional|mean_both|none|all   (default: en2xx,directional,mean_both;
#                                              "all" expands to those 3 numeric variants,
#                                              not "none" -- pass it explicitly to include it)
#   --train-exs=log1p|raw                     (default: log1p)
#   --include-matrix-lang                     (default: off; any scope where it qualifies)
#   --skip-unadjusted                         (default: off; skip condition-only fits)
#   --skip-dv-models                          (default: off; skip CSW-metric-as-DV lmer fits)
#   --skip-ames                               (default: off; skip the condition AMEs (accuracy
#                                              points) computed from each unadjusted fit and
#                                              written to pooled_glmer_ames<tag>.csv)
#   --ames-interaction                        (default: off; also fit, per scope, the unadjusted
#                                              model + condition:model + condition:language
#                                              (language fixed, not (1|language)); writes its
#                                              coefs/summary (analysis "interaction"), its AMEs
#                                              to the AMEs CSV, and joint Wald tests to
#                                              pooled_glmer_interaction_tests<tag>.csv, and
#                                              per-condition Low- vs. High/Mid-resource
#                                              contrasts (AME_RESOURCE_SPLIT) to
#                                              pooled_glmer_resource_contrasts<tag>.csv)
#   --dv-models=a,b                           (default: unset = CSW_DVS, or BOUNDARY_CSW_DVS
#                                              under --coding=boundary; replaces the CSW-DV
#                                              loop's outcome list. Also accepts
#                                              MATRIX_LANG_DVS = matrix_english,matrix_other:
#                                              binomial "matrix language is English / other"
#                                              vs. "same", see derive_matrix_dvs())
#   --tag=some-label                          (suffix on every output filename)
#   --dv=correct                              (default: correct; the outcome column --
#                                              a non-default value only affects the
#                                              unadjusted/adjusted fits, not the CSW-DV loop)
#   --predictors=a,b,c                        (default: unset; replaces ALL THREE
#                                              built-in fixed-effect sets -- unadjusted,
#                                              adjusted, and CSW-metric-as-DV -- uniformly;
#                                              combine with --skip-unadjusted/
#                                              --skip-dv-models to target just one)
#   --groups=language,id                      (default: language,id; random intercepts)
#   --add-covariates=x,y / --drop-covariates=x,y   (default: none; layered on top of
#                                              whichever predictor set -- built-in or
#                                              --predictors -- is in play)
#   --vif-cutoff=4                            (default: 4; see the VIF header note above)
#   --vif-mode=off|once|step                  (default: once)
#   --normalize=auto|none                     (default: auto)
#   --family=auto|binomial|gaussian           (default: auto; overrides dv_family()'s
#                                              own 0/1-vs-continuous detection)
#   --skip-r2                                 (default: off; skip MuMIn::r.squaredGLMM())
#   --coding=dropna|boundary                  (default: dropna, unchanged behavior --
#                                              drop_na the 7 CSW metric columns before
#                                              the adjusted/behavior and CSW-DV models.
#                                              "boundary" keeps every row instead (see
#                                              recode_boundary(), pooled-lmer-helpers.R),
#                                              so the unadjusted and adjusted fits use
#                                              identical rows; requires --mmlu-dir/
#                                              --piqa-dir to point at a
#                                              postprocessed-results-*-recoded/
#                                              directory built by
#                                              scripts/recode_csw_rows.py, not the
#                                              original postprocessed-results-*/.
#   --skip-adjusted                           (default: off; skip the adjusted/behavior
#                                              correctness fits; CSW-DV fits still run)
#   --mediation                               (default: off; joint mediation analysis on each
#                                              adjusted fit: Total Effect of condition on
#                                              P(correct) split into ADE (direct) and ACME (via
#                                              the code-switching terms), plus Prop. Mediated,
#                                              per condition vs. base -- compute_mediation() in
#                                              pooled-lmer-helpers.R; written to
#                                              pooled_glmer_mediation<tag>.csv. Needs condition
#                                              in the adjusted model and train_exs out of it
#                                              (--drop-covariates=train_exs))
#   --mediation-boot=B                        (default: 0; implies --mediation; adds percentile
#                                              CIs from B cluster-bootstrap (question id) refits
#                                              of the adjusted fit, run over the scope's inner
#                                              --cores; use >= 500 for reported intervals)
#   --cores=N                                 (default: 1, sequential; >1 fits --scopes
#                                              and, within each, the CSW-DV models in
#                                              parallel via forked mclapply)
#   --save-models=<dir>                       (default: unset; save every fit to
#                                              <dir>/<tag>/<scope>__<analysis>__<mt>.rds;
#                                              never overwrites -- stops up front if the
#                                              tag dir already has models)
#   --reuse-models                            (requires --save-models; load saved fits
#                                              instead of refitting)
#   --print-formulas                          (print every regression the other flags
#                                              imply -- DV ~ IVs + random effects -- and
#                                              exit; instant, loads no data, fits nothing)
#   --fast-glmer                              (default: off; nAGQ=0 for binomial glmer
#                                              fits -- much faster, near-identical
#                                              estimates; see glmer_nagq())
#
# Example smoke run (should finish in well under a minute):
#   Rscript notebooks/pooled-lmer.R --models=Qwen/Qwen3-8B --languages=id,sw,yo \
#       --mt-variant=en2xx --tag=smoke

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
# Helpers are sourced from this script's own directory (falling back to repo_root), so a
# git worktree's copy runs with that worktree's helpers; data and outputs stay under
# repo_root either way.
script_dir <- tryCatch(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))),
                       error = function(e) file.path(repo_root, "notebooks"))

# CONDITION_LEVELS/MODEL_LEVELS/DATASET_LEVELS/MT_APPLIED/MT_VARIANT_COL/CSW_DVS/
# VIF_THRESHOLD, DEFAULT_ARGS/parse_args(), and zscore()/dv_check()/build_formula()
# all live in this sibling file -- pulled out so they can be unit-tested (see
# tests/test-pooled-lmer-helpers.R) without sourcing the rest of this script, which
# has no sourcing guard and immediately loads + fits on ~520 MB of JSONL.
source(file.path(script_dir, "pooled-lmer-helpers.R"))

# SCOPE_LABELS/DV_LABELS/DV_HEATMAP_ORDER/SIGN_FLIP_DVS/LOG_ODDS_XLAB/prettify_term()/
# mt_title_label()/forest_plot()/BEHAVIOR_TERMS (used in the --- Plots --- section
# below) live here too, shared with the standalone notebooks/pooled-lmer-forest.R
# (which reads this script's output CSVs and re-plots an arbitrary fit with no
# refitting -- see tests/test-pooled-lmer-plot-helpers.R).
source(file.path(script_dir, "pooled-lmer-plot-helpers.R"))

args <- parse_args(commandArgs(trailingOnly = TRUE), DEFAULT_ARGS)
cat("Resolved arguments:\n")
str(args)

# --print-formulas: list the regressions these flags imply and exit -- no data load, no
# fit, nothing written (preview_formulas(), pooled-lmer-helpers.R).
if (isTRUE(args$print_formulas)) {
  cat("\n", paste(preview_formulas(args), collapse = "\n"), "\n", sep = "")
  quit(save = "no", status = 0)
}

# Loaded after the --print-formulas exit above so the preview stays instant (both helper
# files are base R and source without these).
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
# --save-models without --reuse-models: stop now, before the load and any fit, if this
# tag's model directory already holds .rds files (fit_or_load() never overwrites).
assert_no_saved_models(args$save_models, args$tag, reuse = args$reuse_models)

# --- Constants ---------------------------------------------------------------
# CONDITION_LEVELS/MODEL_LEVELS/DATASET_LEVELS/MT_APPLIED/MT_VARIANT_COL/
# MT_NUMERIC_VARIANTS/CSW_DVS/VIF_THRESHOLD are defined in
# notebooks/pooled-lmer-helpers.R (sourced above).

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LMER_CONTROL <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# --- Load ----------------------------------------------------------------
# read_jsonl_flat() lives in notebooks/pooled-lmer-helpers.R (sourced above). It
# replaces the per-line loader ported from global-piqa-interventions-forest.R /
# lme-model-final-final.Rmd: same columns and values on the original postprocessed
# directories (pinned by a regression test in tests/test-pooled-lmer-helpers.R), but
# ~2x faster, and one row per line on the *-recoded/ directories, whose `instance_lid`
# array field made the old loader duplicate rows or error in bind_rows().

mmlu_dir <- if (!is.null(args$mmlu_dir) && nzchar(args$mmlu_dir)) {
  # --mmlu-dir lets a rerun against a reparsed-answer-parser prep-lmer output (see
  # shell/run-prep-lmer-global-mmlu.sh) be pointed at without touching
  # postprocessed-results-test/, which is the default and stays untouched.
  if (startsWith(args$mmlu_dir, "/")) args$mmlu_dir else file.path(repo_root, args$mmlu_dir)
} else {
  file.path(repo_root, "postprocessed-results-test")
}

piqa_dir <- if (!is.null(args$piqa_dir) && nzchar(args$piqa_dir)) {
  # --piqa-dir mirrors --mmlu-dir: lets a run point at the translated-instructions
  # postprocessed directory (no English-scaffolded prompt) instead of the default,
  # English-framed postprocessed-results-global-piqa-nonparallel/.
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
  # `content` (the full generated text) is ~0.9 GB of the loaded frame and is never used
  # below; dropping it keeps every later mutate/filter/droplevels copy small.
  part$content <- NULL
  part$dataset <- ds
  cat("  ->", nrow(part), "rows\n")
  raw_parts[[ds]] <- part
}
raw_df <- bind_rows(raw_parts)
cat("Total rows loaded:", nrow(raw_df), "\n")

# --- Subsetting (before any type coercion, so filters match plain strings) -----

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

# --- MT quality: join from data/mt_quality.csv, overriding the stale in-file `mt` --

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

# mt_directional: kept only as a backward-compatible alias for --mt-variant=directional.
# It used to select mt_xx2en for conditions assumed to consume target->English MT
# output, but no condition actually does (see MT_APPLIED's comment in
# pooled-lmer-helpers.R) -- every condition that uses our MT pipeline uses it
# English->target. So mt_directional is now identical to mt_en2xx everywhere, and
# --mt-variant=directional coincides numerically with en2xx.
raw_df$mt_directional <- raw_df$mt_en2xx

bad_mt_condition <- setdiff(unique(raw_df$condition), names(MT_APPLIED))
if (length(bad_mt_condition) > 0) {
  stop("condition value(s) missing from MT_APPLIED: ", paste(bad_mt_condition, collapse = "; "))
}

# Cross-check MT_APPLIED against the postprocessed `mt_used` field, when present
# (older postprocessed JSONL may lack it) -- a mismatch would mean MT_APPLIED is
# stale relative to how the data was actually generated.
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

# --- Type coercion ------------------------------------------------------------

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
# ids are disjoint across datasets already (MMLU: "<subject>/test/<n>"; PIQA:
# "group####_ex######_..."), but namespace them anyway so a future id-scheme
# change can't silently collide.
raw_df$id <- as.factor(paste(as.character(raw_df$dataset), raw_df$id, sep = "::"))

raw_df$train_exs <- if (identical(args$train_exs, "log1p")) log1p(raw_df$train_exs) else raw_df$train_exs

cat("\nCondition x language coverage after subsetting:\n")
print(table(raw_df$condition, raw_df$language, useNA = "ifany"))

# derive_matrix_lang()/matrix_lang_qualifies() (--include-matrix-lang) live in
# notebooks/pooled-lmer-helpers.R, shared with global-piqa-interventions-forest.R.

# zscore()/dv_check()/build_formula() are defined in notebooks/pooled-lmer-helpers.R
# (sourced above).

# Shared by fit_diagnostics() and maybe_refit_dropping_vif(). Runs car::vif() and hands
# its return value (a plain named vector, or a matrix with a GVIF^(1/(2*Df)) column once
# any fixed term is a factor) to summarize_vif() (notebooks/pooled-lmer-helpers.R), which
# applies the stepVIF-correct comparison rule: the adjusted column is compared against
# sqrt(cutoff), a plain VIF against cutoff itself -- see that file's header comment. NULL
# vif_out (car::vif() errored, e.g. fewer than 2 fixed terms survived build_formula()'s
# auto-drop) degrades to summarize_vif(NULL, ...)'s all-NA/empty result.
compute_vif_info <- function(model, cutoff = VIF_THRESHOLD) {
  vif_out <- tryCatch(car::vif(model), error = function(e) {
    cat("  VIF skipped:", conditionMessage(e), "\n"); NULL
  })
  if (!is.null(vif_out)) print(vif_out)
  summarize_vif(vif_out, cutoff)
}

.r2_warned <- FALSE
# MuMIn::r.squaredGLMM() gives marginal (fixed-effects-only) and conditional
# (fixed+random) R^2 (Nakagawa et al.); parse_r2() (pooled-lmer-helpers.R) normalizes its
# glmer (2x2, theoretical/delta rows) vs lmer (1x2) shapes. requireNamespace() (not
# library()) keeps this script runnable on a machine without MuMIn installed -- it
# degrades to NA R2m/R2c plus one warning rather than failing the run. `enabled = FALSE`
# (--skip-r2) skips the call entirely, since r.squaredGLMM() refits a null model
# internally and can be costly on the larger pooled fits.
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

# vif_info/r2 default to NULL so old call sites (fit_diagnostics(m, fi, scope, mt_variant,
# analysis)) still work, computing both internally at VIF_THRESHOLD/no-R2; passing them in
# lets the fit loop compute VIF once per fit and share it with maybe_refit_dropping_vif().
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

# If any fixed term's VIF exceeds the cutoff, refit with that term dropped and return the
# refit model + its formula_info; else return NULL. `mode = "once"` (default, backward
# compatible) drops a single term. `mode = "step"` iterates stepVIF-style -- drop the
# worst offender, refit, recompute VIF, repeat -- until nothing is flagged or no fixed
# terms remain. `mode = "off"` never refits. Preference order for which flagged term to
# drop each round: VIF_PREFERRED_DROPS (train_exs/mt, collinear with condition by
# construction -- see header comment) first, else the single highest-VIF flagged term
# (choose_vif_drop_term(), pooled-lmer-helpers.R). `fit_fn` is a one-argument closure over
# the family/data/control already in scope at the call site.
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

# --save-models/--reuse-models: every (g)lmer fit below goes through fit_saved(), which
# saves it to (or, with --reuse-models, loads it from) model_rds_path()'s .rds -- see
# fit_or_load() in pooled-lmer-helpers.R. Without --save-models it just fits. Each
# maybe_refit_dropping_vif() step is saved under the terms it has dropped so far
# (vif_refit_label()), so a reuse replays the same VIF drop sequence without refitting.
fit_saved <- function(scope, analysis, mt_variant, fit_fn) {
  fit_or_load(model_rds_path(args$save_models, args$tag, scope, analysis, mt_variant),
              fit_fn, reuse = args$reuse_models)
}
saving_refit_fn <- function(fit_fn, scope, analysis, mt_variant, full_fixed) {
  function(f) fit_saved(scope, vif_refit_label(analysis, full_fixed, f), mt_variant, function() fit_fn(f))
}

# --- Fit loop: scope x mt_variant --------------------------------------------
# --cores: scopes run in parallel (outer), and within each scope the CSW-metric-as-DV
# fits run in parallel (inner) -- par_map()/split_cores() in pooled-lmer-helpers.R.
# --cores=1 (default) is the old sequential loop. fit_scope() returns its four result
# lists, merged below in --scopes order under the same keys as before.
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

  # --- Unadjusted (condition-only) baseline: all rows, no CSW-metric drop_na ---
  if (!isTRUE(args$skip_unadjusted)) {
    candidate_fixed_unadj <- resolve_predictors(
      if (!is.null(args$predictors)) args$predictors else UNADJUSTED_PREDICTORS,
      add = args$add_covariates, drop = args$drop_covariates, dv = args$dv
    )
    # attach_mt() (pooled-lmer-helpers.R) is a no-op unless "mt" is actually in
    # candidate_fixed_unadj -- e.g. via --predictors=dataset,model,condition,train_exs,mt.
    # Unlike the adjusted/CSW-behavior loop below, this block fits once per scope (not once
    # per --mt-variant), so it requires exactly one mt_variant when "mt" is requested.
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
    # Average marginal effects of condition on P(correct), in accuracy points: overall
    # and averaged within each language / model (ames_for_fit() in pooled-lmer-helpers.R).
    if (!isTRUE(args$skip_ames)) all_ames[[key]] <- ames_for_fit(m, scope, "unadjusted")

    # --ames-interaction: the same outcome with condition:model + condition:language as
    # fixed interactions (language moved from (1|language) to fixed; see
    # interaction_formula_info()), so per-model / per-language AMEs are group-specific SFT
    # effects rather than one shared effect at different baselines. Its raw condition
    # coefficients are reference-cell effects -- read its AMEs instead. support = model +
    # language: a condition only trained for some models (the Gemma-teacher ones, Qwen3-8B
    # only) is averaged over those models' rows only, and a condition never run for a
    # language (Yoruba: native-language and synthetic-CSW reasoning) gets no AME for that
    # language and is averaged without its rows -- its condition:language term is aliased,
    # so the fit has no estimate there. No VIF refit (VIF is not meaningful here).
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
        # Focused 1-df contrasts per condition: Low- vs. High/Mid-resource languages, on the
        # accuracy (AME) and log-odds scales, plus a joint test each (AME_RESOURCE_SPLIT,
        # resource_contrasts_for_fit() in pooled-lmer-helpers.R).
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

  # --- Adjusted (behavior model), one fit per mt-variant --------------------
  # --coding=dropna (default, unchanged): drop_na on the seven CSW-metric columns --
  # rows with no code-switching inside <think> (word-level LID finds a single span,
  # or the sentence-level LID judge never rated the trace) are excluded entirely.
  # --coding=boundary: keep every row instead (see recode_boundary(),
  # notebooks/pooled-lmer-helpers.R), gating each metric/rating with its own 0/1
  # flag + z-scored-within-flag `*_w` column, so the unadjusted and adjusted fits
  # use identical rows. Requires `scope_df` to come from a
  # postprocessed-results-*-recoded/ directory (--mmlu-dir/--piqa-dir pointed at
  # scripts/recode_csw_rows.py's output), not the original postprocessed-results-*/.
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

  # CSW-metric-as-DV frame: same rows as behaviors_df, but both frames are kept on
  # their RAW scale here (mirrors csw_df in global-piqa-interventions-forest.R:163-167).
  # normalize_predictors() z-scores each fit's continuous *predictors* fresh from this
  # raw base, per mt-variant/fit below -- recomputing from the raw column each time
  # (rather than re-normalizing an already-normalized frame) is what keeps every fit's
  # z-scores numerically identical to a single upfront normalization, avoiding drift.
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
      # --mt-variant=none: fit with mt omitted entirely, to see condition's effect
      # without it, rather than selecting one of the mt_quality.csv columns.
      behaviors_df$mt <- behaviors_df[[MT_VARIANT_COL[[mt_variant]]]]
    } else {
      behaviors_df$mt <- NULL
    }
    # --skip-adjusted: skip the correctness-on-behavior fits (the slowest: binomial glmer
    # with every CSW term, plus VIF refits); the CSW-metric-as-DV fits below still run.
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

      # --coding=boundary's *_w columns are already z-scored within their own gated
      # subset by recode_boundary(), and its 0/1 flags must stay 0/1 -- both must be
      # skipped here so normalize_predictors() doesn't re-scale them over the full data.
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

      # --mediation: the adjusted fit (condition + every code-switching term) is the
      # outcome model of a joint mediation analysis -- see compute_mediation() /
      # mediation_for_fit() in pooled-lmer-helpers.R. It uses this fit, not the VIF refit:
      # collinearity among the mediators does not change their joint predictions.
      # --mediation-boot=B refits it on B question-level resamples of fit_data.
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

    # --- CSW metrics as DVs: effect of training condition on CSW behavior --------
    # Pooled analogue of global-piqa-interventions-forest.R:330-341 /
    # fig3-qwen3-8b-sw.R:205-211, but with this script's own RE structure (dataset
    # and model fixed, only language/id random). Fit on csw_df, where the metrics
    # are still on their raw scale (see header comment / csw_df construction above).
    if (!isTRUE(args$skip_dv_models)) {
      dv_base_predictors <- if (!is.null(args$predictors)) args$predictors else DV_MODEL_PREDICTORS
      if (include_mt) {
        csw_df$mt <- csw_df[[MT_VARIANT_COL[[mt_variant]]]]
      } else {
        csw_df$mt <- NULL
      }

      # --coding=boundary adds the three boundary-switch flags as DVs (fit as
      # binomial via dv_family()'s existing 0/1-column auto-detection). Every
      # continuous metric DV (including fluency_rating/accuracy_rating) is fit only
      # on the rows where it is defined/rated: csw_df carries the raw (un-gated)
      # metric columns with real NA/NaN for undefined rows, and lmer()/glmer()'s
      # default na.omit drops exactly those rows for that one DV's fit -- no extra
      # subsetting code needed, and dropna-mode's behavior is unchanged (csw_df
      # already has no NAs there, since it inherited the joint drop_na above).
      dv_list <- resolve_dv_list(args)
      # --dv-models=matrix_english,matrix_other: add those 0/1 columns (each level vs.
      # "same"; derive_matrix_dvs()) to csw_df only when requested.
      if (any(MATRIX_LANG_DVS %in% dv_list)) csw_df <- derive_matrix_dvs(csw_df)
      # One DV per fit_one_dv() call, run in parallel over dv_list under --cores (inner
      # budget from split_cores()). Each returns its main fit's and (if any) its
      # "_vif-dropped" refit's rows, keyed exactly as the old sequential loop keyed them.
      # 0/1 DVs (the boundary flags) are fit binomial, per dv_family(); every other DV is
      # gaussian lmer as before.
      fit_one_dv <- function(dv) {
        # --coding=boundary: word-level metric DVs fit only on intra_reasoning_csw == 1
        # rows (two-part model; see dv_fit_data()). Otherwise dv_data is csw_df.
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
        # tryCatch() inside fit_saved(), so a failed fit is skipped (and not saved) while
        # fit_or_load()'s refuse-to-overwrite error still stops the run.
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

# Condition AMEs (accuracy points) from the unadjusted fits; plotted by
# notebooks/pooled-lmer-ames.R.
ames_df <- bind_rows(all_ames)
if (nrow(ames_df) > 0) {
  ames_path <- file.path(results_dir, paste0("pooled_glmer_ames", tag_suffix, ".csv"))
  write.csv(ames_df, ames_path, row.names = FALSE)
  cat("Saved:", ames_path, "\n")
}
# --ames-interaction: joint Wald tests "the SFT effect does not differ by model / language".
int_tests_df <- bind_rows(all_int_tests)
if (nrow(int_tests_df) > 0) {
  int_tests_path <- file.path(results_dir, paste0("pooled_glmer_interaction_tests", tag_suffix, ".csv"))
  write.csv(int_tests_df[c("scope", "term_group", "df", "chisq", "p.value")], int_tests_path, row.names = FALSE)
  cat("Saved:", int_tests_path, "\n")
}
# --ames-interaction: per-condition Low- vs. High/Mid-resource contrasts (both scales).
resource_df <- bind_rows(all_resource)
if (nrow(resource_df) > 0) {
  resource_path <- file.path(results_dir, paste0("pooled_glmer_resource_contrasts", tag_suffix, ".csv"))
  write.csv(resource_df, resource_path, row.names = FALSE)
  cat("Saved:", resource_path, "\n")
}

# --mediation: ACME / ADE / Total Effect / Prop. Mediated per condition, from the adjusted fits.
mediation_df <- bind_rows(all_mediation)
if (nrow(mediation_df) > 0) {
  mediation_path <- file.path(results_dir, paste0("pooled_glmer_mediation", tag_suffix, ".csv"))
  write.csv(mediation_df, mediation_path, row.names = FALSE)
  cat("Saved:", mediation_path, "\n")
}

# CSW-metric-as-DV fits: separate files, not appended to the two above. tidy() on
# an lmerTest fit adds a `df` (Satterthwaite) column that the glmer fits above do
# not have, so bind_rows()-ing them into coefs_df would add an all-NA column to
# that file's existing schema.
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

# --- Plots ---------------------------------------------------------------
# Faceted by scope (pooled / global-mmlu / global-piqa side by side), one set per
# mt-variant, plus a single unadjusted-condition plot (mt-variant-independent).

# SCOPE_LABELS/DV_LABELS/DV_HEATMAP_ORDER/SIGN_FLIP_DVS/LOG_ODDS_XLAB/prettify_term()/
# mt_title_label()/forest_plot() moved to notebooks/pooled-lmer-plot-helpers.R (sourced
# near the top of this script), shared with notebooks/pooled-lmer-forest.R.

if (nrow(coefs_df) > 0) {
  coefs_df <- coefs_df %>% mutate(scope_label = factor(SCOPE_LABELS[scope], levels = unname(SCOPE_LABELS)))

  # Unadjusted condition-only forest (mt-variant-independent): the multi-panel
  # SFT-intervention plot (one panel per scope: pooled / global-mmlu / global-piqa).
  # Facet labels carry each scope's own fit's R2m/R2c (scope_label_with_r2(),
  # pooled-lmer-plot-helpers.R) -- this overrides the plain scope_label set above for
  # this plot only; the adjusted/DV/heatmap plots below keep the plain SCOPE_LABELS name.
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

  # Same plot for the VIF-dropped refit, when --vif-mode triggered one for at least one
  # scope (e.g. train_exs is nested within condition bands, so it commonly is): those
  # coefficients were already written to pooled_glmer_coefs*.csv, but not otherwise plotted.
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

    # BEHAVIOR_TERMS (notebooks/pooled-lmer-plot-helpers.R) replaces the literal vector
    # formerly hardcoded here; set-equality is pinned by a test in
    # tests/test-pooled-lmer-plot-helpers.R.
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

# --- DV plots: effect of condition on each CSW metric -------------------------
# Excludes "_vif-dropped" rows from the plots (they're diagnostic refits, saved to
# CSV above but not mixed into the headline figures alongside the primary fit).

if (nrow(dv_coefs_df) > 0) {
  dv_coefs_plot_df <- dv_coefs_df %>%
    filter(!grepl("_vif-dropped$", analysis)) %>%
    mutate(scope_label = factor(SCOPE_LABELS[scope], levels = unname(SCOPE_LABELS)))

  for (mt_variant in args$mt_variant) {
    dv_mt <- dv_coefs_plot_df %>% filter(mt_variant == !!mt_variant, str_detect(term, "^condition"))
    if (nrow(dv_mt) == 0) next

    # One condition forest per DV (reuses forest_plot(), already faceted by scope).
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

    # Condition x outcome heatmap (ported from
    # global-piqa-interventions-forest.R:400-495), faceted by scope. Pooled DVs sit
    # on very different scales (CMI ~0-50, M-index/I-index ~0-1, ratings 1-3), so
    # unlike the single-benchmark port the fill is scaled within each row; the raw
    # estimates are in pooled_csw_dv_coefs.csv. Arithmetic/plotting live in
    # heatmap_fill_values()/heatmap_row_factor()/heatmap_plot()
    # (notebooks/pooled-lmer-plot-helpers.R), shared with the standalone
    # notebooks/pooled-lmer-heatmap.R so the two cannot drift apart.
    heat <- dv_mt %>% mutate(condition = sub("^condition", "", term))
    heat <- heatmap_fill_values(heat, value_col = "estimate", row_col = "dv", p_col = "p.value",
                                scale = "row", sign_flip = SIGN_FLIP_DVS)
    # --coding=boundary: CSW-metric rows are labelled "(within CSW)" (see dv_fit_data()).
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
