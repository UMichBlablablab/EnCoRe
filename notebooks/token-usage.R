#!/usr/bin/env Rscript
# Effect of each SFT task on tokens generated per response (Table 7, Figure 4b).
#   Rscript notebooks/token-usage.R --out=CSV [--mmlu-dir=DIR] [--piqa-dir=DIR] [--cores=4]
# Reads the evaluation outputs linked by shell/fetch-encore.sh; an existing --out is not overwritten.

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "token-usage-helpers.R"))

argv <- commandArgs(trailingOnly = TRUE)
flag <- function(name, default = NULL) {
  hit <- grep(paste0("^--", name, "="), argv, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[length(hit)]) else default
}
out_path <- flag("out")
if (is.null(out_path)) stop("--out=<csv> is required")
if (file.exists(out_path)) stop("Output exists: ", out_path)
dirs <- c("global-mmlu" = flag("mmlu-dir", file.path(repo_root, "postprocessed-results-test-recoded-v2")),
          "global-piqa" = flag("piqa-dir", file.path(
            repo_root, "postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2")))

read_file <- function(path) {
  con <- file(path, encoding = "UTF-8")
  on.exit(close(con))
  lines <- gsub("\\bNaN\\b", "null", readLines(con, warn = FALSE), perl = TRUE)
  rows <- lapply(lines, function(l) jsonlite::fromJSON(l)[c("id", "model", "condition", "language", "gen_tokens")])
  do.call(rbind, lapply(rows, function(r) as.data.frame(r, stringsAsFactors = FALSE)))
}
load_dir <- function(dataset) {
  files <- list.files(dirs[[dataset]], pattern = "\\.jsonl$", full.names = TRUE)
  if (!length(files)) stop("No .jsonl files in ", dirs[[dataset]])
  d <- do.call(rbind, parallel::mclapply(files, read_file, mc.cores = as.integer(flag("cores", "4"))))
  d$dataset <- dataset
  d$model <- sub("^.*/", "", d$model)
  d
}

d <- prep_token_data(do.call(rbind, lapply(names(dirs), load_dir)))
cat("Fitting on", nrow(d), "responses\n")
fits <- token_ratios(fit_token_model(d))
fits$n <- nrow(d)
dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
write.csv(fits, out_path, row.names = FALSE)
print(fits[c("condition", "pct_change", "pct_lo", "pct_hi")], digits = 3)
