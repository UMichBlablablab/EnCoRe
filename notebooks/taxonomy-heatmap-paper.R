#!/usr/bin/env Rscript
#
# Paper (ICLR) version of the Figure 2 left panel, replotted from the per-language
# summary CSV that notebooks/taxonomy-lmer-recoded.R writes. It refits nothing.
#   - Languages are grouped into High-, Mid- and Low-resource panels, using Global MMLU's
#     resource column. Thai and Burmese are not in Global MMLU and are placed by Joshi et
#     al. (2020) class; see TAXONOMY_RESOURCE_LEVELS in pooled-lmer-plot-helpers.R.
#   - Share rows and within-code-switching rows form two blocks. The latter are marked
#     "*", and the legend explains the star.
#
# Usage:
#   Rscript notebooks/taxonomy-heatmap-paper.R [--in=<csv>] [--out=<pdf>] [--overwrite]
# Defaults:
#   --in  = results/taxonomy-lmer/taxonomy_heatmap_summary_boundary_rescored.csv
#   --out = figures/taxonomy-lmer/taxonomy_behaviors_heatmap_boundary_rescored.pdf
# An existing --out is kept unless --overwrite is given.

suppressPackageStartupMessages(library(ggplot2))

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))

args <- list(
  `in` = "results/taxonomy-lmer/taxonomy_heatmap_summary_boundary_rescored.csv",
  out = "figures/taxonomy-lmer/taxonomy_behaviors_heatmap_boundary_rescored.pdf",
  overwrite = FALSE, width = 6.5, height = 3.6
)
for (a in commandArgs(trailingOnly = TRUE)) {
  if (a == "--overwrite") { args$overwrite <- TRUE; next }
  kv <- regmatches(a, regexec("^--(in|out|width|height)=(.*)$", a))[[1]]
  if (length(kv) != 3) stop("unknown argument: ", a)
  args[[kv[2]]] <- if (kv[2] %in% c("width", "height")) as.numeric(kv[3]) else kv[3]
}
abs_path <- function(p) if (startsWith(p, "/")) p else file.path(repo_root, p)
in_csv <- abs_path(args$`in`)
out_pdf <- abs_path(args$out)
if (file.exists(out_pdf) && !args$overwrite) stop(out_pdf, " exists; pass --overwrite to replace it")

heat <- read.csv(in_csv, stringsAsFactors = FALSE)
p <- taxonomy_heatmap_plot(heat)
ggsave(out_pdf, plot = p, width = args$width, height = args$height, device = cairo_pdf)
cat("Saved:", out_pdf, "\n")
