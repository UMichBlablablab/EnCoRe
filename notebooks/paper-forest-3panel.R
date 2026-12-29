#!/usr/bin/env Rscript
# Forest plot of each behavior's association with accuracy (Figures 3 and 5, left).
#   Rscript notebooks/paper-forest-3panel.R [flags]
#   --tag=TAG                          read results/pooled-lmer/pooled_glmer_coefs_<tag>.csv
#   --analysis=adjusted_vif-dropped    --allow-missing-terms
#   --out=PDF  --width=5.5  --height=3.6  --force (overwrite)
suppressPackageStartupMessages({
  library(ggplot2)
  library(stringr)
})

PAPER_FONT <- "TeXGyreTermes"

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
script_dir <- tryCatch(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))),
                       error = function(e) file.path(repo_root, "notebooks"))
source(file.path(script_dir, "paper-forest-helpers.R"))

argv <- commandArgs(trailingOnly = TRUE)
flag <- function(name, default = NULL) {
  hit <- grep(paste0("^--", name, "="), argv, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[length(hit)]) else default
}
tag <- flag("tag", "final")
analysis <- flag("analysis", "adjusted_vif-dropped")
allow_missing_terms <- "--allow-missing-terms" %in% argv
width <- as.numeric(flag("width", "5.5"))
height <- as.numeric(flag("height", "3.6"))
force <- "--force" %in% argv
suffix <- if (nzchar(tag)) paste0("_", tag) else ""
results_dir <- file.path(repo_root, "results", "pooled-lmer")
out_path <- flag("out", file.path(repo_root, "figures", "pooled-lmer",
                                  paper_forest_out_name(analysis, "en2xx", tag)))
check_output_path(out_path, force)

coefs_df <- read.csv(file.path(results_dir, paste0("pooled_glmer_coefs", suffix, ".csv")), stringsAsFactors = FALSE)
summary_df <- read.csv(file.path(results_dir, paste0("pooled_lmer_fit_summary", suffix, ".csv")), stringsAsFactors = FALSE)
d <- paper_forest_data(coefs_df, summary_df, analysis = analysis, allow_missing_terms = allow_missing_terms)

p <- ggplot(d, aes(x = estimate, y = label)) +
  geom_hline(yintercept = seq_along(levels(d$label)), color = "grey92", linewidth = 0.3) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40", linewidth = 0.4) +
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = 0.3, linewidth = 0.4, orientation = "y") +
  geom_point(size = 1.3) +
  scale_y_discrete(labels = function(x) str_wrap(x, width = 38)) +
  facet_wrap(~ panel, nrow = 1, labeller = as_labeller(function(x) sub(" (", "\n(", x, fixed = TRUE))) +
  labs(x = LOG_ODDS_XLAB, y = NULL) +
  theme_classic(base_size = 8, base_family = PAPER_FONT) +
  theme(
    axis.text = element_text(color = "black", size = 7),
    axis.text.y = element_text(lineheight = 0.9),
    axis.line = element_line(linewidth = 0.3),
    axis.ticks = element_line(linewidth = 0.3),
    strip.background = element_blank(),
    strip.text = element_text(size = 8, face = "bold", lineheight = 0.95, margin = margin(b = 3)),
    panel.spacing.x = unit(0.8, "lines"),
    plot.margin = margin(4, 6, 4, 4)
  )

ggsave(out_path, plot = p, width = width, height = height, device = cairo_pdf)
cat("Saved:", out_path, "\n")
