#!/usr/bin/env Rscript
# Figure 4: mediated accuracy gains (ACME) and test-time token change per SFT task.
#   Rscript notebooks/paper-mediation-tokens.R [--mediation-tag=TAG] [--tokens=CSV] [--out=PDF]
#       [--width=7] [--height=2.4] [--force]

suppressPackageStartupMessages(library(ggplot2))

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "paper-forest-helpers.R"))
source(file.path(repo_root, "notebooks", "paper-effect-mediation-helpers.R"))

argv <- commandArgs(trailingOnly = TRUE)
flag <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), argv, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[length(hit)]) else default
}
tag <- flag("mediation-tag", "mediation-boot500-rescored-valid")
tokens_path <- flag("tokens", file.path(repo_root, "results", "token-usage", "token_fits_valid.csv"))
out_path <- flag("out", file.path(repo_root, "figures", "pooled-lmer", paste0("mediation-tokens_", tag, ".pdf")))
check_output_path(out_path, "--force" %in% argv)

mediation <- read.csv(file.path(repo_root, "results", "pooled-lmer", paste0("pooled_glmer_mediation_", tag, ".csv")),
                      stringsAsFactors = FALSE)
acme <- paper_acme(mediation)
tokens <- paper_token_change(read.csv(tokens_path, stringsAsFactors = FALSE))
by_lang <- paper_acme(mediation, by = "language", term = PAPER_MT_TERM)

task_levels <- rev(paper_task_order(acme, tokens))
acme$label <- factor(acme$task, levels = task_levels)
tokens$label <- factor(tokens$task, levels = task_levels)
by_lang$label <- factor(paper_language_label(by_lang$by_level),
                        levels = paper_language_label(by_lang$by_level)[order(by_lang$estimate)])
group <- paper_resource_group(by_lang$by_level)
by_lang$group <- factor(paste0(group, "-\nresource"), levels = paste0(levels(group), "-\nresource"))

panel <- function(d, title, xlab, y_labels = TRUE) {
  p <- ggplot(d, aes(estimate, label, color = sig)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey40", linewidth = 0.4) +
    geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = 0.25, linewidth = 0.4, orientation = "y") +
    geom_point(aes(shape = sig), size = 1.8, fill = "white") +
    scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 21), guide = "none") +
    scale_color_manual(values = c(`TRUE` = "black", `FALSE` = "grey45"), guide = "none") +
    labs(title = title, x = xlab, y = NULL) +
    theme_classic(base_size = 8, base_family = "TeXGyreTermes") +
    theme(axis.text = element_text(color = "black", size = 8), axis.line.y = element_blank(),
          axis.ticks.y = element_blank(), panel.grid.major.x = element_line(color = "grey88", linewidth = 0.3),
          plot.title = element_text(size = 8, face = "bold", hjust = 0.5), strip.background = element_blank(),
          strip.text.y = element_text(size = 8, face = "bold", angle = 0, hjust = 0))
  if (y_labels) p else p + theme(axis.text.y = element_blank())
}

acme_lab <- "ACME (pp): Gain in\ntask accuracy mediated\nby code-switching"
cowplot::set_null_device(function(width, height) grDevices::cairo_pdf(tempfile(fileext = ".pdf"), width, height))
fig <- cowplot::plot_grid(
  panel(acme, "(a) All SFT interventions", acme_lab),
  panel(tokens, "(b) All SFT interventions", "Change in tokens\ngenerated per response (%)", y_labels = FALSE),
  panel(by_lang, "(c) Open-domain MT SFT only", acme_lab) + facet_grid(group ~ ., scales = "free_y", space = "free_y"),
  nrow = 1, rel_widths = c(1.65, 1, 1.45), align = "h", axis = "tb")

dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
ggsave(out_path, fig, width = as.numeric(flag("width", "7")), height = as.numeric(flag("height", "2.4")),
       device = cairo_pdf)
message("Wrote ", out_path)
