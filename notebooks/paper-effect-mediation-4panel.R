#!/usr/bin/env Rscript
#
# Plots figure showing four panels
#   (a) Low resource languages - High/Mid resource languages difference in each SFT task's accuracy gain
#   (b) ACME of each SFT task (code-switching behaviors treated as mediator between SFT task and reasoning task eval accuracy)
#   (c) accuracy gain from machine-translation (MT) SFT 
#   (d) ACME of MT SFT                                           
# All panels plotted in percentage points with 95% CIs (computed by bootstrap for the ACME when available); 
# filled point = interval excludes 0. 
#
# Sources: (a) results/pooled-lmer/pooled_glmer_resource_contrasts_<contrasts-tag>.csv,
# (c) pooled_glmer_ames_<contrasts-tag>.csv, (b)/(d) pooled_glmer_mediation_<mediation-tag>.csv.
#
# Run with the conda `r` env's Rscript:
#   Rscript notebooks/paper-effect-mediation-4panel.R [flags]
#
# Flags (all optional):
#   --contrasts-tag=ames-resource      tag of the resource-contrast / AME run for naming the outputs
#   --mediation-tag=mediation-boot500  tag of the mediation run for naming the outputs
#   --scope=pooled                     scope of the (a)/(c) rows (mediation is pooled only)
#   --analysis=interaction             which fit's (a)/(c) rows
#   --out=<path>     default figures/pooled-lmer/effect-mediation-4panel_<tags>.pdf
#   --width=5.5      inches (ICLR \textwidth)
#   --height=3.6     inches
#   --force          overwrite an existing --out file

suppressPackageStartupMessages({
  library(ggplot2)
})

PAPER_FONT <- "TeXGyreTermes"

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
script_dir <- tryCatch(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))),
                       error = function(e) file.path(repo_root, "notebooks"))
source(file.path(script_dir, "paper-heatmap-helpers.R"))  # paper_condition_short()
source(file.path(script_dir, "paper-forest-helpers.R"))   # check_output_path()
source(file.path(script_dir, "paper-accuracy-by-language-helpers.R"))
source(file.path(script_dir, "paper-effect-mediation-helpers.R"))

argv <- commandArgs(trailingOnly = TRUE)
flag <- function(name, default = NULL) {
  hit <- grep(paste0("^--", name, "="), argv, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[length(hit)]) else default
}
contrasts_tag <- flag("contrasts-tag", "ames-resource")
mediation_tag <- flag("mediation-tag", "mediation-boot500")
scope <- flag("scope", "pooled")
analysis <- flag("analysis", "interaction")
width <- as.numeric(flag("width", "5.5"))
height <- as.numeric(flag("height", "3.6"))
force <- "--force" %in% argv
out_path <- flag("out", file.path(repo_root, "figures", "pooled-lmer",
                                  paper_effect_mediation_out_name(contrasts_tag, mediation_tag)))
check_output_path(out_path, force)

results_dir <- file.path(repo_root, "results", "pooled-lmer")
read_tagged <- function(stem, tag) {
  read.csv(file.path(results_dir, paste0(stem, if (nzchar(tag)) paste0("_", tag) else "", ".csv")),
           stringsAsFactors = FALSE)
}
contrasts_df <- read_tagged("pooled_glmer_resource_contrasts", contrasts_tag)
ames_df <- read_tagged("pooled_glmer_ames", contrasts_tag)
mediation_df <- read_tagged("pooled_glmer_mediation", mediation_tag)

# --- data: top row by task, bottom row by language (MT) -----------------------------
contrast <- paper_resource_contrast_by_task(contrasts_df, scope = scope, analysis = analysis)
acme_task <- paper_acme(mediation_df)
task_levels <- rev(paper_task_order(contrast, acme_task))  # first = top
contrast$label <- factor(contrast$task, levels = task_levels)
acme_task$label <- factor(acme_task$task, levels = task_levels)

gain <- paper_gain_by_language(ames_df, scope = scope, analysis = analysis)
acme_lang <- paper_acme(mediation_df, by = "language", term = PAPER_MT_TERM)
names(acme_lang)[names(acme_lang) == "by_level"] <- "language"
unmatched <- union(setdiff(gain$language, acme_lang$language), setdiff(acme_lang$language, gain$language))
if (length(unmatched)) stop("Language(s) not in both the gain and the ACME rows: ", paste(unmatched, collapse = ", "))
lang_levels <- rev(paper_language_label(paper_language_order(gain$language, gain$estimate)))
shape_lang <- function(d) {
  d$label <- factor(paper_language_label(d$language), levels = lang_levels)
  d$group <- factor(paste0(paper_resource_group(d$language), "-\nresource"),
                    levels = paste0(PAPER_RESOURCE_GROUPS, "-\nresource"))
  d
}
gain <- shape_lang(gain)
acme_lang <- shape_lang(acme_lang)

# (b) and (d) are the same quantity, so they share one x-range.
acme_xlim <- range(c(acme_task$conf.low, acme_task$conf.high, acme_lang$conf.low, acme_lang$conf.high, 0))
acme_xlim <- acme_xlim + c(-1, 1) * 0.04 * diff(acme_xlim)

# --- panels -----------------------------------------------------------------------
paper_theme <- theme_classic(base_size = 8, base_family = PAPER_FONT) +
  theme(
    axis.text = element_text(color = "black", size = 7),
    axis.line = element_line(linewidth = 0.3),
    axis.ticks = element_line(linewidth = 0.3),
    plot.title = element_text(size = 8, face = "bold", hjust = 0, margin = margin(b = 3)),
    plot.title.position = "panel",
    strip.background = element_blank(),
    strip.text.y = element_text(size = 7, face = "bold", angle = 0, hjust = 0, lineheight = 0.9),
    panel.spacing.y = unit(0.5, "lines"),
    plot.margin = margin(4, 6, 4, 4)
  )

panel <- function(d, title, xlab, y_labels = TRUE, by_group = FALSE, strips = FALSE, xlim = NULL) {
  p <- ggplot(d, aes(x = estimate, y = label)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey40", linewidth = 0.4) +
    geom_errorbar(aes(xmin = conf.low, xmax = conf.high), width = 0, linewidth = 0.4, orientation = "y") +
    geom_point(aes(shape = sig), size = 1.4, fill = "white") +
    scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 21), guide = "none") +
    labs(title = title, x = xlab, y = NULL) +
    paper_theme
  if (by_group) p <- p + facet_grid(group ~ ., scales = "free_y", space = "free_y")
  if (!strips) p <- p + theme(strip.text.y = element_blank())
  if (!y_labels) p <- p + theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
  if (!is.null(xlim)) p <- p + coord_cartesian(xlim = xlim)
  p
}

acme_xlab <- "ACME (pp)"
p_a <- panel(contrast, "(a) Low \u2212 High/Mid difference in gain", "Difference in accuracy gain (pp)")
p_b <- panel(acme_task, "(b) Gain via code-switching behaviors", acme_xlab, y_labels = FALSE, xlim = acme_xlim)
p_c <- panel(gain, "(c) Machine translation: gain by language", "Accuracy gain (pp)", by_group = TRUE)
p_d <- panel(acme_lang, "(d) Machine translation: gain via behaviors", acme_xlab, y_labels = FALSE,
             by_group = TRUE, strips = TRUE, xlim = acme_xlim)

cowplot::set_null_device(function(width, height) grDevices::cairo_pdf(tempfile(fileext = ".pdf"), width, height))
# Align each column's panels
left <- cowplot::align_plots(p_a, p_c, align = "v", axis = "lr")
right <- cowplot::align_plots(p_b, p_d, align = "v", axis = "lr")
row <- function(l, r) cowplot::plot_grid(l, r, nrow = 1, rel_widths = c(1.2, 1))
fig <- cowplot::plot_grid(row(left[[1]], right[[1]]), row(left[[2]], right[[2]]), ncol = 1,
                          rel_heights = c(1, 1.12))

dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
ggsave(out_path, fig, width = width, height = height, device = cairo_pdf)
message("Wrote ", out_path)
