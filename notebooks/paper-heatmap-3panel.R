#!/usr/bin/env Rscript
#
# Paper (ICLR) figure: three-panel heatmap -- Pooled | Global MMLU | Global PIQA -- of each
# fine-tuning intervention's effect on each code-switching behavior (the `dv:<x>_vif-dropped`
# lmer/glmer fits in pooled_csw_dv_coefs_<tag>.csv), relative to the baseline reasoning model.
# Same coefficients as notebooks/pooled-lmer-heatmap.R --orient-by=...
#
# Color is oriented per (scope, behavior) by the adjusted_vif-dropped behavior -> accuracy
# fit (pooled_glmer_coefs_<orient-tag>.csv): blue = the intervention moved the behavior in
# the direction associated with higher accuracy on that dataset; scaled within each row.
#
# Run with the conda `r` env's Rscript:
#   Rscript notebooks/paper-heatmap-3panel.R [flags]
#
# Flags (all optional):
#   --tag=final4heatmap    read results/pooled-lmer/pooled_csw_dv_coefs_<tag>.csv
#   --orient-tag=final     read results/pooled-lmer/pooled_glmer_coefs_<orient-tag>.csv
#   --out=<path>           default figures/pooled-lmer/heatmap-3panel-oriented[_vif-dropped]-en2xx_<orient-tag>
#                          [_matrix][_hatched].pdf (paper_heatmap_out_name(); with the other defaults,
#                          heatmap-3panel-oriented_vif-dropped-en2xx_final.pdf)
#   --dv-analysis=vif-dropped   which DV fits: the `dv:<x>_vif-dropped` refits (default) or `full`
#                          (the plain `dv:<x>` fits, e.g. from a --vif-mode=off run, which has no refits)
#   --orient-analysis=adjusted_vif-dropped   which rows of the orienting CSV define the color
#                          direction (e.g. `adjusted` for a --vif-mode=off accuracy fit)
#   --scopes=a,b           panels to draw (default pooled,global-mmlu,global-piqa); e.g.
#                          --scopes=global-mmlu for one panel; default --out gains a "_<scopes>" suffix
#   --omit-rows=a,b        drop these DV rows (e.g. intra_reasoning_csw when the orienting fit has
#                          no term for it)
#   --width=5.5            inches (ICLR \textwidth)
#   --height=4.6           inches (default 5.3 with --matrix-tag: 11 rows instead of 9)
#   --force                overwrite an existing --out
#   --matrix-tag=final4heatmap_matrix   also read pooled_csw_dv_coefs_<matrix-tag>.csv (from
#                          pooled-lmer.R --dv-models=matrix_english,matrix_other) and add the
#                          two matrix-language rows
#   --hatch-ns             draw cells whose behavior has a non-significant (p >= .05) effect
#                          on accuracy in that dataset as colored diagonal stripes
#   --narrative            single-panel layout 
#                          rows split into "predicts accuracy" / "no clear link" (faded) groups,
#                          columns split into translation tasks / reasoning demonstrations, 
#                          a ↑/↓ direction mark per row, white stars on dark cells,
#                          Replaces --hatch-ns; default --height is 3.3
#   --show-estimates       with --narrative: significant cells print the unscaled SFT effect
#                          before the stars (e.g. "+0.12***"; paper_cell_label()). Rows are on
#                          different scales, so compare within a row only.
#   --focused              implies --narrative --show-estimates, slimmed down: only behaviors that
#                          significantly predict accuracy, in a top block (higher values predict higher
#                          accuracy) and a bottom block (lower) separated by a gap instead of ↑/↓ marks;
#                          rows ordered within block by the open-domain MT effect (most beneficial on
#                          top); estimates to 2 decimals with stars below (paper_cell_label_2dp()); 
#                          no color-bar title or arrow key; default --height is 2.6

suppressPackageStartupMessages({
  library(ggplot2)
  library(stringr)
})

PAPER_FONT <- "TeXGyreTermes"

repo_root <- Sys.getenv("CSR_ROOT", unset = getwd())
source(file.path(repo_root, "notebooks", "pooled-lmer-helpers.R"))
source(file.path(repo_root, "notebooks", "pooled-lmer-plot-helpers.R"))
source(file.path(repo_root, "notebooks", "paper-heatmap-helpers.R"))

argv <- commandArgs(trailingOnly = TRUE)
flag <- function(name, default = NULL) {
  hit <- grep(paste0("^--", name, "="), argv, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[length(hit)]) else default
}
tag <- flag("tag", "final4heatmap")
orient_tag <- flag("orient-tag", "final")
width <- as.numeric(flag("width", "5.5"))
force <- "--force" %in% argv
hatch_ns <- "--hatch-ns" %in% argv
focused <- "--focused" %in% argv
narrative <- "--narrative" %in% argv || focused
if (narrative && hatch_ns) stop("--narrative replaces --hatch-ns (n.s. rows get their own faded group); pass one")
show_estimates <- "--show-estimates" %in% argv || focused
if (show_estimates && !narrative) stop("--show-estimates needs --narrative")
matrix_tag <- flag("matrix-tag", NULL)
dv_analysis <- match.arg(flag("dv-analysis", "vif-dropped"), c("vif-dropped", "full"))
orient_analysis <- flag("orient-analysis", "adjusted_vif-dropped")
scopes <- strsplit(flag("scopes", paste(names(PAPER_HEATMAP_SCOPE_LABELS), collapse = ",")), ",")[[1]]
omit_rows <- flag("omit-rows", NULL)
omit_rows <- if (is.null(omit_rows)) character(0) else strsplit(omit_rows, ",")[[1]]
height <- as.numeric(flag("height", if (focused) "2.6" else if (narrative) "3.3" else if (is.null(matrix_tag)) "4.6" else "5.3"))
results_dir <- file.path(repo_root, "results", "pooled-lmer")
out_path <- flag("out", file.path(repo_root, "figures", "pooled-lmer",
                                  paper_heatmap_out_name(orient_tag, dv_analysis,
                                                         matrix = !is.null(matrix_tag), hatched = hatch_ns,
                                                         scopes = scopes, narrative = narrative,
                                                         estimates = show_estimates, focused = focused)))
check_output_path(out_path, force)

suffix <- function(t) if (nzchar(t)) paste0("_", t) else ""
dv_coefs <- read.csv(file.path(results_dir, paste0("pooled_csw_dv_coefs", suffix(tag), ".csv")), stringsAsFactors = FALSE)
orient_coefs <- read.csv(file.path(results_dir, paste0("pooled_glmer_coefs", suffix(orient_tag), ".csv")), stringsAsFactors = FALSE)
if (!is.null(matrix_tag)) {
  matrix_path <- file.path(results_dir, paste0("pooled_csw_dv_coefs", suffix(matrix_tag), ".csv"))
  if (!file.exists(matrix_path)) {
    stop("Matrix-language DV coefficients not found: ", matrix_path,
         " -- run notebooks/pooled-lmer.R --dv-models=matrix_english,matrix_other --tag=", matrix_tag, " (see README)")
  }
  # Shared columns only: an all-binomial run's CSV has no `df` (glmer reports none).
  matrix_coefs <- read.csv(matrix_path, stringsAsFactors = FALSE)
  shared <- intersect(names(dv_coefs), names(matrix_coefs))
  dv_coefs <- rbind(dv_coefs[, shared], matrix_coefs[, shared])
}
d <- paper_heatmap_data(dv_coefs, orient_coefs, include_matrix = !is.null(matrix_tag),
                        orient_analysis = orient_analysis,
                        dv_analysis_suffix = if (dv_analysis == "vif-dropped") "_vif-dropped" else "",
                        omit_dvs = omit_rows, scopes = scopes)
# --hatch-ns: n.s. cells get no solid fill (na.value = white); hatch_segments() stripes
# them instead, colored through the same scale via the shared colour aesthetic.
d$tile_fill <- if (hatch_ns) ifelse(!is.na(d$benefit_ns) & d$benefit_ns, NA, d$fill_value) else d$fill_value
hatch <- if (hatch_ns) hatch_segments(d, n_lines = 4) else hatch_segments(d[0, ])

if (focused) {
  d <- paper_heatmap_focused(paper_heatmap_narrative(d))
  d$cell_text <- paper_cell_label_2dp(d$estimate, d$sig)
  # Two unlabeled row blocks (the caption explains them); the y strips are blanked so the
  # gap between blocks is just panel.spacing.y.
  p <- ggplot(d, aes(x = cond_focus, y = focus_label, fill = fill_value)) +
    geom_tile(color = "white", linewidth = 0.4) +
    geom_text(aes(label = cell_text, colour = text_colour), family = PAPER_FONT, size = 2.5, lineheight = 0.8) +
    scale_colour_identity() +
    scale_fill_gradient2(low = HEATMAP_LOW, mid = HEATMAP_MID, high = HEATMAP_HIGH, midpoint = 0,
                         limits = c(-1, 1), oob = scales::squish, na.value = "white", guide = "none") +
    scale_x_discrete(labels = function(x) str_wrap(x, width = 16), expand = c(0, 0), position = "top") +
    scale_y_discrete(expand = c(0, 0)) +
    facet_grid(block ~ cond_group, scales = "free", space = "free") +
    labs(x = NULL, y = NULL) +
    theme_classic(base_size = 8, base_family = PAPER_FONT) +
    theme(
      axis.text = element_text(color = "black", size = 7.5),
      axis.text.x.top = element_text(size = 6.5, lineheight = 0.85, vjust = 0),
      axis.line = element_blank(),
      axis.ticks = element_blank(),
      strip.background = element_blank(),
      strip.text.x = element_text(size = 7.5, face = "bold", margin = margin(b = 2)),
      strip.placement = "outside",
      strip.text.y = element_blank(),
      panel.spacing.x = unit(0.5, "lines"),
      panel.spacing.y = unit(0.6, "lines"),
      legend.position = "none",
      plot.margin = margin(4, 6, 2, 4)
    )
} else if (narrative) {
  d <- paper_heatmap_narrative(d)
  d$cell_text <- if (show_estimates) paper_cell_label(d$estimate, d$sig) else d$sig
  # Rows whose behavior doesn't clearly predict accuracy keep their color but are faded
  p <- ggplot(d, aes(x = cond_short, y = short_label, fill = fill_value)) +
    geom_tile(aes(alpha = row_group), color = "white", linewidth = 0.4) +
    geom_text(aes(label = cell_text, colour = text_colour), family = PAPER_FONT,
              size = if (show_estimates) 2.1 else 2.3, vjust = if (show_estimates) 0.5 else 0.75) +
    scale_alpha_manual(values = setNames(c(1, 0.45), PAPER_HEATMAP_ROW_GROUPS), guide = "none") +
    scale_colour_identity() +
    scale_fill_gradient2(low = HEATMAP_LOW, mid = HEATMAP_MID, high = HEATMAP_HIGH, midpoint = 0,
                         limits = c(-1, 1), oob = scales::squish, na.value = "white", guide = "none") +
    scale_x_discrete(labels = function(x) str_wrap(x, width = 12), expand = c(0, 0), position = "top") +
    scale_y_discrete(expand = c(0, 0)) +
    facet_grid(row_group ~ cond_group, scales = "free", space = "free", switch = "y",
               labeller = labeller(row_group = label_wrap_gen(14))) +
    labs(x = NULL, y = NULL) +
    theme_classic(base_size = 8, base_family = PAPER_FONT) +
    theme(
      axis.text = element_text(color = "black", size = 7),
      axis.text.x.top = element_text(size = 6.5, lineheight = 0.85, vjust = 0),
      axis.line = element_blank(),
      axis.ticks = element_blank(),
      strip.background = element_blank(),
      strip.placement = "outside",
      strip.text.x = element_text(size = 7.5, face = "bold", margin = margin(b = 2)),
      strip.text.y.left = element_text(size = 7, face = "bold", angle = 90, margin = margin(r = 3)),
      panel.spacing.x = unit(0.5, "lines"),
      panel.spacing.y = unit(0.5, "lines"),
      legend.position = "none",
      plot.margin = margin(4, 6, -6, 4)
    )
} else {
p <- ggplot(d, aes(x = condition, y = label, fill = tile_fill)) +
  geom_tile(color = "white", linewidth = 0.4) +
  geom_segment(data = hatch, aes(x = x, xend = xend, y = y, yend = yend, colour = fill_value),
               inherit.aes = FALSE, linewidth = 0.6, lineend = "butt") +
  geom_text(aes(label = sig), family = PAPER_FONT, size = 2.3, vjust = 0.75) +
  scale_fill_gradient2(
    low = HEATMAP_LOW, mid = HEATMAP_MID, high = HEATMAP_HIGH, midpoint = 0,
    limits = c(-1, 1), oob = scales::squish, na.value = "white", aesthetics = c("fill", "colour"),
    breaks = c(-1, 1), labels = PAPER_HEATMAP_FILL_LABELS, name = PAPER_HEATMAP_FILL_TITLE
  ) +
  scale_x_discrete(labels = function(x) str_wrap(x, width = 36), expand = c(0, 0)) +
  scale_y_discrete(labels = function(x) str_wrap(x, width = 34), expand = c(0, 0)) +
  facet_wrap(~ panel, nrow = 1) +
  labs(x = NULL, y = NULL) +
  guides(fill = "none", colour = "none") +
  theme_classic(base_size = 8, base_family = PAPER_FONT) +
  theme(
    axis.text = element_text(color = "black", size = 7),
    axis.text.y = element_text(lineheight = 0.9),
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1, size = 6, lineheight = 0.85),
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    strip.background = element_blank(),
    strip.text = element_text(size = 8, face = "bold", margin = margin(b = 3)),
    panel.spacing.x = unit(0.6, "lines"),
    legend.position = "none",
    plot.margin = margin(4, 6, -6, 4)
  )
}

# --- Legend row
cowplot::set_null_device(function(width, height, ...) {
  grDevices::cairo_pdf(tempfile(fileext = ".pdf"), width = width, height = height)
  grDevices::dev.control("enable")
})
legend_h <- if (focused) 0.45 else if (narrative) 0.62 else 0.55
fill_title <- if (narrative) PAPER_HEATMAP_NARRATIVE_FILL_TITLE else PAPER_HEATMAP_FILL_TITLE
fill_labels <- if (narrative) PAPER_HEATMAP_NARRATIVE_FILL_LABELS else PAPER_HEATMAP_FILL_LABELS
nx <- function(x_in) x_in / width
ny <- function(y_in) y_in / legend_h
txt <- function(label, x, y, hjust = 0, vjust = 0.5, size = 6.5) {
  cowplot::draw_label(label, x = nx(x), y = ny(y), hjust = hjust, vjust = vjust,
                      fontfamily = PAPER_FONT, size = size, lineheight = 0.9)
}
# Same Lab-space diverging ramp scale_fill_gradient2() uses (scales::div_gradient_pal()).
ramp <- scales::div_gradient_pal(HEATMAP_LOW, HEATMAP_MID, HEATMAP_HIGH, "Lab")(seq(0, 1, length.out = 256))
# --narrative's longer end labels need a wider bar, so its keys move right.
bar_x0 <- if (narrative) 0.75 else 1.75; bar_x1 <- if (narrative) 3.15 else 3.35
bar_y0 <- if (focused) 0.25 else 0.29; bar_h <- 0.09
legend_row <- cowplot::ggdraw() +
  cowplot::draw_grob(grid::rasterGrob(matrix(ramp, nrow = 1), x = nx((bar_x0 + bar_x1) / 2), y = ny(bar_y0 + bar_h / 2),
                                      width = nx(bar_x1 - bar_x0), height = ny(bar_h), interpolate = TRUE)) +
  cowplot::draw_grob(grid::rectGrob(x = nx((bar_x0 + bar_x1) / 2), y = ny(bar_y0 + bar_h / 2),
                                    width = nx(bar_x1 - bar_x0), height = ny(bar_h),
                                    gp = grid::gpar(col = "grey40", fill = NA, lwd = 0.4))) +
  txt(fill_labels[1], bar_x0, bar_y0 - 0.03, hjust = 0, vjust = 1) +
  txt(fill_labels[2], bar_x1, bar_y0 - 0.03, hjust = 1, vjust = 1)

# --focused drops the color-bar title (the end labels say enough) and the arrow key.
if (!focused) legend_row <- legend_row + txt(fill_title, (bar_x0 + bar_x1) / 2, bar_y0 + bar_h + 0.04, hjust = 0.5, vjust = 0, size = 7)
key_x <- if (narrative) 3.5 else 3.75; swatch <- 0.13
if (hatch_ns) {
  # Stripes from hatch_segments() on one dummy n.s. cell ([0.5, 1.5]^2), mapped onto the swatch.
  cell <- data.frame(condition = factor("a"), label = factor("b"), benefit_ns = TRUE, fill_value = 0, panel = "k")
  seg <- hatch_segments(cell, n_lines = 3)
  sw_y0 <- 0.36
  to_x <- function(v) nx(key_x + (v - 0.5) * swatch)
  to_y <- function(v) ny(sw_y0 + (v - 0.5) * swatch)
  legend_row <- legend_row +
    cowplot::draw_grob(grid::rectGrob(x = nx(key_x + swatch / 2), y = ny(sw_y0 + swatch / 2),
                                      width = nx(swatch), height = ny(swatch),
                                      gp = grid::gpar(col = "grey40", fill = "white", lwd = 0.4))) +
    cowplot::draw_grob(grid::segmentsGrob(to_x(seg$x), to_y(seg$y), to_x(seg$xend), to_y(seg$yend),
                                          gp = grid::gpar(col = "grey30", lwd = 1))) +
    txt(PAPER_HEATMAP_HATCH_KEY, key_x + swatch + 0.06, sw_y0 + swatch / 2)
}
if (narrative && !focused) legend_row <- legend_row + txt(PAPER_HEATMAP_ARROW_KEY, key_x, 0.40)
legend_row <- legend_row + txt(PAPER_HEATMAP_STARS_KEY, key_x,
                               if (focused) bar_y0 + bar_h / 2 else if (hatch_ns || narrative) 0.11 else legend_h / 2)

full <- cowplot::plot_grid(p, legend_row, ncol = 1, rel_heights = c(height - legend_h, legend_h))

ggsave(out_path, plot = full, width = width, height = height, device = cairo_pdf)
cat("Saved:", out_path, "\n")
