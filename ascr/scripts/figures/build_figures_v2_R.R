#!/usr/bin/env Rscript

# Revised manuscript figures 2--5 for the ASCR microcalcification experiment.
#
# Figure contract
#   Figure 2: dense FROC curves support the five-point CPM/S@k comparison.
#   Figure 3: held-out CBIS full-image and 256x256 detection examples expose
#             TP, FP and FN behaviour at the fixed 1 FP/block operating point.
#   Figure 4: locked-pair 256x256 synthesis plate compares morphology across
#             methods; unavailable GCDM CBIS material is shown explicitly.
#   Figure 5: Grad-CAM checks whether the two-backbone classifier uses lesion
#             evidence rather than only background texture.
#
# All visual rendering, preview/export and QA in this script use R.  Numeric
# arrays and source images are prepared by prepare_figure_v2_data.py.

options(stringsAsFactors = FALSE, scipen = 999)
suppressPackageStartupMessages({
  library(ggplot2)
  library(png)
  library(svglite)
  library(ragg)
})

ROOT <- "/root"
OUT <- file.path(ROOT, "code", "docs", "figures", "current")
SRC <- file.path(OUT, "source_data_v2")
FROC_SRC <- file.path(SRC, "dense_froc", "froc_metrics.csv")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

mm_to_in <- function(x) x / 25.4

read_gray <- function(path) {
  if (is.na(path) || !nzchar(path) || !file.exists(path)) stop("Missing image: ", path)
  x <- png::readPNG(path)
  if (length(dim(x)) == 2L) return(x)
  x[, , 1]
}

gray_raster <- function(x) {
  x <- as.matrix(x)
  dims <- dim(x)
  x <- matrix(pmin(1, pmax(0, as.vector(x))), nrow = dims[1], ncol = dims[2])
  matrix(grDevices::gray(as.vector(x)), nrow = dims[1], ncol = dims[2]) |>
    as.raster()
}

draw_image <- function(x, border = "#222222") {
  h <- nrow(x); w <- ncol(x)
  plot.new()
  plot.window(xlim = c(0, w), ylim = c(h, 0), asp = 1)
  rasterImage(gray_raster(x), 0, h, w, 0, interpolate = FALSE)
  box(col = border, lwd = 0.6)
}

draw_box <- function(b, col, lty = 1, lwd = 1.6) {
  if (is.null(b) || any(is.na(b))) return(invisible(NULL))
  rect(as.numeric(b[1]), as.numeric(b[2]), as.numeric(b[3]), as.numeric(b[4]),
       border = col, lty = lty, lwd = lwd)
}

save_figure <- function(stem, width_mm, height_mm, draw_fun) {
  w <- mm_to_in(width_mm); h <- mm_to_in(height_mm)
  paths <- file.path(OUT, paste0(stem, c(".pdf", ".svg", ".png", ".tiff")))
  draw_once <- function() {
    obj <- draw_fun()
    if (inherits(obj, "ggplot")) print(obj)
  }
  message("render ", stem)
  grDevices::cairo_pdf(paths[1], width = w, height = h, onefile = TRUE)
  draw_once(); grDevices::dev.off()
  svglite::svglite(paths[2], width = w, height = h)
  draw_once(); grDevices::dev.off()
  ragg::agg_png(paths[3], width = w, height = h, units = "in", res = 300)
  draw_once(); grDevices::dev.off()
  ragg::agg_tiff(paths[4], width = w, height = h, units = "in", res = 600,
                 compression = "lzw")
  draw_once(); grDevices::dev.off()
  invisible(paths)
}

write_csv_safe <- function(x, path) utils::write.csv(x, path, row.names = FALSE, na = "")

# -------------------------------------------------------------------------
# Figure 2 -- dense FROC, one row by dataset
# -------------------------------------------------------------------------

if (!file.exists(FROC_SRC)) stop("Missing dense FROC source: ", FROC_SRC)
froc <- read.csv(FROC_SRC, check.names = FALSE)
froc$method <- as.character(froc$method)
froc$dataset <- as.character(froc$dataset)
froc$fp_per_block <- as.numeric(froc$fp_per_block)
froc$sensitivity <- as.numeric(froc$sensitivity)
froc$threshold <- as.numeric(froc$threshold)
froc$dataset_label <- factor(
  sub("_(normal|positive)$", "", froc$dataset),
  levels = c("cbis_test", "inbreast", "vindr"),
  labels = c("CBIS-DDSM (frozen test)", "INbreast (external)", "VinDr-Mammo (external)")
)
froc_plot <- froc[!is.na(froc$sensitivity) & !is.na(froc$fp_per_block) &
                    froc$fp_per_block <= 10, , drop = FALSE]
# A log x-axis cannot display zero.  Zero-FP observations are kept at the
# declared lower plotting boundary, rather than silently discarded.
froc_plot$fp_plot <- pmax(froc_plot$fp_per_block, 0.01)
method_order <- c("Real-only", "Simple Insert", "Poisson", "Copy-Paste",
                  "SPADE", "LeFusion", "GCDM", "ASCR (Ours)")
froc_plot$method <- factor(froc_plot$method, levels = method_order)
method_cols <- c(
  "Real-only" = "#777777", "Simple Insert" = "#9E9E9E", "Poisson" = "#8C9BA5",
  "Copy-Paste" = "#78909C", "SPADE" = "#78909C", "LeFusion" = "#607D8B",
  "GCDM" = "#455A64", "ASCR (Ours)" = "#C62828"
)
method_ltys <- c("Real-only" = 2, "Simple Insert" = 3, "Poisson" = 1,
                 "Copy-Paste" = 2, "SPADE" = 1, "LeFusion" = 2,
                 "GCDM" = 3, "ASCR (Ours)" = 1)
workpoints <- c(0.25, 0.5, 1, 2, 4)
star_rows <- list(); rr <- 0L
for (m in method_order) for (d in levels(froc_plot$dataset_label)) {
  z <- froc_plot[as.character(froc_plot$method) == m &
                   as.character(froc_plot$dataset_label) == d, , drop = FALSE]
  if (!nrow(z)) next
  for (target in workpoints) {
    rr <- rr + 1L
    ix <- which.min(abs(log(pmax(z$fp_plot, 0.01)) - log(target)))
    star_rows[[rr]] <- data.frame(method = m, dataset_label = d,
                                   fp_plot = target, sensitivity = z$sensitivity[ix])
  }
}
stars <- if (length(star_rows)) do.call(rbind, star_rows) else data.frame()
write_csv_safe(froc_plot, file.path(SRC, "figure2_froc_dense_plot_data.csv"))
write_csv_safe(stars, file.path(SRC, "figure2_froc_workpoint_data.csv"))

draw_figure2 <- function() {
  other <- froc_plot[as.character(froc_plot$method) != "ASCR (Ours)", , drop = FALSE]
  ours <- froc_plot[as.character(froc_plot$method) == "ASCR (Ours)", , drop = FALSE]
  ggplot() +
    geom_vline(xintercept = workpoints, colour = "#BDBDBD", linetype = 3, linewidth = 0.3) +
    geom_line(data = other, aes(fp_plot, sensitivity, colour = method, linetype = method,
                                group = method), linewidth = 0.38,
              na.rm = TRUE) +
    geom_line(data = ours, aes(fp_plot, sensitivity, colour = method, group = method),
              linewidth = 1.05, na.rm = TRUE) +
    geom_point(data = stars[stars$method == "ASCR (Ours)", , drop = FALSE],
               aes(fp_plot, sensitivity), shape = 8, size = 2.0, stroke = 0.65,
               colour = "#C62828", inherit.aes = FALSE) +
    facet_wrap(~dataset_label, nrow = 1) +
    scale_x_log10(limits = c(0.01, 10), breaks = c(0.01, 0.1, 0.25, 0.5, 1, 2, 4, 10),
                  labels = c("0.01", "0.1", "0.25", "0.5", "1", "2", "4", "10"),
                  expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0, 0)) +
    scale_colour_manual(values = method_cols, breaks = method_order, drop = FALSE, name = NULL) +
    scale_linetype_manual(values = method_ltys, breaks = method_order, drop = FALSE, name = NULL) +
    labs(x = "False positives per 256×256 evaluation block (log scale)", y = "Sensitivity",
         title = "Free-response ROC across internal and external cohorts",
         subtitle = "Dense threshold sweep; vertical guides mark 0.25, 0.5, 1, 2 and 4 FP/block; ★ ASCR work points") +
    theme_classic(base_size = 7) +
    theme(axis.title = element_text(size = 7), axis.text = element_text(size = 6),
          strip.background = element_rect(fill = "#F2F2F2", colour = NA),
          strip.text = element_text(face = "bold", size = 7),
          plot.title = element_text(face = "bold", size = 8), plot.subtitle = element_text(size = 6),
          legend.position = "bottom", legend.direction = "horizontal",
          legend.text = element_text(size = 5.5), legend.key.width = grid::unit(0.8, "cm"),
          panel.spacing = grid::unit(0.8, "lines"), panel.grid = element_blank()) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE), linetype = guide_legend(nrow = 2, byrow = TRUE))
}
save_figure("figure2_froc_dense_R", 183, 92, draw_figure2)

# -------------------------------------------------------------------------
# Figure 3 -- full-image / zoom detection examples
# -------------------------------------------------------------------------

det_path <- file.path(SRC, "figure3_detection_assets.csv")
if (!file.exists(det_path)) stop("Missing detection assets: ", det_path)
det <- read.csv(det_path, check.names = FALSE)
det$case <- factor(det$case, levels = c("TP", "FP", "FN"))

full_box <- function(row) c(row$full_box_left, row$full_box_top, row$full_box_right, row$full_box_bottom)
gt_box <- function(row) c(row$gt_box_left, row$gt_box_top, row$gt_box_right, row$gt_box_bottom)
block_box <- function(row, b) {
  if (any(is.na(b))) return(b)
  c(b[1] - as.numeric(row$block_left_offset), b[2] - as.numeric(row$block_top_offset),
    b[3] - as.numeric(row$block_left_offset), b[4] - as.numeric(row$block_top_offset))
}
draw_detection_panel <- function(row, full = TRUE) {
  path <- if (full) row$full_image_path else row$block_image_path
  draw_image(read_gray(path))
  if (full) {
    mb <- full_box(row); gb <- gt_box(row)
  } else {
    mb <- c(row$left, row$top, row$right, row$bottom)
    gb <- block_box(row, gt_box(row))
  }
  if (as.character(row$case) == "TP") {
    draw_box(mb, "#16A05D", 1, 2.0)
    draw_box(gb, "#F1C40F", 2, 1.1)
  } else if (as.character(row$case) == "FP") {
    draw_box(mb, "#D62728", 1, 2.0)
  } else {
    draw_box(gb, "#F1C40F", 2, 2.0)
  }
  score_label <- sprintf("p=%.3f", as.numeric(row$first_x_histgb))
  mtext(score_label, side = 3, line = 0.20, adj = 0.02, cex = 0.72, font = 2,
        col = if (as.character(row$case) == "TP") "#16A05D" else if (as.character(row$case) == "FP") "#D62728" else "#B8860B")
}

draw_figure3 <- function() {
  op <- par(no.readonly = TRUE); on.exit(par(op), add = TRUE)
  par(mfrow = c(3, 2), mar = c(1.4, 0.5, 1.8, 0.4), oma = c(0, 0, 2.2, 0))
  for (i in seq_len(nrow(det))) {
    row <- det[i, , drop = FALSE]
    draw_detection_panel(row, full = TRUE)
    title(main = paste0(as.character(row$case), " — full mammogram"), line = 0.35, cex.main = 0.82, font.main = 2)
    if (i == 1) legend("bottomright", legend = c("TP", "FP", "FN / GT"),
                        col = c("#16A05D", "#D62728", "#F1C40F"), lty = c(1, 1, 2),
                        lwd = c(2, 2, 1.5), bty = "n", cex = 0.60)
    draw_detection_panel(row, full = FALSE)
    title(main = paste0(as.character(row$case), " — 256×256 zoom"), line = 0.35, cex.main = 0.82, font.main = 2)
  }
  mtext("Held-out CBIS frozen test (326 positive cases); score shown at the fixed 1 FP/block threshold", outer = TRUE,
        cex = 0.72, font = 2)
}
save_figure("figure3_detection_qualitative_R", 183, 155, draw_figure3)

# -------------------------------------------------------------------------
# Figure 4 -- locked synthetic ROI plate
# -------------------------------------------------------------------------

syn_path <- file.path(SRC, "figure4_synthetic_source_data.csv")
syn <- read.csv(syn_path, check.names = FALSE)
syn$method <- as.character(syn$method)
syn_order <- c("Real (GT)", "Simple Insert", "Poisson", "Copy-Paste", "SPADE", "DDPM", "LeFusion", "GCDM", "ASCR (Ours)")
syn$method <- factor(syn$method, levels = syn_order)

mask_circle <- function(path, radius_min = 9) {
  if (is.na(path) || !nzchar(path) || !file.exists(path)) return(NULL)
  m <- read_gray(path) > 0.25
  ij <- which(m, arr.ind = TRUE)
  if (!nrow(ij)) return(NULL)
  cx <- mean(ij[, 2]); cy <- mean(ij[, 1]);
  r <- max(radius_min, 0.5 * max(diff(range(ij[, 2])) + 1, diff(range(ij[, 1])) + 1) + 7)
  list(cx = cx, cy = cy, r = r)
}
draw_circle <- function(circ, col = "#E53935") {
  if (is.null(circ)) return(invisible(NULL))
  th <- seq(0, 2 * pi, length.out = 180)
  lines(circ$cx + circ$r * cos(th), circ$cy + circ$r * sin(th), col = col, lty = 2, lwd = 1.05)
}

draw_figure4 <- function() {
  op <- par(no.readonly = TRUE); on.exit(par(op), add = TRUE)
  par(mfrow = c(3, 9), mar = c(1.2, 0.25, 2.0, 0.25), oma = c(0, 0, 2.0, 0))
  for (ci in 1:3) for (mi in syn_order) {
    row <- syn[syn$case_index == ci & as.character(syn$method) == mi, , drop = FALSE][1, ]
    if (!nrow(row) || is.na(row$status) || row$status != "available") {
      plot.new(); box(col = "#BDBDBD");
      text(0.5, 0.5, "unavailable", col = "#777777", cex = 0.64)
    } else {
      draw_image(read_gray(row$image_path))
      draw_circle(mask_circle(row$mask_path))
    }
    if (ci == 1) title(main = mi, line = 0.30, cex.main = 0.56, font.main = 2)
    if (mi == "Real (GT)") mtext(paste0("Case ", ci), side = 1, line = 0.18, cex = 0.56, font = 2)
  }
  mtext("Locked-pair 256×256 synthesis comparison; red dashed circles indicate the locked microcalcification support", outer = TRUE,
        cex = 0.70, font = 2)
}
save_figure("figure4_synthetic_comparison_R", 183, 112, draw_figure4)

# -------------------------------------------------------------------------
# Figure 5 -- Grad-CAM, source / heatmap / overlay
# -------------------------------------------------------------------------

cam_path <- file.path(SRC, "figure5_gradcam_assets.csv")
cam <- read.csv(cam_path, check.names = FALSE)
heat_raster <- function(h, alpha_scale = 0.70) {
  h <- as.matrix(h)
  dims <- dim(h)
  h <- matrix(pmin(1, pmax(0, as.vector(h))), nrow = dims[1], ncol = dims[2])
  pal <- grDevices::colorRampPalette(c("#313695", "#74ADD1", "#FFFFBF", "#F46D43", "#A50026"))(256)
  idx <- pmax(1, pmin(256, floor(h * 255) + 1))
  rgb <- grDevices::col2rgb(pal[idx])
  alpha <- pmin(255, pmax(0, round((0.10 + alpha_scale * h) * 255)))
  matrix(grDevices::rgb(rgb[1, ], rgb[2, ], rgb[3, ], alpha = alpha, maxColorValue = 255),
         nrow = dims[1], ncol = dims[2]) |>
    as.raster()
}

draw_cam_panel <- function(row, mode) {
  x <- read_gray(row$input_path)
  if (mode == "original") {
    draw_image(x)
  } else if (mode == "heatmap") {
    h <- as.matrix(read.csv(row$heatmap_ensemble, header = FALSE))
    plot.new(); plot.window(xlim = c(0, ncol(h)), ylim = c(nrow(h), 0), asp = 1)
    rasterImage(heat_raster(h, 1.0), 0, nrow(h), ncol(h), 0, interpolate = TRUE)
    box(col = "#222222", lwd = 0.6)
  } else {
    h <- as.matrix(read.csv(row$heatmap_ensemble, header = FALSE))
    draw_image(x)
    rasterImage(heat_raster(h, 0.62), 0, nrow(h), ncol(h), 0, interpolate = TRUE)
    box(col = "#222222", lwd = 0.6)
  }
}

draw_figure5 <- function() {
  op <- par(no.readonly = TRUE); on.exit(par(op), add = TRUE)
  par(mfrow = c(2, 3), mar = c(1.2, 0.5, 2.0, 0.5), oma = c(0, 0, 2.0, 0))
  for (i in seq_len(nrow(cam))) {
    row <- cam[i, , drop = FALSE]
    draw_cam_panel(row, "original")
    title(main = if (i == 1) "Original patch" else "Original patch", line = 0.32, cex.main = 0.74, font.main = 2)
    if (i == 1) mtext(sprintf("TP, p=%.3f", row$ensemble_probability), side = 1, line = 0.18, cex = 0.58, col = "#16A05D")
    else mtext(sprintf("FP, p=%.3f", row$ensemble_probability), side = 1, line = 0.18, cex = 0.58, col = "#D62728")
    draw_cam_panel(row, "heatmap")
    title(main = "Grad-CAM", line = 0.32, cex.main = 0.74, font.main = 2)
    draw_cam_panel(row, "overlay")
    title(main = "Overlay", line = 0.32, cex.main = 0.74, font.main = 2)
  }
  mtext("Ensemble Grad-CAM; ResNet18 layer4 + DenseNet121 denseblock4", outer = TRUE, cex = 0.70, font = 2)
}
save_figure("figure5_gradcam_R", 183, 104, draw_figure5)

# -------------------------------------------------------------------------
# R-side QA: output existence, raster dimensions and dense-curve coverage
# -------------------------------------------------------------------------

stems <- c("figure2_froc_dense_R", "figure3_detection_qualitative_R",
           "figure4_synthetic_comparison_R", "figure5_gradcam_R")
qa <- do.call(rbind, lapply(stems, function(stem) {
  paths <- file.path(OUT, paste0(stem, c(".pdf", ".svg", ".png", ".tiff")))
  sizes <- file.info(paths)$size
  png_dim <- c(NA_integer_, NA_integer_)
  if (file.exists(paths[3])) {
    z <- png::readPNG(paths[3]); png_dim <- dim(z)[1:2]
  }
  data.frame(stem = stem, pdf_exists = file.exists(paths[1]), svg_exists = file.exists(paths[2]),
             png_exists = file.exists(paths[3]), tiff_exists = file.exists(paths[4]),
             png_height_px = png_dim[1], png_width_px = png_dim[2],
             min_bytes = min(sizes, na.rm = TRUE), stringsAsFactors = FALSE)
}))
curve_counts <- aggregate(threshold ~ method + dataset, data = froc, FUN = function(x) length(unique(x)))
names(curve_counts)[3] <- "n_thresholds"
curve_counts$meets_dense_requirement <- curve_counts$n_thresholds >= 100
write_csv_safe(qa, file.path(SRC, "figure_v2_r_qa.csv"))
write_csv_safe(curve_counts, file.path(SRC, "figure2_froc_density_qa.csv"))
qa_lines <- c(
  "# Figure v2 R QA", "", "All drawings and exports were produced by R.",
  "", "## Export checks", capture.output(print(qa, row.names = FALSE)),
  "", "## FROC density checks", capture.output(print(curve_counts, row.names = FALSE)),
  "", "GCDM CBIS synthetic cells remain explicitly unavailable because no locked CBIS output is present in the workspace."
)
writeLines(qa_lines, file.path(SRC, "figure_v2_r_qa.md"))
if (any(!qa$pdf_exists | !qa$svg_exists | !qa$png_exists | !qa$tiff_exists)) stop("One or more figure exports are missing")
if (any(!curve_counts$meets_dense_requirement)) stop("FROC source has fewer than 100 thresholds for at least one method/dataset")
message("Figure v2 R generation and QA complete: ", OUT)
