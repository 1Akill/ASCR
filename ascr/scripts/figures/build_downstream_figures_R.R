#!/usr/bin/env Rscript

# Current downstream figures for the ASCR patch-detection pipeline.
# All visual rendering/export is performed in R.  Python is used only by
# prepare_downstream_figure_data.py to compute numeric Grad-CAM arrays.

options(stringsAsFactors = FALSE, scipen = 999)
suppressPackageStartupMessages({
  library(ggplot2)
  library(png)
  library(svglite)
  library(ragg)
})

ROOT <- "/root"
DATA <- file.path(ROOT, "autodl-tmp")
OUT <- file.path(ROOT, "code", "docs", "figures", "current")
SRC <- file.path(OUT, "source_data")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
dir.create(SRC, recursive = TRUE, showWarnings = FALSE)

mm_to_in <- function(x) x / 25.4

read_gray <- function(path) {
  if (is.na(path) || !nzchar(path) || !file.exists(path)) {
    stop("Missing image: ", path)
  }
  x <- png::readPNG(path)
  if (length(dim(x)) == 2L) {
    return(x)
  }
  x[, , 1]
}

gray_raster <- function(x) {
  if (is.null(dim(x))) {
    stop("gray_raster received non-matrix object of length ", length(x))
  }
  dims <- dim(x)
  x <- matrix(pmin(1, pmax(0, as.vector(x))), nrow = dims[1], ncol = dims[2])
  matrix(grDevices::gray(as.vector(x)), nrow = nrow(x), ncol = ncol(x)) |>
    as.raster()
}

crop_matrix <- function(x, top, left, size) {
  top <- as.integer(top); left <- as.integer(left); size <- as.integer(size)
  x[(top + 1):(top + size), (left + 1):(left + size), drop = FALSE]
}

mask_bbox <- function(path, top = 0L, left = 0L, size = NULL) {
  if (is.na(path) || !nzchar(path) || !file.exists(path)) return(NULL)
  m <- read_gray(path) > 0.25
  if (!is.null(size)) m <- crop_matrix(m, top, left, size)
  idx <- which(m, arr.ind = TRUE)
  if (!nrow(idx)) return(NULL)
  c(left = min(idx[, 2]) - 1, top = min(idx[, 1]) - 1,
    right = max(idx[, 2]), bottom = max(idx[, 1]))
}

draw_raster_panel <- function(x, title = NULL, subtitle = NULL, border = "#222222") {
  h <- nrow(x); w <- ncol(x)
  plot.new(); plot.window(xlim = c(0, w), ylim = c(h, 0), asp = 1)
  rasterImage(gray_raster(x), 0, h, w, 0, interpolate = FALSE)
  box(col = border, lwd = 0.8)
  if (!is.null(title)) title(main = title, line = 0.3, cex.main = 0.78, font.main = 2)
  if (!is.null(subtitle)) mtext(subtitle, side = 1, line = 0.15, cex = 0.58)
}

save_figure <- function(stem, width_mm, height_mm, draw_fun) {
  wi <- mm_to_in(width_mm); he <- mm_to_in(height_mm)
  draw_once <- function() {
    result <- draw_fun()
    if (inherits(result, "ggplot")) print(result)
  }
  pdf_path <- file.path(OUT, paste0(stem, ".pdf"))
  svg_path <- file.path(OUT, paste0(stem, ".svg"))
  png_path <- file.path(OUT, paste0(stem, ".png"))
  tif_path <- file.path(OUT, paste0(stem, ".tiff"))
  message("render ", stem, " PDF")
  grDevices::pdf(pdf_path, width = wi, height = he, useDingbats = FALSE)
  draw_once(); grDevices::dev.off()
  message("render ", stem, " SVG")
  svglite::svglite(svg_path, width = wi, height = he)
  draw_once(); grDevices::dev.off()
  message("render ", stem, " PNG")
  ragg::agg_png(png_path, width = wi, height = he, units = "in", res = 300)
  draw_once(); grDevices::dev.off()
  message("render ", stem, " TIFF")
  ragg::agg_tiff(tif_path, width = wi, height = he, units = "in", res = 600,
                 compression = "lzw")
  draw_once(); grDevices::dev.off()
  message("done ", stem)
  invisible(c(pdf_path, svg_path, png_path, tif_path))
}

write_csv_safe <- function(x, path) {
  utils::write.csv(x, path, row.names = FALSE, na = "")
}

# -------------------------------------------------------------------------
# Figure 2: representative sliding-window detection cases
# -------------------------------------------------------------------------

candidate_path <- file.path(
  DATA, "experiments/ascr/ascr-backbone-v1/candidate_screen",
  "seed9201_ensemble_rn_dn/candidate_scores.csv"
)
froc_path <- file.path(
  DATA, "experiments/ascr/ascr-backbone-v1/candidate_screen",
  "seed9201_ensemble_rn_dn/froc_metrics.csv"
)
candidates <- read.csv(candidate_path, check.names = FALSE)
froc <- read.csv(froc_path, check.names = FALSE)
thr_row <- froc[froc$score == "first_x_histgb" & froc$dataset == "cbis_positive" &
                  abs(as.numeric(froc$fp_target) - 1) < 1e-8, , drop = FALSE]
if (!nrow(thr_row)) stop("Cannot find FP/block=1 threshold for Figure 2")
det_threshold <- as.numeric(thr_row$threshold[1])

image_summary <- function(x) {
  # Aggregate over image paths in one pass; the candidate table contains tens
  # of thousands of rows and per-image data-frame slicing is unnecessarily
  # expensive in base R.
  z <- aggregate(as.numeric(x$first_x_histgb),
                 by = list(dataset = as.character(x$dataset), image_path = as.character(x$image_path)),
                 FUN = max)
  names(z)[3] <- "max_score"
  z$top_candidate_index <- NA_integer_
  z
}

pos_summary <- image_summary(candidates[candidates$dataset == "cbis_positive", , drop = FALSE])
neg_summary <- image_summary(candidates[candidates$dataset == "cbis_normal", , drop = FALSE])
closest_summary <- function(x, target) x[which.min(abs(x$max_score - target)), , drop = FALSE]
tp_pool <- pos_summary[pos_summary$max_score >= det_threshold, , drop = FALSE]
fn_pool <- pos_summary[pos_summary$max_score < det_threshold, , drop = FALSE]
fp_pool <- neg_summary[neg_summary$max_score >= det_threshold, , drop = FALSE]
if (!nrow(tp_pool) || !nrow(fn_pool) || !nrow(fp_pool)) stop("Figure 2 TP/FN/FP pool is empty")
selected2 <- rbind(
  cbind(case = "TP", closest_summary(tp_pool, median(tp_pool$max_score))),
  cbind(case = "FN", closest_summary(fn_pool, median(fn_pool$max_score))),
  cbind(case = "FP", closest_summary(fp_pool, median(fp_pool$max_score)))
)
selected2$case <- as.character(selected2$case)
selected2$max_score <- as.numeric(selected2$max_score)

val_manifest <- read.csv(
  file.path(DATA, "dmgr-data/lesion-level/real-256-val-v1/manifest.csv"),
  check.names = FALSE
)
mask_lookup <- val_manifest[!duplicated(val_manifest$image_path), c("image_path", "mask_path"), drop = FALSE]
selected2$mask_path <- mask_lookup$mask_path[match(selected2$image_path, mask_lookup$image_path)]

iou_box <- function(a, b) {
  xx <- max(0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
  yy <- max(0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
  inter <- xx * yy
  area_a <- (a["right"] - a["left"]) * (a["bottom"] - a["top"])
  area_b <- (b["right"] - b["left"]) * (b["bottom"] - b["top"])
  inter / max(1e-9, area_a + area_b - inter)
}

select_boxes <- function(case_name, image_path) {
  z <- candidates[as.character(candidates$image_path) == image_path, , drop = FALSE]
  z <- z[order(-as.numeric(z$first_x_histgb)), , drop = FALSE]
  z <- z[!duplicated(z[c("left", "top", "right", "bottom")]), , drop = FALSE]
  if (case_name == "FN") {
    z <- z[1, , drop = FALSE]
  } else {
    z <- z[as.numeric(z$first_x_histgb) >= det_threshold, , drop = FALSE]
    if (!nrow(z)) z <- z[1, , drop = FALSE]
  }
  chosen <- list()
  for (i in seq_len(nrow(z))) {
    b <- c(left = as.numeric(z$left[i]), top = as.numeric(z$top[i]),
           right = as.numeric(z$right[i]), bottom = as.numeric(z$bottom[i]))
    if (!length(chosen) || all(vapply(chosen, function(q) iou_box(b, q) < 0.30, logical(1)))) {
      chosen[[length(chosen) + 1L]] <- b
    }
    if (length(chosen) >= 5L) break
  }
  if (!length(chosen)) return(data.frame())
  do.call(rbind, lapply(seq_along(chosen), function(i) {
    b <- chosen[[i]]
    row <- z[min(i, nrow(z)), , drop = FALSE]
    data.frame(case = case_name, image_path = image_path, box_index = i,
               left = b["left"], top = b["top"], right = b["right"], bottom = b["bottom"],
               final_score = as.numeric(row$first_x_histgb), hit = as.integer(row$hit),
               status = ifelse(case_name == "FN", "below_operating_threshold", ifelse(as.integer(row$hit) == 1, "TP", "FP")),
               stringsAsFactors = FALSE)
  }))
}
boxes2 <- do.call(rbind, lapply(seq_len(nrow(selected2)), function(i)
  select_boxes(selected2$case[i], selected2$image_path[i])))
selected2$operating_threshold <- det_threshold
selected2$selection_rule <- "closest to median max first_x_histgb within TP/FN/FP pool"
write_csv_safe(selected2, file.path(SRC, "figure2_detection_examples_selected.csv"))
write_csv_safe(boxes2, file.path(SRC, "figure2_detection_examples_boxes.csv"))

draw_figure2 <- function() {
  op <- par(no.readonly = TRUE); on.exit(par(op), add = TRUE)
  par(mfrow = c(1, 3), mar = c(2.0, 0.6, 2.3, 0.5), oma = c(0, 0, 1.4, 0))
  for (i in seq_len(nrow(selected2))) {
    s <- selected2[i, ]
    im <- read_gray(s$image_path)
    draw_raster_panel(im, title = paste0(s$case, "  max score=", sprintf("%.3f", s$max_score)))
    b <- boxes2[boxes2$case == s$case & boxes2$image_path == s$image_path, , drop = FALSE]
    if (nrow(b)) for (j in seq_len(nrow(b))) {
      col <- if (b$status[j] == "TP") "#27AE60" else if (b$status[j] == "FP") "#E74C3C" else "#F39C12"
      lty <- if (s$case == "FN") 2 else 1
      rect(b$left[j], b$top[j], b$right[j], b$bottom[j], border = col, lwd = 1.6, lty = lty)
      text(b$left[j] + 2, b$top[j] + 10, labels = sprintf("%.2f", b$final_score[j]),
           col = col, adj = c(0, 0.5), cex = 0.62, font = 2)
    }
    gt <- mask_bbox(s$mask_path)
    if (!is.null(gt)) {
      rect(gt["left"], gt["top"], gt["right"], gt["bottom"],
           border = "#F1C40F", lwd = 1.4, lty = 3)
      text(gt["left"] + 2, gt["bottom"] - 3, "GT", col = "#F1C40F", adj = c(0, 1), cex = 0.62, font = 2)
    }
    if (s$case == "TP") mtext("green: TP; yellow dashed: lesion mask", side = 1, line = 0.2, cex = 0.52)
    if (s$case == "FP") mtext("red: FP", side = 1, line = 0.2, cex = 0.55)
    if (s$case == "FN") mtext("orange dashed: candidate below threshold; yellow: GT", side = 1, line = 0.2, cex = 0.48)
  }
  mtext("ASCR sliding-window examples; threshold calibrated at 1 FP per 256×256 evaluation block", outer = TRUE, cex = 0.78, font = 2)
}
save_figure("figure2_detection_examples_R", 183, 82, draw_figure2)

# -------------------------------------------------------------------------
# Figure 3: locked qualitative synthesis comparison
# -------------------------------------------------------------------------

manifest_paths <- c(
  `Simple Insert` = file.path(DATA, "experiments/shared/synthetic/simple_insert_n128/manifest.csv"),
  `Poisson blending` = file.path(DATA, "experiments/shared/synthetic/poisson_blending_n128_v1/manifest.csv"),
  `Copy-Paste` = file.path(DATA, "experiments/shared/synthetic/copy_paste_n128_v2/manifest.csv"),
  `DDPM inpainting` = file.path(DATA, "experiments/shared/synthetic/ddpm_inpainting_n128_v1/manifest.csv"),
  `SPADE` = file.path(DATA, "experiments/shared/synthetic/spade_n128_v1/manifest.csv"),
  `LeFusion` = file.path(DATA, "experiments/baselines/lefusion/cbis-v1/locked_outputs/step15000/packaged/manifest.csv"),
  `ASCR` = file.path(DATA, "experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv")
)
method_frames <- lapply(manifest_paths, function(p) read.csv(p, check.names = FALSE))
names(method_frames) <- names(manifest_paths)
common_ids <- Reduce(intersect, lapply(method_frames, function(x) as.character(x$sample_id)))
common_ids <- common_ids[order(common_ids)]
base_ascr <- method_frames[["ASCR"]]
base_ascr <- base_ascr[match(common_ids, as.character(base_ascr$sample_id)), , drop = FALSE]
copy_frame <- method_frames[["Copy-Paste"]]
copy_frame <- copy_frame[match(common_ids, as.character(copy_frame$sample_id)), , drop = FALSE]
base_mask <- as.character(base_ascr$mask_path)
base_mask[is.na(base_mask) | !file.exists(base_mask)] <- as.character(copy_frame$mask_path[is.na(base_mask) | !file.exists(base_mask)])
mask_area <- vapply(base_mask, function(p) sum(read_gray(p) > 0.25), numeric(1))
target_area <- as.numeric(stats::quantile(mask_area, c(0.25, 0.50, 0.75), names = FALSE))
chosen_ids <- character(0)
for (target in target_area) {
  order_idx <- order(abs(mask_area - target))
  pick <- order_idx[which(!(common_ids[order_idx] %in% chosen_ids))[1]]
  chosen_ids <- c(chosen_ids, common_ids[pick])
}

lefusion_root <- file.path(DATA, "experiments/baselines/lefusion/cbis-v1/locked_outputs/step15000/packaged/images")
resolve_manifest_image <- function(p) {
  p <- as.character(p)
  if (file.exists(p)) return(p)
  fallback <- file.path(lefusion_root, basename(p))
  if (file.exists(fallback)) return(fallback)
  ""
}
method_order <- c("Background", "Real lesion patch", names(manifest_paths))
figure3_rows <- list(); rr <- 0L
for (case_index in seq_along(chosen_ids)) {
  sid <- chosen_ids[case_index]
  b <- base_ascr[as.character(base_ascr$sample_id) == sid, , drop = FALSE][1, ]
  bg <- as.character(b$background_path); local <- as.character(b$local_path)
  for (method in method_order) {
    rr <- rr + 1L
    if (method == "Background") {
      p <- bg; kind <- "crop_256"; status <- ifelse(file.exists(p), "available", "missing")
    } else if (method == "Real lesion patch") {
      p <- local; kind <- "patch_80"; status <- ifelse(file.exists(p), "available", "missing")
    } else {
      fr <- method_frames[[method]]
      z <- fr[as.character(fr$sample_id) == sid, , drop = FALSE]
      if (!nrow(z)) { p <- ""; kind <- "crop_256"; status <- "missing_sample" } else {
        p <- resolve_manifest_image(z$image_path[1]); kind <- "crop_256"
        status <- ifelse(nzchar(p), "available", "missing_image")
      }
    }
    figure3_rows[[rr]] <- data.frame(case_index = case_index, sample_id = sid, method = method,
                                     image_path = p, image_kind = kind, status = status,
                                     crop_top = as.integer(b$top), crop_left = as.integer(b$left),
                                     crop_size = as.integer(b$patch_size), mask_path = base_mask[match(sid, common_ids)],
                                     mask_area = mask_area[match(sid, common_ids)], stringsAsFactors = FALSE)
  }
}
figure3_source <- do.call(rbind, figure3_rows)
figure3_source$display_crop_top <- figure3_source$crop_top + 16L
figure3_source$display_crop_left <- figure3_source$crop_left + 16L
figure3_source$display_size <- 48L
missing_gcdm <- do.call(rbind, lapply(seq_along(chosen_ids), function(i) data.frame(
  case_index = i, sample_id = chosen_ids[i], method = "GCDM", image_path = "",
  image_kind = "crop_256", status = "not_available_in_current_workspace", crop_top = NA,
  crop_left = NA, crop_size = NA, mask_path = "", mask_area = NA, stringsAsFactors = FALSE)))
missing_gcdm$display_crop_top <- NA_integer_
missing_gcdm$display_crop_left <- NA_integer_
missing_gcdm$display_size <- NA_integer_
write_csv_safe(rbind(figure3_source, missing_gcdm), file.path(SRC, "figure3_synthetic_qualitative_source_data.csv"))
write_csv_safe(data.frame(case_index = seq_along(chosen_ids), sample_id = chosen_ids,
                          mask_area = mask_area[match(chosen_ids, common_ids)],
                          selection_rule = "nearest distinct sample to mask-area quartiles (25%, 50%, 75%)"),
               file.path(SRC, "figure3_selected_cases.csv"))

draw_figure3 <- function() {
  op <- par(no.readonly = TRUE); on.exit(par(op), add = TRUE)
  par(mfrow = c(length(chosen_ids), length(method_order)),
      mar = c(1.15, 0.35, 1.65, 0.25), oma = c(0, 0, 1.0, 0))
  for (ci in seq_along(chosen_ids)) for (mi in seq_along(method_order)) {
    row <- figure3_source[figure3_source$case_index == ci & figure3_source$method == method_order[mi], , drop = FALSE][1, ]
    if (is.na(row$status) || row$status != "available") {
      plot.new(); box(); text(0.5, 0.5, "not available", cex = 0.65, col = "#777777")
    } else {
      x <- read_gray(row$image_path)
      if (row$image_kind == "crop_256") {
        x <- crop_matrix(x, row$display_crop_top, row$display_crop_left, row$display_size)
      } else {
        x <- crop_matrix(x, 16L, 16L, row$display_size)
      }
      draw_raster_panel(x, title = if (ci == 1) method_order[mi] else NULL)
      bb <- mask_bbox(row$mask_path, row$display_crop_top, row$display_crop_left, row$display_size)
      if (!is.null(bb)) rect(bb["left"], bb["top"], bb["right"], bb["bottom"], border = "#36D7B7", lwd = 0.8)
    }
    if (mi == 1) mtext(paste0("Case ", ci), side = 1, line = 0.15, cex = 0.58, font = 2)
  }
  mtext("Locked-pair qualitative comparison (ROI crops; GCDM manifest unavailable)", outer = TRUE, cex = 0.60, font = 2)
}
save_figure("figure3_synthetic_qualitative_R", 183, 104, draw_figure3)

# -------------------------------------------------------------------------
# Figure 4: patch-level ROC with five-seed t confidence band
# -------------------------------------------------------------------------

pred_path <- file.path(SRC, "figure4_patch_predictions_5seeds.csv")
if (!file.exists(pred_path)) stop("Run prepare_downstream_figure_data.py first: ", pred_path)
pred <- read.csv(pred_path, check.names = FALSE)
fpr_grid <- seq(0, 1, by = 0.005)
roc_one_seed <- function(z) {
  y <- as.integer(z$label); p <- as.numeric(z$probability)
  thresholds <- sort(unique(p), decreasing = TRUE)
  fpr <- numeric(length(thresholds)); sens <- numeric(length(thresholds))
  neg <- sum(y == 0); pos <- sum(y == 1)
  for (i in seq_along(thresholds)) {
    keep <- p >= thresholds[i]
    fpr[i] <- sum(keep & y == 0) / max(1, neg)
    sens[i] <- sum(keep & y == 1) / max(1, pos)
  }
  fpr_all <- c(0, fpr, 1); sens_all <- c(0, sens, 1)
  ord <- order(fpr_all, sens_all)
  fpr_all <- fpr_all[ord]; sens_all <- sens_all[ord]
  out <- numeric(length(fpr_grid))
  for (i in seq_along(fpr_grid)) {
    allowed <- sens_all[fpr_all <= fpr_grid[i] + 1e-12]
    out[i] <- if (length(allowed)) max(allowed) else 0
  }
  data.frame(fpr = fpr_grid, sensitivity = out)
}
roc_list <- lapply(sort(unique(pred$seed)), function(s) {
  x <- roc_one_seed(pred[pred$seed == s, , drop = FALSE]); x$seed <- s; x
})
roc_grid <- do.call(rbind, roc_list)
roc_summary <- do.call(rbind, lapply(fpr_grid, function(f) {
  vals <- roc_grid$sensitivity[abs(roc_grid$fpr - f) < 1e-12]
  m <- mean(vals); se <- stats::sd(vals) / sqrt(length(vals)); ci <- stats::qt(0.975, df = length(vals) - 1) * se
  data.frame(fpr = f, mean_sensitivity = m, ci_low = max(0, m - ci), ci_high = min(1, m + ci))
}))
write_csv_safe(roc_grid, file.path(SRC, "figure4_patch_roc_seed_grid.csv"))
write_csv_safe(roc_summary, file.path(SRC, "figure4_patch_roc_summary.csv"))

auc_one <- function(z) {
  o <- order(z$fpr, z$sensitivity); x <- z$fpr[o]; y <- z$sensitivity[o]
  sum(diff(x) * (head(y, -1) + tail(y, -1)) / 2)
}
auc_source <- do.call(rbind, lapply(split(roc_grid, roc_grid$seed), function(z)
  data.frame(seed = unique(z$seed), patch_roc_auc = auc_one(z))))
write_csv_safe(auc_source, file.path(SRC, "figure4_patch_roc_auc.csv"))

draw_figure4 <- function() {
  ggplot() +
    geom_ribbon(data = roc_summary, aes(x = fpr, ymin = ci_low, ymax = ci_high), fill = "#2C7FB8", alpha = 0.20) +
    geom_line(data = roc_grid, aes(x = fpr, y = sensitivity, group = factor(seed)), color = "#527A9E", alpha = 0.28, size = 0.35) +
    geom_line(data = roc_summary, aes(x = fpr, y = mean_sensitivity), color = "#B2182B", size = 0.95) +
    geom_abline(slope = 1, intercept = 0, linetype = 2, color = "#777777", size = 0.35) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    labs(x = "False-positive rate (patch level)", y = "Sensitivity",
         title = "ASCR one-stage patch classifier ROC",
         subtitle = "ResNet18 + DenseNet121 mean; five detector seeds; ribbon = 95% t interval") +
    theme_minimal(base_size = 8) +
    theme(plot.title = element_text(face = "bold", size = 9), plot.subtitle = element_text(size = 7),
          panel.grid.minor = element_blank(), panel.border = element_rect(color = "#333333", fill = NA, size = 0.35),
          legend.position = "none")
}
save_figure("figure4_patch_roc_R", 183, 118, draw_figure4)

# -------------------------------------------------------------------------
# Figure 5: row/column-normalized confusion matrices
# -------------------------------------------------------------------------

avg_pred <- aggregate(probability ~ sample_id + source + label, data = pred, FUN = mean)
avg_pred$true_class <- ifelse(as.integer(avg_pred$label) == 1, "Positive", "Normal")
avg_pred$pred_class <- ifelse(avg_pred$probability >= 0.5, "Positive", "Normal")
counts <- as.data.frame(table(True = factor(avg_pred$true_class, levels = c("Positive", "Normal")),
                              Predicted = factor(avg_pred$pred_class, levels = c("Positive", "Normal"))))
names(counts)[3] <- "count"
counts$row_percent <- ave(counts$count, counts$True, FUN = function(x) 100 * x / sum(x))
counts$column_percent <- ave(counts$count, counts$Predicted, FUN = function(x) 100 * x / sum(x))
long_cm <- rbind(
  transform(counts, normalization = "Row-normalized", percent = row_percent),
  transform(counts, normalization = "Column-normalized", percent = column_percent)
)
long_cm$label <- sprintf("%d\n%.1f%%", long_cm$count, long_cm$percent)
write_csv_safe(avg_pred, file.path(SRC, "figure5_patch_confusion_predictions_mean5.csv"))
write_csv_safe(long_cm, file.path(SRC, "figure5_confusion_matrix_source_data.csv"))

draw_figure5 <- function() {
  ggplot(long_cm, aes(x = Predicted, y = True, fill = percent)) +
    geom_tile(color = "white", size = 0.8) +
    geom_text(aes(label = label), size = 3.0, lineheight = 0.9, fontface = "bold") +
    facet_wrap(~normalization) +
    scale_fill_gradient(low = "#F4F7FA", high = "#2166AC", limits = c(0, 100), name = "%") +
    scale_y_discrete(limits = rev(c("Positive", "Normal"))) +
    labs(x = "Predicted class", y = "True class",
         title = "ASCR patch-classification confusion matrix",
         subtitle = "Mean probability across five seeds; threshold = 0.50; counts and percentages shown") +
    theme_minimal(base_size = 8) +
    theme(plot.title = element_text(face = "bold", size = 9), plot.subtitle = element_text(size = 7),
          panel.grid = element_blank(), strip.text = element_text(face = "bold", size = 8),
          axis.title = element_text(size = 8), legend.position = "right")
}
save_figure("figure5_confusion_matrix_R", 145, 105, draw_figure5)

# -------------------------------------------------------------------------
# Figure 6: Grad-CAM overlays (numeric arrays prepared outside R)
# -------------------------------------------------------------------------

sel6 <- read.csv(file.path(SRC, "figure6_gradcam_selected_cases.csv"), check.names = FALSE)
heat_dir <- file.path(SRC, "gradcam_heatmaps")
heat_raster <- function(h) {
  dims <- dim(h)
  h <- matrix(pmin(1, pmax(0, as.vector(h))), nrow = dims[1], ncol = dims[2])
  pal <- grDevices::colorRampPalette(c("#2C7BB6", "#ABD9E9", "#FFFFBF", "#F46D43", "#D73027"))(256)
  idx <- pmax(1, pmin(256, floor(h * 255) + 1))
  alpha <- 0.08 + 0.62 * h
  rgb_values <- grDevices::col2rgb(pal[idx])
  cols <- grDevices::rgb(rgb_values[1, ], rgb_values[2, ], rgb_values[3, ],
                         alpha = round(as.vector(alpha) * 255), maxColorValue = 255)
  matrix(cols, nrow = nrow(h), ncol = ncol(h)) |>
    as.raster()
}

draw_figure6 <- function() {
  op <- par(no.readonly = TRUE); on.exit(par(op), add = TRUE)
  par(mfrow = c(1, 3), mar = c(2.0, 0.5, 2.4, 0.4), oma = c(0, 0, 1.4, 0))
  for (i in seq_len(nrow(sel6))) {
    s <- sel6[i, ]
    x <- read_gray(s$image_path)
    h <- as.matrix(read.csv(file.path(heat_dir, paste0(s$case, "_ensemble.csv")), header = FALSE))
    draw_raster_panel(x, title = paste0(s$label_text, "\np=", sprintf("%.3f", as.numeric(s$probability))))
    rasterImage(heat_raster(h), 0, nrow(x), ncol(x), 0, interpolate = TRUE)
    # The current local patch masks are support/crop masks (often nearly full
    # patch), not radiologist pixel-level lesion annotations.  They are not
    # drawn here to avoid implying a false lesion boundary.
    if (s$case == "TP") mtext("heatmap overlay; no pixel-level lesion mask", side = 1, line = 0.2, cex = 0.52)
    if (s$case == "hard_positive") mtext("hard positive; illustration cutoff p<0.99", side = 1, line = 0.2, cex = 0.52)
    if (s$case == "FP") mtext("heatmap overlay; no pixel-level lesion mask", side = 1, line = 0.2, cex = 0.52)
  }
  mtext("Grad-CAM of the two-backbone ensemble (target layers: ResNet18 layer4; DenseNet121 denseblock4)", outer = TRUE, cex = 0.74, font = 2)
}
save_figure("figure6_gradcam_R", 183, 78, draw_figure6)

cat("Generated current downstream figures and source data in", OUT, "\n")
