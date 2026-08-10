#!/usr/bin/env Rscript

# Build the manuscript figure/table package from locked project artifacts.
# All plotting, raster composition, preview export, and vector export use R.

lib_root <- "/root/autodl-tmp/envs/r-ascr"
.libPaths(c(lib_root, .libPaths()))

required <- c(
  "ggplot2", "patchwork", "svglite", "ragg", "scales", "png", "jsonlite"
)
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Missing required R packages: ", paste(missing, collapse = ", "))
}

library(ggplot2)
library(patchwork)

root <- "/root/code"
data_root <- "/root/autodl-tmp/dmgr-data"
figure_dir <- file.path(root, "docs/figures/current")
table_dir <- file.path(root, "docs/tables/current")
source_dir <- file.path(root, "docs/tables/source_data")

# These are dedicated generated-output directories requested by the user.
# Keep existing artifacts so individual figures can be rebuilt without
# deleting the rest of the manuscript package.
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

method_colors <- c(
  real_only = "#6F7782",
  real_only_positive_oversampling = "#A7ADB5",
  simple_insert = "#C5C9CF",
  poisson_blending = "#B8BDC5",
  copy_paste_v2 = "#AAB1BA",
  spade = "#8793A1",
  ddpm_inpainting = "#7F8FA4",
  lefusion_15k = "#4E79A7",
  gcdm_5k = "#B07AA1",
  global_only_repaint = "#C6CBD2",
  single_local_repaint = "#AEB6C1",
  local_posthoc = "#8E9AAA",
  global_local_no_grad = "#59A14F",
  no_gradient = "#59A14F",
  original_ascr = "#E59C52",
  repaired_ascr = "#C83E4D"
)

method_labels <- c(
  real_only = "Real-only",
  real_only_positive_oversampling = "Positive oversampling",
  simple_insert = "Simple insertion",
  poisson_blending = "Poisson blending",
  copy_paste_v2 = "Copy–Paste",
  spade = "SPADE",
  ddpm_inpainting = "DDPM inpainting",
  lefusion_15k = "LeFusion 15k",
  gcdm_5k = "GCDM 5k",
  global_only_repaint = "Global only",
  single_local_repaint = "Single Local RePaint",
  local_posthoc = "Local post-hoc",
  global_local_no_grad = "Dual-prior, no rectification",
  no_gradient = "Dual-prior, no rectification",
  original_ascr = "ASCR (step size 0.40)",
  repaired_ascr = "ASCR"
)

read_csv <- function(path) {
  if (!file.exists(path)) stop("Missing source artifact: ", path)
  read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}

normalize_method <- function(x) {
  x[x == "real_only_oversampled"] <- "real_only_positive_oversampling"
  x[x == "copy_paste"] <- "copy_paste_v2"
  x[x == "lefusion"] <- "lefusion_15k"
  x[x == "gcdm"] <- "gcdm_5k"
  x[x == "ascr"] <- "original_ascr"
  x[x == "rect_step_020"] <- "repaired_ascr"
  x
}

write_public_csv <- function(frame, path, ...) {
  public <- frame
  for (column in names(public)) {
    if (is.factor(public[[column]])) {
      public[[column]] <- as.character(public[[column]])
    }
    if (!is.character(public[[column]])) next
    public[[column]] <- gsub(
      "repaired_ascr", "ascr", public[[column]], fixed = TRUE
    )
    public[[column]] <- gsub(
      "original_ascr", "ascr_eta_040", public[[column]], fixed = TRUE
    )
  }
  write.csv(public, path, ...)
}

theme_pub <- function(base_size = 7) {
  theme_classic(base_size = base_size, base_family = "sans") +
    theme(
      axis.line = element_line(size = 0.35, colour = "#202124"),
      axis.ticks = element_line(size = 0.35, colour = "#202124"),
      axis.ticks.length = grid::unit(1.3, "mm"),
      axis.title = element_text(size = base_size + 0.5),
      axis.text = element_text(size = base_size),
      legend.title = element_blank(),
      legend.text = element_text(size = base_size - 0.3),
      plot.title = element_text(size = base_size + 1.0, face = "bold", hjust = 0),
      plot.subtitle = element_text(size = base_size - 0.1, colour = "#4B5563"),
      plot.caption = element_text(size = base_size - 0.7, colour = "#4B5563"),
      plot.tag = element_text(size = base_size + 1.6, face = "bold"),
      panel.grid = element_blank(),
      plot.margin = margin(4, 5, 4, 5)
    )
}

save_pub_r <- function(plot, stem, width_mm = 183, height_mm = 100) {
  width <- width_mm / 25.4
  height <- height_mm / 25.4
  svg_path <- file.path(figure_dir, paste0(stem, ".svg"))
  pdf_path <- file.path(figure_dir, paste0(stem, ".pdf"))
  png_path <- file.path(figure_dir, paste0(stem, ".png"))
  tiff_path <- file.path(figure_dir, paste0(stem, ".tiff"))

  svglite::svglite(svg_path, width = width, height = height, bg = "white")
  print(plot)
  dev.off()

  grDevices::cairo_pdf(
    pdf_path, width = width, height = height, family = "sans", bg = "white"
  )
  print(plot)
  dev.off()

  ragg::agg_png(
    png_path, width = width, height = height, units = "in",
    res = 300, background = "white"
  )
  print(plot)
  dev.off()

  ragg::agg_tiff(
    tiff_path, width = width, height = height, units = "in",
    res = 600, compression = "lzw", background = "white"
  )
  print(plot)
  dev.off()
}

box_df <- function(
  xmin, xmax, ymin, ymax, title, subtitle, fill,
  title_size = 2.35, subtitle_size = 1.78
) {
  data.frame(
    xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax,
    x = (xmin + xmax) / 2,
    title_y = ymin + 0.64 * (ymax - ymin),
    subtitle_y = ymin + 0.27 * (ymax - ymin),
    title = title, subtitle = subtitle, fill = fill,
    title_size = title_size, subtitle_size = subtitle_size,
    stringsAsFactors = FALSE
  )
}

arrow_df <- function(
  x, y, xend, yend, dashed = FALSE, colour = "#4B5563"
) {
  data.frame(
    x = x, y = y, xend = xend, yend = yend,
    dashed = dashed, colour = colour
  )
}

draw_schematic <- function(boxes, arrows, xlim, ylim, annotations = NULL) {
  p <- ggplot() +
    geom_rect(
      data = boxes,
      aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = fill),
      colour = "#374151", size = 0.42
    ) +
    scale_fill_identity() +
    geom_segment(
      data = arrows,
      aes(
        x = x, y = y, xend = xend, yend = yend,
        linetype = dashed, colour = colour
      ),
      size = 0.48,
      arrow = grid::arrow(length = grid::unit(1.6, "mm"), type = "closed")
    ) +
    scale_linetype_manual(
      values = c(`FALSE` = "solid", `TRUE` = "22"), guide = "none"
    ) +
    scale_colour_identity() +
    geom_text(
      data = boxes,
      aes(x = x, y = title_y, label = title, size = title_size),
      family = "sans", fontface = "bold", lineheight = 0.94
    ) +
    geom_text(
      data = boxes,
      aes(x = x, y = subtitle_y, label = subtitle, size = subtitle_size),
      family = "sans", colour = "#4B5563", lineheight = 0.94
    ) +
    scale_size_identity() +
    coord_cartesian(xlim = xlim, ylim = ylim, clip = "off", expand = FALSE) +
    theme_void(base_family = "sans") +
    theme(
      plot.background = element_rect(fill = "white", colour = NA),
      plot.margin = margin(4, 4, 4, 4)
    )

  if (!is.null(annotations)) {
    p <- p + geom_text(
      data = annotations,
      aes(
        x = x, y = y, label = label, size = size,
        fontface = fontface, colour = colour
      ),
      family = "sans",
      hjust = annotations$hjust,
      vjust = annotations$vjust,
      lineheight = 0.94
    )
  }
  p
}

# ---------------------------------------------------------------------------
# Data builders
# ---------------------------------------------------------------------------

load_frozen_rows <- function() {
  sources <- c(
    core = file.path(
      data_root, "reports/froc/cbis_frozen_test_v1/core/froc_metrics.csv"
    ),
    copy_paste_v2 = file.path(
      data_root,
      "reports/froc/cbis_frozen_test_v1/copy_paste_v2/froc_metrics.csv"
    ),
    spade = file.path(
      data_root, "reports/froc/cbis_frozen_test_v1/spade/froc_metrics.csv"
    ),
    ddpm_inpainting = file.path(
      data_root,
      "reports/froc/cbis_frozen_test_v1/ddpm_inpainting/froc_metrics.csv"
    ),
    repaired = file.path(
      data_root, "ascr-rectification-diagnosis-v1/frozen_test/froc_metrics.csv"
    ),
    lefusion_15k = file.path(
      data_root, "sota-cbis-v1/lefusion/froc_frozen_test_normal1136/froc_metrics.csv"
    ),
    gcdm_5k = file.path(
      data_root, "sota-cbis-v1/gcdm/froc_frozen_test_normal1136/froc_metrics.csv"
    )
  )
  frames <- list()
  for (source in names(sources)) {
    x <- read_csv(sources[[source]])
    x <- x[x$dataset == "cbis_test" & x$dataset_type == "positive", ]
    if (source == "core") x <- x[x$group != "ascr", ]
    x$method <- normalize_method(x$group)
    frames[[source]] <- x
  }
  out <- do.call(rbind, frames)
  rownames(out) <- NULL
  out
}

build_detection_table <- function() {
  raw <- load_frozen_rows()
  targets <- c(0.25, 0.5, 1, 2, 4)
  per_seed <- aggregate(sensitivity ~ seed + method, raw, mean)
  real <- per_seed[per_seed$method == "real_only", c("seed", "sensitivity")]
  names(real)[2] <- "real_cpm"

  rows <- list()
  for (method in unique(raw$method)) {
    xraw <- raw[raw$method == method, ]
    xseed <- per_seed[per_seed$method == method, ]
    xseed <- merge(xseed, real, by = "seed", all.x = TRUE)
    if (nrow(xseed) != 5L || any(!is.finite(xseed$real_cpm))) {
      stop("Frozen CBIS detection table requires five paired seeds: ", method)
    }
    delta <- xseed$sensitivity - xseed$real_cpm
    half <- if (method == "real_only") NA_real_ else
      qt(0.975, 4) * sd(delta) / sqrt(5)
    row <- data.frame(
      method = method,
      method_label = unname(method_labels[method]),
      cpm_mean = mean(xseed$sensitivity),
      cpm_sd = sd(xseed$sensitivity),
      delta_cpm = if (method == "real_only") NA_real_ else mean(delta),
      seed_ci95_low = if (method == "real_only") NA_real_ else mean(delta) - half,
      seed_ci95_high = if (method == "real_only") NA_real_ else mean(delta) + half,
      p_value = if (method == "real_only") NA_real_ else
        t.test(xseed$sensitivity, xseed$real_cpm, paired = TRUE)$p.value,
      n_seeds = 5L,
      stringsAsFactors = FALSE
    )
    for (target in targets) {
      z <- xraw[abs(xraw$fp_target - target) < 1e-9, "sensitivity"]
      if (length(z) != 5L) {
        stop("Expected five sensitivity values at FP=", target, ": ", method)
      }
      suffix <- gsub("\\.", "", format(target, trim = TRUE))
      row[[paste0("sens_", suffix, "_mean")]] <- mean(z)
      row[[paste0("sens_", suffix, "_sd")]] <- sd(z)
    }
    rows[[method]] <- row
  }
  out <- do.call(rbind, rows)
  out <- out[order(out$cpm_mean, decreasing = TRUE), ]
  rownames(out) <- NULL
  main_table <- out[, c(
    "method", "method_label",
    "sens_025_mean", "sens_05_mean", "sens_1_mean",
    "sens_2_mean", "sens_4_mean",
    "cpm_mean", "cpm_sd", "delta_cpm",
    "seed_ci95_low", "seed_ci95_high", "p_value", "n_seeds"
  )]
  write_public_csv(
    main_table, file.path(table_dir, "table3_downstream_detection_R.csv"),
    row.names = FALSE, na = ""
  )
  out
}

build_external_detection_table <- function() {
  sources <- list(
    list(
      dataset = "INbreast",
      positive_set = "inbreast_positive",
      normal_set = "inbreast_normal",
      path = file.path(
        data_root,
        "reports/froc/ascr_rectification_repaired_v1_inbreast/froc_metrics.csv"
      )
    ),
    list(
      dataset = "INbreast",
      positive_set = "inbreast_positive",
      normal_set = "inbreast_normal",
      path = file.path(
        data_root, "sota-cbis-v1/lefusion/froc_inbreast/froc_metrics.csv"
      )
    ),
    list(
      dataset = "INbreast",
      positive_set = "inbreast_positive",
      normal_set = "inbreast_normal",
      path = file.path(
        data_root, "sota-cbis-v1/gcdm/froc_inbreast/froc_metrics.csv"
      )
    ),
    list(
      dataset = "VinDr-Mammo",
      positive_set = "vindr_positive",
      normal_set = "vindr_normal",
      path = file.path(
        data_root, "reports/froc/vindr_external_frozen_v1/froc_metrics.csv"
      )
    ),
    list(
      dataset = "INbreast",
      positive_set = "inbreast_positive",
      normal_set = "inbreast_normal",
      main_missing_methods = TRUE,
      path = file.path(
        data_root,
        "reports/froc/main_external_missing_v1/inbreast/froc_metrics.csv"
      )
    ),
    list(
      dataset = "VinDr-Mammo",
      positive_set = "vindr_positive",
      normal_set = "vindr_normal",
      main_missing_methods = TRUE,
      path = file.path(
        data_root,
        "reports/froc/main_external_missing_v1/vindr/froc_metrics.csv"
      )
    )
  )
  frames <- list()
  normal_frames <- list()
  for (index in seq_along(sources)) {
    source <- sources[[index]]
    x <- read_csv(source$path)
    if (!is.null(source$main_missing_methods)) {
      x <- x[
        x$group != "copy_paste" |
          grepl("^copy-paste-v2-seed", x$run_name),
      ]
    }
    x$method <- normalize_method(x$group)
    x$method[x$method == "global_local_no_grad"] <- "no_gradient"
    x$dataset_label <- source$dataset
    positive <- x[
      x$dataset == source$positive_set & x$dataset_type == "positive",
    ]
    frames[[index]] <- positive[, c(
      "dataset_label", "method", "seed", "fp_target", "sensitivity"
    )]
    normal <- x[x$dataset == source$normal_set, ]
    normal_frames[[index]] <- normal[, c(
      "dataset_label", "method", "seed", "fp_target",
      "nonlesion_fp_per_image"
    )]
  }
  raw <- do.call(rbind, frames)
  raw <- raw[!duplicated(raw[, c(
    "dataset_label", "method", "seed", "fp_target"
  )]), ]
  normal_raw <- do.call(rbind, normal_frames)
  normal_raw <- normal_raw[!duplicated(normal_raw[, c(
    "dataset_label", "method", "seed", "fp_target"
  )]), ]

  available_methods <- c(
    "real_only", "real_only_positive_oversampling",
    "simple_insert", "copy_paste_v2", "poisson_blending",
    "ddpm_inpainting", "spade", "gcdm_5k",
    "lefusion_15k", "repaired_ascr"
  )
  all_methods <- c(
    "real_only", "real_only_positive_oversampling",
    "simple_insert", "copy_paste_v2", "poisson_blending",
    "ddpm_inpainting", "spade", "gcdm_5k",
    "lefusion_15k", "repaired_ascr"
  )
  raw <- raw[raw$method %in% available_methods, ]
  expected <- expand.grid(
    dataset = c("INbreast", "VinDr-Mammo"),
    method = available_methods,
    stringsAsFactors = FALSE
  )
  grid_counts <- aggregate(
    sensitivity ~ dataset_label + method, raw, length
  )
  if (
    !setequal(
      paste(grid_counts$dataset_label, grid_counts$method),
      paste(expected$dataset, expected$method)
    ) ||
    any(grid_counts$sensitivity != 25L)
  ) {
    stop("Available external rows must form a 2 x 10 x 5 x 5 locked grid.")
  }

  normal_seed <- aggregate(
    nonlesion_fp_per_image ~ dataset_label + method + seed,
    normal_raw, mean
  )
  normal_mean <- aggregate(
    nonlesion_fp_per_image ~ dataset_label + method,
    normal_seed, mean
  )
  names(normal_mean)[3] <- "normal_fp_mean"
  normal_sd <- aggregate(
    nonlesion_fp_per_image ~ dataset_label + method,
    normal_seed, sd
  )
  names(normal_sd)[3] <- "normal_fp_std"
  audit_fp <- merge(
    normal_mean, normal_sd,
    by = c("dataset_label", "method"), all = TRUE
  )
  rows <- list()
  for (dataset in c("INbreast", "VinDr-Mammo")) {
    for (method in all_methods) {
      x <- raw[raw$dataset_label == dataset & raw$method == method, ]
      evaluated <- nrow(x) == 25L
      if (evaluated) {
        seed_cpm <- aggregate(sensitivity ~ seed, x, mean)
        cpm_half <- qt(0.975, 4) * sd(seed_cpm$sensitivity) / sqrt(5)
        audit <- audit_fp[
          audit_fp$dataset_label == dataset & audit_fp$method == method,
        ]
        row <- data.frame(
          dataset = dataset,
          method = method,
          method_label = unname(method_labels[method]),
          cpm_mean = mean(seed_cpm$sensitivity),
          cpm_sd = sd(seed_cpm$sensitivity),
          cpm_ci95_low = mean(seed_cpm$sensitivity) - cpm_half,
          cpm_ci95_high = mean(seed_cpm$sensitivity) + cpm_half,
          n_seeds = 5L,
          mean_external_nonlesion_fp_across_targets = audit$normal_fp_mean,
          mean_external_nonlesion_fp_sd = audit$normal_fp_std,
          evaluation_status = "evaluated",
          threshold_definition = paste(
            "Per-method and per-seed thresholds calibrated on CBIS validation",
            "non-lesion candidates at 0.25, 0.5, 1, 2 and 4 FP targets"
          ),
          stringsAsFactors = FALSE
        )
      } else {
        row <- data.frame(
          dataset = dataset,
          method = method,
          method_label = unname(method_labels[method]),
          cpm_mean = NA_real_, cpm_sd = NA_real_,
          cpm_ci95_low = NA_real_, cpm_ci95_high = NA_real_,
          n_seeds = 0L,
          mean_external_nonlesion_fp_across_targets = NA_real_,
          mean_external_nonlesion_fp_sd = NA_real_,
          evaluation_status = "not yet evaluated",
          threshold_definition = "not yet evaluated",
          stringsAsFactors = FALSE
        )
      }
      for (target in c(0.25, 0.5, 1, 2, 4)) {
        z <- x[abs(x$fp_target - target) < 1e-9, "sensitivity"]
        suffix <- gsub("\\.", "", format(target, trim = TRUE))
        row[[paste0("sens_", suffix, "_mean")]] <- if (evaluated) {
          mean(z)
        } else {
          NA_real_
        }
        row[[paste0("sens_", suffix, "_sd")]] <- if (evaluated) {
          sd(z)
        } else {
          NA_real_
        }
      }
      rows[[paste(dataset, method)]] <- row
    }
  }
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  write_public_csv(
    out, file.path(table_dir, "table5_external_generalization_R.csv"),
    row.names = FALSE, na = ""
  )
  out
}

build_external_generation_rows <- function() {
  frames <- list()
  for (dataset in c("inbreast", "vindr")) {
    metrics_root <- file.path(
      data_root, "table2-external-regeneration-v1",
      dataset, "generation_metrics"
    )
    quality <- read_csv(file.path(metrics_root, "distribution_quality.csv"))
    location <- read_csv(file.path(metrics_root, "lesion_location_summary.csv"))
    wide_mean <- reshape(
      location[, c("group", "metric", "mean")],
      idvar = "group", timevar = "metric", direction = "wide"
    )
    names(wide_mean) <- sub("^mean\\.", "", names(wide_mean))
    wide_low <- reshape(
      location[, c("group", "metric", "bootstrap_ci95_low")],
      idvar = "group", timevar = "metric", direction = "wide"
    )
    names(wide_low) <- sub(
      "^bootstrap_ci95_low\\.", "", names(wide_low)
    )
    names(wide_low)[names(wide_low) != "group"] <- paste0(
      names(wide_low)[names(wide_low) != "group"], "_ci95_low"
    )
    wide_high <- reshape(
      location[, c("group", "metric", "bootstrap_ci95_high")],
      idvar = "group", timevar = "metric", direction = "wide"
    )
    names(wide_high) <- sub(
      "^bootstrap_ci95_high\\.", "", names(wide_high)
    )
    names(wide_high)[names(wide_high) != "group"] <- paste0(
      names(wide_high)[names(wide_high) != "group"], "_ci95_high"
    )
    out <- Reduce(
      function(left, right) merge(left, right, by = "group", all = TRUE),
      list(quality, wide_mean, wide_low, wide_high)
    )
    out$dataset <- ifelse(dataset == "inbreast", "INbreast", "VinDr-Mammo")
    out$method <- out$group
    out$method_label <- unname(method_labels[out$method])
    frames[[dataset]] <- out
  }
  out <- do.call(rbind, frames)
  if (
    nrow(out) != 10L ||
    any(out$real_count != 54L) ||
    any(out$generated_count != 54L)
  ) {
    stop("External generation table must use 2 x 5 rows with 54 locked pairs.")
  }
  rownames(out) <- NULL
  out
}

load_cbis_quality_summary <- function() {
  old <- read_csv(
    file.path(
      data_root, "ascr-mechanism-ablation-v1/audit/three_axis_rows.csv"
    )
  )
  repaired <- read_csv(
    file.path(
      data_root,
      "ascr-rectification-diagnosis-v1/audit/three_axis_rows.csv"
    )
  )
  old <- old[old$group %in% c(
    "global_only_repaint", "single_local_repaint", "local_posthoc"
  ), ]
  repaired <- repaired[repaired$group %in% c(
    "global_local_no_grad", "ascr", "rect_step_020"
  ), ]
  repaired$group[repaired$group == "ascr"] <- "original_ascr"
  repaired$group[repaired$group == "rect_step_020"] <- "repaired_ascr"
  rows <- rbind(old, repaired)
  if (
    nrow(rows) != 396L ||
    any(table(rows$group) != 66L)
  ) {
    stop("CBIS quality table requires six methods x 66 locked pairs.")
  }
  summaries <- lapply(split(rows, rows$group), function(x) {
    data.frame(
      method = x$group[1],
      method_label = unname(method_labels[x$group[1]]),
      background_mae = mean(x$support_background_mae),
      background_ssim = mean(x$support_background_ssim),
      support_edge_mae = mean(x$support_background_edge_mae),
      lesion_highpass_p95 = mean(x$lesion_highpass_p95),
      component_count_mean = mean(x$calc_component_count),
      component_area_median = median(x$calc_area_p50, na.rm = TRUE),
      outside_mask_mae = mean(x$outside_mask_mae),
      n = nrow(x),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, summaries)
  order_methods <- c(
    "global_only_repaint", "single_local_repaint", "local_posthoc",
    "global_local_no_grad", "original_ascr", "repaired_ascr"
  )
  out <- out[match(order_methods, out$method), ]
  rownames(out) <- NULL
  out
}

build_generation_quality_tables <- function() {
  internal <- load_cbis_quality_summary()
  write_public_csv(
    internal, file.path(table_dir, "table3_generation_quality_R.csv"),
    row.names = FALSE, na = ""
  )

  external <- build_external_generation_rows()
  external <- external[, c(
    "dataset", "group", "method_label", "frd_v1", "fid_clean",
    "lesion_iou", "lesion_iou_ci95_low", "lesion_iou_ci95_high",
    "component_recall", "component_recall_ci95_low",
    "component_recall_ci95_high", "mask_spill_ratio",
    "mask_spill_ratio_ci95_low", "mask_spill_ratio_ci95_high",
    "generated_count"
  )]
  names(external)[names(external) == "group"] <- "method"
  names(external)[names(external) == "generated_count"] <- "n"
  external$frd_ci95_low <- NA_real_
  external$frd_ci95_high <- NA_real_
  external$fid_ci95_low <- NA_real_
  external$fid_ci95_high <- NA_real_
  write_public_csv(
    external,
    file.path(table_dir, "tableS3_external_generation_quality_R.csv"),
    row.names = FALSE, na = ""
  )
  list(internal = internal, external = external)
}

build_dataset_table <- function() {
  catalog <- read_csv("/root/autodl-tmp/datasets/catalog.csv")
  cbis <- read_csv(
    "/root/autodl-tmp/dmgr-cbis/manifests/calcification_manifest.csv"
  )
  patch <- read_csv(
    file.path(data_root, "patches-v1/patch_manifest_clinical.csv")
  )
  local_filtered <- read_csv(
    file.path(
      data_root,
      "patches-local-80-filtered-v1/patch_manifest_clinical.csv"
    )
  )

  cbis_row <- function(split, label, use) {
    z <- cbis[cbis$split == split, ]
    lesion_key <- paste(
      z$patient_id, z$laterality, z$abnormality_id, sep = "|"
    )
    data.frame(
      dataset_split = label,
      patients = length(unique(z$patient_id)),
      studies = NA_integer_,
      images = length(unique(z$full_image_path)),
      lesions = length(unique(lesion_key)),
      positive_patches = NA_integer_,
      background_patches = NA_integer_,
      synthetic_positive_patches = NA_integer_,
      use = use,
      stringsAsFactors = FALSE
    )
  }
  external_row <- function(dataset, split, label, patient_unit, use) {
    z <- catalog[catalog$dataset == dataset & catalog$split == split, ]
    positive <- z[z$sample_role == "positive", ]
    data.frame(
      dataset_split = label,
      patients = if (patient_unit == "patient")
        length(unique(z$patient_id[nzchar(z$patient_id)])) else NA_integer_,
      studies = if (patient_unit == "study")
        length(unique(z$study_id[nzchar(z$study_id)])) else NA_integer_,
      images = length(unique(z$image_id[nzchar(z$image_id)])),
      lesions = nrow(positive),
      positive_patches = NA_integer_,
      background_patches = NA_integer_,
      synthetic_positive_patches = NA_integer_,
      use = use,
      stringsAsFactors = FALSE
    )
  }
  global_train <- patch[patch$split == "train" & patch$kind == "global", ]
  local_train <- patch[patch$split == "train" & patch$kind == "local", ]
  detector_local <- local_filtered[
    local_filtered$split == "train" & local_filtered$kind == "local",
  ]
  detector_manifest <- read_csv(
    file.path(
      data_root,
      "ascr-rectification-diagnosis-v1/confirmation/downstream/seed9201",
      "rect_step_020/train_records.csv"
    )
  )
  detector_counts <- table(
    detector_manifest$label,
    grepl("^synthetic_", detector_manifest$source)
  )
  detector_positive <- sum(
    detector_manifest$label == 1 &
      !grepl("^synthetic_", detector_manifest$source)
  )
  detector_background <- sum(detector_manifest$label == 0)
  detector_synthetic <- sum(
    detector_manifest$label == 1 &
      grepl("^synthetic_", detector_manifest$source)
  )
  if (
    detector_positive != 445L ||
    detector_background != 3908L ||
    detector_synthetic != 66L
  ) {
    stop("Unexpected detector-mixture counts in the final manifest.")
  }

  out <- rbind(
    cbis_row(
      "train", "CBIS-DDSM train",
      "Diffusion and detector development"
    ),
    cbis_row(
      "val", "CBIS-DDSM validation",
      "Checkpoint and threshold selection"
    ),
    cbis_row(
      "test", "CBIS-DDSM frozen test",
      "Internal lesion-level evaluation"
    ),
    data.frame(
      dataset_split = "Global DDPM training bank",
      patients = length(unique(global_train$patient_id)),
      studies = NA_integer_,
      images = length(unique(global_train$source_image_path)),
      lesions = NA_integer_,
      positive_patches = NA_integer_,
      background_patches = nrow(global_train),
      synthetic_positive_patches = NA_integer_,
      use = "Train 256 x 256 anatomy prior",
      stringsAsFactors = FALSE
    ),
    data.frame(
      dataset_split = "Local DDPM training bank",
      patients = length(unique(local_train$patient_id)),
      studies = NA_integer_,
      images = length(unique(local_train$source_image_path)),
      lesions = NA_integer_,
      positive_patches = nrow(local_train),
      background_patches = NA_integer_,
      synthetic_positive_patches = NA_integer_,
      use = "Train 80 x 80 lesion prior",
      stringsAsFactors = FALSE
    ),
    data.frame(
      dataset_split = "Detector training mixture",
      patients = length(unique(c(
        global_train$patient_id, detector_local$patient_id
      ))),
      studies = NA_integer_,
      images = length(unique(c(
        global_train$source_image_path, detector_local$source_image_path
      ))),
      lesions = NA_integer_,
      positive_patches = detector_positive,
      background_patches = detector_background,
      synthetic_positive_patches = detector_synthetic,
      use = "Train each augmentation-matched detector",
      stringsAsFactors = FALSE
    ),
    external_row(
      "inbreast", "inbreast_external", "INbreast external",
      "patient", "External evaluation; pixel masks"
    ),
    external_row(
      "vindr-mammo", "vindr_external_frozen", "VinDr-Mammo external",
      "study", "External evaluation; official boxes"
    )
  )
  write_public_csv(
    out, file.path(table_dir, "table1_dataset_splits_R.csv"),
    row.names = FALSE, na = ""
  )
  out
}

build_method_configuration_table <- function() {
  meta <- jsonlite::fromJSON(
    file.path(
      data_root,
      "ascr-rectification-diagnosis-v1/generation/rect_step_020/metadata.json"
    )
  )
  out <- data.frame(
    component = c(
      "Global diffusion prior", "Local diffusion prior",
      "ASCR sampler", "Patch detector"
    ),
    input = c(
      "256 x 256 anatomy patches", "80 x 80 lesion patches",
      "Frozen Global + Local predictions; core/support masks",
      "80 x 80 candidates from 256 x 256 evaluation patches"
    ),
    objective = c(
      "Unconditional DDPM denoising", "Unconditional DDPM denoising",
      "Sparse HF/count + calibrated x0/DC/contrast rectification",
      "Binary lesion classification"
    ),
    trainable_parameters = c(
      "34,280,706", "25,115,970", "0", ""
    ),
    reused_frozen_parameters = c(
      "0", "0", "59,396,676", "0"
    ),
    selected_checkpoint = c(
      "step 50,000", "step 30,000",
      "Global 50k + Local 30k", "step 4,000; five seeds"
    ),
    locked_setting = c(
      "1,000-step DDPM", "1,000-step DDPM",
      paste0(
        "eta=", format(meta$ascr_step_size, nsmall = 2),
        "; final 20%; boundary lock=", meta$ascr_boundary_trajectory_lock_weight
      ),
      "Stride 32; NMS IoU 0.30"
    ),
    stringsAsFactors = FALSE
  )
  write_public_csv(
    out, file.path(table_dir, "table2_method_configuration_R.csv"),
    row.names = FALSE, na = ""
  )
  out
}

build_ablation_table <- function() {
  ablation <- read_csv(
    file.path(root, "docs/tables/current/ascr_repaired_mechanism_ablation.csv")
  )
  paired <- read_csv(
    file.path(root, "docs/tables/current/ascr_repaired_paired_comparisons.csv")
  )
  quality <- load_cbis_quality_summary()
  ablation$method <- normalize_method(ablation$method)
  paired$method <- sub(
    "^repaired_ascr_minus_", "", paired$contrast
  )
  names(paired)[names(paired) == "mean_delta_cpm"] <- "ascr_gain_cpm"
  names(paired)[names(paired) == "ci95_low"] <- "ascr_gain_ci95_low"
  names(paired)[names(paired) == "ci95_high"] <- "ascr_gain_ci95_high"
  names(paired)[names(paired) == "p_two_sided"] <- "ascr_gain_p"
  names(paired)[names(paired) == "repaired_wins"] <- "ascr_wins"
  out <- merge(ablation, quality, by = "method", all.x = TRUE)
  out <- merge(
    out,
    paired[, c(
      "method", "ascr_gain_cpm", "ascr_gain_ci95_low",
      "ascr_gain_ci95_high", "ascr_gain_p", "ascr_wins"
    )],
    by = "method", all.x = TRUE
  )
  out$method_label <- unname(method_labels[out$method])
  order_methods <- c(
    "single_local_repaint", "local_posthoc",
    "global_local_no_grad", "original_ascr", "repaired_ascr"
  )
  out <- out[match(order_methods, out$method), ]
  out <- out[, c(
    "method", "method_label", "global_prior", "local_prior",
    "joint_trajectory", "gradient_rectification", "step_size",
    "cpm_mean", "cpm_std",
    "ascr_gain_cpm", "ascr_gain_ci95_low", "ascr_gain_ci95_high",
    "ascr_wins", "ascr_gain_p",
    "background_mae",
    "background_ssim", "support_edge_mae",
    "lesion_highpass_p95"
  )]
  table_out <- out[, c(
    "method", "method_label", "global_prior", "local_prior",
    "joint_trajectory", "gradient_rectification", "step_size",
    "cpm_mean", "cpm_std",
    "ascr_gain_cpm", "ascr_gain_ci95_low", "ascr_gain_ci95_high",
    "ascr_wins", "ascr_gain_p"
  )]
  write_public_csv(
    table_out, file.path(table_dir, "table4_mechanism_ablation_R.csv"),
    row.names = FALSE, na = ""
  )
  out
}

# ---------------------------------------------------------------------------
# Figure 1: complete method overview
# ---------------------------------------------------------------------------

figure1 <- function() {
  boxes <- do.call(rbind, list(
    box_df(0.35, 2.20, 4.55, 6.15, "CBIS-DDSM", "patient-disjoint\ntraining data", "#ECEFF4"),
    box_df(2.85, 4.85, 6.35, 7.75, "Global DDPM", "256 x 256 anatomy\n50k steps", "#DCE8F5"),
    box_df(2.85, 4.85, 3.05, 4.45, "Local DDPM", "80 x 80 lesion\n30k steps", "#F5E4D7"),
    box_df(5.55, 7.45, 6.35, 7.75, "Background", "normal anatomy\nx_t^G", "#DCE8F5"),
    box_df(5.55, 7.45, 3.90, 5.30, "Local lesion", "calcification prior\nx_t^L", "#F5E4D7"),
    box_df(5.55, 7.45, 1.45, 2.85, "Spatial masks", "core + support\n+ insertion site", "#EDF0F3"),
    box_df(8.20, 10.55, 5.75, 7.55, "Synchronized\nreverse step", "Global and Local\npredict x0 at the same t", "#E8E2F2", title_size = 2.05),
    box_df(8.20, 10.55, 2.45, 4.75, "ASCR", "sparse HF + count\ncalibrated x0 + contrast\nboundary/background lock", "#E7DFF0"),
    box_df(11.30, 13.35, 4.15, 6.15, "Synthetic\npositive", "image + lesion mask\n+ support mask", "#DDEEE5", title_size = 2.05),
    box_df(14.05, 15.90, 6.25, 7.75, "Training\nmixture", "real positives/negatives\n+ synthetic positives", "#ECEFF4", title_size = 2.00),
    box_df(14.05, 15.90, 3.50, 5.00, "Patch\ndetector", "shared detector\nacross all methods", "#E8EAED", title_size = 2.00),
    box_df(16.45, 18.15, 4.45, 6.65, "Frozen\nevaluation", "CBIS + INbreast\n+ VinDr-Mammo\nFROC / CPM", "#F1E0E0", title_size = 1.95)
  ))
  arrows <- do.call(rbind, list(
    arrow_df(2.20, 5.55, 2.85, 7.05),
    arrow_df(2.20, 5.20, 2.85, 3.75),
    arrow_df(4.85, 7.05, 5.55, 7.05, TRUE),
    arrow_df(4.85, 3.75, 5.55, 4.60, TRUE),
    arrow_df(7.45, 7.05, 8.20, 6.90),
    arrow_df(7.45, 4.60, 8.20, 6.25),
    arrow_df(7.45, 2.15, 8.20, 3.10),
    arrow_df(9.38, 5.75, 9.38, 4.75),
    arrow_df(10.55, 3.55, 11.30, 5.10),
    arrow_df(13.35, 5.10, 14.05, 4.25),
    arrow_df(14.98, 6.25, 14.98, 5.00),
    arrow_df(15.90, 4.25, 16.45, 5.40)
  ))
  annotations <- data.frame(
    x = c(0.20, 5.25, 11.05, 9.40),
    y = c(8.65, 8.65, 8.65, 1.20),
    label = c(
      "a  Dual-scale prior training",
      "b  ASCR synthesis",
      "c  Task-matched detection",
      "Only training cohorts affect models or thresholds"
    ),
    size = c(2.75, 2.75, 2.75, 1.85),
    fontface = c("bold", "bold", "bold", "plain"),
    colour = c("#111111", "#111111", "#111111", "#4B5563"),
    hjust = c(0, 0, 0, 0.5),
    vjust = c(0.5, 0.5, 0.5, 0.5)
  )
  p <- draw_schematic(boxes, arrows, c(0, 18.4), c(0.8, 9.05), annotations)
  save_pub_r(p, "figure1_method_overview_R", 183, 96)
}

# ---------------------------------------------------------------------------
# Figure 2: ASCR rectification mechanism
# ---------------------------------------------------------------------------

figure2 <- function() {
  boxes <- do.call(rbind, list(
    box_df(0.40, 1.75, 5.85, 7.15, "x_T^G", "noised\nbackground", "#E8EEF6"),
    box_df(2.35, 3.90, 5.85, 7.15, "x_t^G", "Global state\nat timestep t", "#DCE8F5"),
    box_df(4.65, 6.45, 6.65, 7.95, "Global prediction", "x-hat_0^G\nanatomy", "#DCE8F5"),
    box_df(4.65, 6.45, 4.55, 5.85, "Local prediction", "x-hat_0^L\nlesion texture", "#F5E4D7"),
    box_df(7.35, 9.90, 5.30, 7.25, "Constraint energy E", "HF/count + calibrated x0\nDC/contrast + boundary", "#E7DFF0"),
    box_df(10.80, 13.20, 5.30, 7.25, "Normalized update", "masked gradient\nrobust scale + eta=0.20", "#ECE7F4"),
    box_df(14.10, 16.15, 5.30, 7.25, "Posterior step", "write rectified crop\ninto x_(t-1)^G", "#DDEEE5"),
    box_df(0.55, 4.85, 0.70, 3.35, "Spatial constraint map", "core: lesion signal\nboundary: blend + guard\noutside support: anatomy fixed", "#ECEFF4"),
    box_df(6.00, 8.50, 1.70, 3.25, "Sparse signal", "top-k high frequency\n+ component count", "#F5E4D7"),
    box_df(9.05, 11.55, 1.70, 3.25, "Intensity realism", "calibrated x0 + DC\ncontrast target 0.28", "#F3E6D8"),
    box_df(12.10, 14.60, 1.70, 3.25, "Boundary blend", "2-pixel guard\nblend weight 0.50", "#E8E2F2"),
    box_df(15.15, 17.65, 1.70, 3.25, "Trajectory lock", "2-pixel exterior\nlock weight 0.25", "#DDEEE5")
  ))
  arrows <- do.call(rbind, list(
    arrow_df(1.75, 6.50, 2.35, 6.50),
    arrow_df(3.90, 6.70, 4.65, 7.30),
    arrow_df(3.90, 6.30, 4.65, 5.20),
    arrow_df(6.45, 7.30, 7.35, 6.70),
    arrow_df(6.45, 5.20, 7.35, 5.85),
    arrow_df(9.90, 6.28, 10.80, 6.28),
    arrow_df(13.20, 6.28, 14.10, 6.28),
    arrow_df(16.15, 6.28, 17.25, 6.28, TRUE),
    arrow_df(17.25, 6.28, 17.25, 8.15, TRUE),
    arrow_df(17.25, 8.15, 3.15, 8.15, TRUE),
    arrow_df(3.15, 8.15, 3.15, 7.15, TRUE)
  ))
  annotations <- data.frame(
    x = c(0.20, 0.20, 6.00, 11.80, 17.15),
    y = c(8.85, 3.95, 3.95, 0.72, 7.62),
    label = c(
      "a  One synchronized reverse step",
      "b  Where updates are allowed",
      "c  What the rectification energy enforces",
      "x-tilde_0^G = x-hat_0^G - eta M grad(E) / Q_0.75(|grad(E)|)",
      "repeat t -> t-1"
    ),
    size = c(2.75, 2.75, 2.75, 2.05, 1.75),
    fontface = c("bold", "bold", "bold", "plain", "plain"),
    colour = c("#111111", "#111111", "#111111", "#7A3E8E", "#4B5563"),
    hjust = c(0, 0, 0, 0.5, 1),
    vjust = c(0.5, 0.5, 0.5, 0.5, 0.5)
  )
  p <- draw_schematic(boxes, arrows, c(0, 18.2), c(0.35, 9.2), annotations)
  save_pub_r(p, "figure2_ascr_rectification_principle_R", 183, 100)
}

# ---------------------------------------------------------------------------
# Figure 3: fixed qualitative comparison
# ---------------------------------------------------------------------------

read_gray <- function(path) {
  if (!file.exists(path)) stop("Missing qualitative image: ", path)
  image <- png::readPNG(path)
  if (length(dim(image)) == 3L) {
    channels <- min(dim(image)[3], 3L)
    image <- apply(image[, , seq_len(channels), drop = FALSE], c(1, 2), mean)
  }
  pmin(pmax(image, 0), 1)
}

crop_gray <- function(image, top, left, size) {
  r1 <- max(1L, as.integer(top) + 1L)
  c1 <- max(1L, as.integer(left) + 1L)
  r2 <- min(nrow(image), r1 + as.integer(size) - 1L)
  c2 <- min(ncol(image), c1 + as.integer(size) - 1L)
  image[r1:r2, c1:c2, drop = FALSE]
}

as_gray_raster <- function(image) {
  colours <- grDevices::gray(as.vector(image))
  as.raster(matrix(colours, nrow = nrow(image), ncol = ncol(image)))
}

image_panel <- function(
  image, title = NULL, caption = NULL, rectangle = NULL
) {
  p <- ggplot() +
    annotation_raster(as_gray_raster(image), 0, 1, 0, 1) +
    coord_fixed(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    theme_void(base_family = "sans") +
    theme(
      plot.title = element_text(
        size = 5.2, face = "bold", hjust = 0.5, lineheight = 0.92,
        margin = margin(b = 2)
      ),
      plot.caption = element_text(
        size = 4.7, hjust = 0.5, colour = "#4B5563",
        margin = margin(t = 2)
      ),
      plot.margin = margin(1, 1, 1, 1),
      plot.background = element_rect(fill = "white", colour = NA)
    ) +
    labs(title = title, caption = caption)
  if (!is.null(rectangle)) {
    p <- p + geom_rect(
      aes(
        xmin = rectangle$xmin, xmax = rectangle$xmax,
        ymin = rectangle$ymin, ymax = rectangle$ymax
      ),
      fill = NA, colour = "#D13F4B", size = 0.48
    )
  }
  p
}

figure3 <- function() {
  manifests <- c(
    simple_insert = file.path(
      data_root, "synthetic/simple_insert_n128/manifest.csv"
    ),
    poisson_blending = file.path(
      data_root, "synthetic/poisson_blending_n128_v1/manifest.csv"
    ),
    copy_paste_v2 = file.path(
      data_root, "synthetic/copy_paste_n128_v2/manifest.csv"
    ),
    ddpm_inpainting = file.path(
      data_root, "synthetic/ddpm_inpainting_n128_v1/manifest.csv"
    ),
    lefusion_15k = file.path(
      data_root,
      "sota-cbis-v1/lefusion/locked_outputs/step15000/packaged/manifest.csv"
    ),
    repaired_ascr = file.path(
      data_root,
      "ascr-rectification-diagnosis-v1/generation/rect_step_020/manifest.csv"
    )
  )
  frames <- lapply(manifests, read_csv)
  common <- Reduce(intersect, lapply(frames, function(x) x$sample_id))
  selected <- c("sample_00000", "sample_00008", "sample_00059")
  if (!all(selected %in% common)) {
    stop("Qualitative pre-indexed cases are not shared by all locked methods.")
  }

  real_manifest <- read_csv(
    file.path(
      data_root,
      "patches-local-80-filtered-v1/patch_manifest_clinical.csv"
    )
  )
  real_manifest <- real_manifest[real_manifest$split == "val", ]
  columns <- c(
    "Context", "Background", "Simple insert", "Poisson",
    "Copy–Paste", "DDPM\ninpaint.", "LeFusion", "ASCR",
    "Type-matched\nreal ref."
  )
  plots <- list()
  selected_rows <- list()

  for (r in seq_along(selected)) {
    sid <- selected[r]
    base <- frames$repaired_ascr[
      frames$repaired_ascr$sample_id == sid, , drop = FALSE
    ]
    top <- as.integer(base$top)
    left <- as.integer(base$left)
    size <- as.integer(base$patch_size)
    type_short <- c("Amorphous", "Pleomorphic", "Fine-linear")[r]
    case_label <- paste0(type_short, " · D", base$breast_density)
    full <- read_gray(base$image_path)
    rect <- list(
      xmin = left / ncol(full),
      xmax = (left + size) / ncol(full),
      ymin = 1 - (top + size) / nrow(full),
      ymax = 1 - top / nrow(full)
    )
    plots[[length(plots) + 1L]] <- image_panel(
      full,
      title = if (r == 1L) columns[1] else NULL,
      caption = case_label,
      rectangle = rect
    )

    background <- crop_gray(
      read_gray(base$background_path), top, left, size
    )
    plots[[length(plots) + 1L]] <- image_panel(
      background, title = if (r == 1L) columns[2] else NULL
    )

    for (method in c(
      "simple_insert", "poisson_blending", "copy_paste_v2",
      "ddpm_inpainting", "lefusion_15k", "repaired_ascr"
    )) {
      z <- frames[[method]][
        frames[[method]]$sample_id == sid, , drop = FALSE
      ]
      crop <- crop_gray(read_gray(z$image_path), top, left, size)
      column_index <- match(
        method,
        c(
          "simple_insert", "poisson_blending", "copy_paste_v2",
          "ddpm_inpainting", "lefusion_15k", "repaired_ascr"
        )
      ) + 2L
      plots[[length(plots) + 1L]] <- image_panel(
        crop, title = if (r == 1L) columns[column_index] else NULL
      )
    }

    candidates <- real_manifest[
      real_manifest$calc_type == base$calc_type &
        real_manifest$breast_density == base$breast_density,
    ]
    if (!nrow(candidates)) {
      candidates <- real_manifest[
        real_manifest$calc_type == base$calc_type,
      ]
    }
    if (!nrow(candidates)) {
      candidates <- real_manifest
    }
    candidates <- candidates[order(candidates$patch_id), ]
    real_row <- candidates[1, , drop = FALSE]
    plots[[length(plots) + 1L]] <- image_panel(
      read_gray(real_row$image_path),
      title = if (r == 1L) columns[9] else NULL
    )

    selected_rows[[r]] <- data.frame(
      sample_id = sid,
      calc_type = base$calc_type,
      calc_distribution = base$calc_distribution,
      breast_density = base$breast_density,
      top = top, left = left, patch_size = size,
      real_reference_patch_id = real_row$patch_id,
      real_reference_rule = paste(
        "Lexicographically first validation patch matched by",
        "calcification type and breast density"
      ),
      stringsAsFactors = FALSE
    )
  }

  source <- do.call(rbind, selected_rows)
  write_public_csv(
    source, file.path(source_dir, "figure2_selected_cases.csv"),
    row.names = FALSE
  )
  combined <- wrap_plots(plots, ncol = 9) +
    plot_annotation(
      title = "Fixed metadata-selected cases use identical background and crop geometry",
      subtitle = paste(
        "Three pre-indexed locked clustered pairs span morphology and density;",
        "real references are type-matched but not spatially paired"
      ),
      caption = paste(
        "Red boxes mark the 80 x 80 insertion crop.",
        "All method crops use the same display window."
      ),
      theme = theme(
        plot.title = element_text(size = 8.3, face = "bold"),
        plot.subtitle = element_text(size = 6.6, colour = "#4B5563"),
        plot.caption = element_text(size = 5.8, colour = "#4B5563")
      )
    )
  save_pub_r(combined, "figure2_qualitative_comparison_R", 183, 86)
}

mask_outline_df <- function(mask, threshold = 0.5) {
  binary <- mask > threshold
  if (!any(binary)) {
    return(data.frame(x = numeric(), y = numeric()))
  }
  padded <- matrix(
    FALSE, nrow = nrow(binary) + 2L, ncol = ncol(binary) + 2L
  )
  padded[2:(nrow(binary) + 1L), 2:(ncol(binary) + 1L)] <- binary
  edge <- binary & (
    !padded[1:nrow(binary), 2:(ncol(binary) + 1L)] |
      !padded[3:(nrow(binary) + 2L), 2:(ncol(binary) + 1L)] |
      !padded[2:(nrow(binary) + 1L), 1:ncol(binary)] |
      !padded[2:(nrow(binary) + 1L), 3:(ncol(binary) + 2L)]
  )
  index <- which(edge, arr.ind = TRUE)
  data.frame(
    x = (index[, 2] - 0.5) / ncol(binary),
    y = 1 - (index[, 1] - 0.5) / nrow(binary)
  )
}

add_mask_outline <- function(plot, mask, size = 0.18) {
  outline <- mask_outline_df(mask)
  if (!nrow(outline)) return(plot)
  plot + geom_point(
    data = outline, aes(x = x, y = y),
    inherit.aes = FALSE, shape = 16, size = size,
    colour = "#D13F4B"
  )
}

mask_bbox_df <- function(mask, padding = 1L) {
  binary <- mask > 0.5
  index <- which(binary, arr.ind = TRUE)
  if (!nrow(index)) return(NULL)
  r1 <- max(1L, min(index[, 1]) - padding)
  r2 <- min(nrow(binary), max(index[, 1]) + padding)
  c1 <- max(1L, min(index[, 2]) - padding)
  c2 <- min(ncol(binary), max(index[, 2]) + padding)
  data.frame(
    xmin = (c1 - 1) / ncol(binary),
    xmax = c2 / ncol(binary),
    ymin = 1 - r2 / nrow(binary),
    ymax = 1 - (r1 - 1) / nrow(binary)
  )
}

add_mask_bbox <- function(plot, mask, colour = "#00A6C7") {
  box <- mask_bbox_df(mask)
  if (is.null(box)) return(plot)
  plot + geom_rect(
    data = box,
    aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
    inherit.aes = FALSE, fill = NA, colour = colour, size = 0.32
  )
}

as_difference_raster <- function(image, limit = 0.25) {
  scaled <- pmin(pmax(image / limit, 0), 1)
  palette <- grDevices::colorRampPalette(
    c("#07111F", "#245B8A", "#26A6A1", "#F4D35E")
  )(256)
  index <- pmax(1L, pmin(256L, as.integer(round(scaled * 255)) + 1L))
  as.raster(matrix(palette[index], nrow = nrow(image), ncol = ncol(image)))
}

difference_panel <- function(
  difference, mask = NULL, limit = 0.25, caption = NULL
) {
  p <- ggplot() +
    annotation_raster(as_difference_raster(difference, limit), 0, 1, 0, 1) +
    coord_fixed(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    theme_void(base_family = "sans") +
    theme(
      plot.caption = element_text(
        size = 3.8, hjust = 0.5, colour = "#4B5563",
        margin = margin(t = 1)
      ),
      plot.margin = margin(0.5, 0.5, 0.5, 0.5),
      plot.background = element_rect(fill = "white", colour = NA)
    ) +
    labs(caption = caption)
  if (!is.null(mask)) p <- add_mask_bbox(p, mask)
  p
}

centered_crop_geometry <- function(mask, size = 48L) {
  index <- which(mask > 0.5, arr.ind = TRUE)
  if (!nrow(index)) {
    center_row <- ceiling(nrow(mask) / 2)
    center_col <- ceiling(ncol(mask) / 2)
  } else {
    center_row <- round(mean(range(index[, 1])))
    center_col <- round(mean(range(index[, 2])))
  }
  top <- min(max(0L, center_row - floor(size / 2) - 1L), nrow(mask) - size)
  left <- min(max(0L, center_col - floor(size / 2) - 1L), ncol(mask) - size)
  list(top = top, left = left, size = size)
}

comparison_image_cell <- function(
  image, background, mask, title = NULL, case_label = NULL,
  difference_limit = 0.25, reference = FALSE
) {
  geometry <- centered_crop_geometry(mask, 48L)
  rectangle <- list(
    xmin = geometry$left / ncol(image),
    xmax = (geometry$left + geometry$size) / ncol(image),
    ymin = 1 - (geometry$top + geometry$size) / nrow(image),
    ymax = 1 - geometry$top / nrow(image)
  )
  full <- image_panel(
    image, title = title, caption = case_label,
    rectangle = rectangle
  )
  zoom_image <- crop_gray(
    image, geometry$top, geometry$left, geometry$size
  )
  zoom_mask <- crop_gray(
    mask, geometry$top, geometry$left, geometry$size
  )
  zoom <- add_mask_bbox(
    image_panel(zoom_image), zoom_mask
  ) + theme(plot.margin = margin(0.5, 0.5, 0.5, 0.5))
  centered_zoom <- plot_spacer() + zoom + plot_spacer() +
    plot_layout(ncol = 3, widths = c(0.25, 0.5, 0.25))
  full / centered_zoom +
    plot_layout(heights = c(1, 0.55))
}

image_with_zoom <- function(
  image, mask, top, left, size, title = NULL, caption = NULL
) {
  full <- add_mask_outline(
    image_panel(image, title = title, caption = caption),
    mask, size = 0.13
  )
  zoom <- add_mask_outline(
    image_panel(crop_gray(image, top, left, size)),
    crop_gray(mask, top, left, size), size = 0.32
  ) +
    theme(
      plot.background = element_rect(
        fill = "white", colour = "white", size = 1.0
      )
    )
  full + inset_element(
    zoom, left = 0.57, bottom = 0.03, right = 0.98, top = 0.44,
    align_to = "panel"
  )
}

figure2_main_qualitative <- function() {
  manifests <- c(
    simple_insert = file.path(
      data_root, "synthetic/simple_insert_n128/manifest.csv"
    ),
    copy_paste_v2 = file.path(
      data_root, "synthetic/copy_paste_n128_v2/manifest.csv"
    ),
    poisson_blending = file.path(
      data_root, "synthetic/poisson_blending_n128_v1/manifest.csv"
    ),
    ddpm_inpainting = file.path(
      data_root, "synthetic/ddpm_inpainting_n128_v1/manifest.csv"
    ),
    spade = file.path(
      data_root, "synthetic/spade_n128_v1/manifest.csv"
    ),
    gcdm_5k = file.path(
      data_root,
      "sota-cbis-v1/gcdm/locked_outputs/step5000/packaged/manifest.csv"
    ),
    lefusion_15k = file.path(
      data_root,
      "sota-cbis-v1/lefusion/locked_outputs/step15000/packaged/manifest.csv"
    ),
    repaired_ascr = file.path(
      data_root,
      "ascr-rectification-diagnosis-v1/generation/rect_step_020/manifest.csv"
    )
  )
  frames <- lapply(manifests, read_csv)
  common <- Reduce(intersect, lapply(frames, function(x) x$sample_id))
  selected <- c("sample_00034", "sample_00009", "sample_00065")
  if (!all(selected %in% common)) {
    stop("Main qualitative cases must be shared by all eight synthesis methods.")
  }

  real_manifest <- read_csv(
    file.path(
      data_root,
      "patches-local-80-filtered-v1/patch_manifest_clinical.csv"
    )
  )
  real_manifest <- real_manifest[real_manifest$split == "val", ]
  traditional_methods <- c(
    "background", "real_reference", "simple_insert",
    "copy_paste_v2", "poisson_blending", "ddpm_inpainting"
  )
  generative_methods <- c(
    "background", "real_reference", "spade",
    "gcdm_5k", "lefusion_15k", "repaired_ascr"
  )
  display_labels <- c(
    background = "Input\nbackground",
    real_reference = "Real lesion\nreference",
    simple_insert = "Simple\ninsertion",
    copy_paste_v2 = "Copy–Paste",
    poisson_blending = "Poisson\nblending",
    ddpm_inpainting = "DDPM\ninpainting",
    spade = "SPADE",
    gcdm_5k = "GCDM 5k",
    lefusion_15k = "LeFusion 15k",
    repaired_ascr = "ASCR"
  )
  traditional_plots <- list()
  generative_plots <- list()
  selected_rows <- list()
  metric_rows <- list()

  for (index in seq_along(selected)) {
    sample_id <- selected[index]
    base <- frames$repaired_ascr[
      frames$repaired_ascr$sample_id == sample_id, , drop = FALSE
    ]
    top <- as.integer(base$top)
    left <- as.integer(base$left)
    size <- as.integer(base$patch_size)
    morphology_label <- c(
      AMORPHOUS = "Amorphous",
      PLEOMORPHIC = "Pleomorphic",
      FINE_LINEAR_BRANCHING = "Fine-linear"
    )
    case_label <- paste0(
      unname(morphology_label[base$calc_type]),
      " · ", tools::toTitleCase(tolower(base$calc_distribution)),
      " · D", base$breast_density
    )
    background <- read_gray(base$background_path)
    shared_mask <- read_gray(base$mask_path)
    mask_area <- sum(shared_mask > 0.5)
    insertion_crop <- crop_gray(background, top, left, size)
    background_sd <- sd(as.vector(insertion_crop))

    candidates <- real_manifest[
      real_manifest$calc_type == base$calc_type &
        real_manifest$breast_density == base$breast_density,
    ]
    if (!nrow(candidates)) {
      candidates <- real_manifest[real_manifest$calc_type == base$calc_type, ]
    }
    if (!nrow(candidates)) candidates <- real_manifest
    candidates <- candidates[order(candidates$patch_id), ]
    real_row <- candidates[1, , drop = FALSE]

    make_panel <- function(method, show_case_label = FALSE) {
      title <- if (index == 1L) unname(display_labels[[method]]) else NULL
      caption <- if (show_case_label) case_label else NULL
      if (method == "real_reference") {
        reference_image <- read_gray(real_row$image_path)
        reference_mask <- read_gray(real_row$mask_path)
        return(comparison_image_cell(
          reference_image, reference_image, reference_mask,
          title = title, case_label = caption, reference = TRUE
        ))
      }
      if (method == "background") {
        return(comparison_image_cell(
          background, background, shared_mask,
          title = title, case_label = caption
        ))
      }
      row <- frames[[method]][
        frames[[method]]$sample_id == sample_id, , drop = FALSE
      ]
      generated <- read_gray(row$image_path)
      difference <- abs(generated - background)
      inside <- shared_mask > 0.5
      metric_rows[[paste(index, method)]] <<- data.frame(
        sample_id = sample_id,
        method = method,
        outside_mask_mae = mean(difference[!inside]),
        lesion_delta_p95 = as.numeric(
          quantile(difference[inside], 0.95)
        ),
        full_image_mean_shift = mean(generated) - mean(background),
        stringsAsFactors = FALSE
      )
      comparison_image_cell(
        generated, background, shared_mask,
        title = title, case_label = caption
      )
    }

    for (method in traditional_methods) {
      traditional_plots[[length(traditional_plots) + 1L]] <- make_panel(
        method, show_case_label = method == "background"
      )
    }
    for (method in generative_methods) {
      generative_plots[[length(generative_plots) + 1L]] <- make_panel(
        method, show_case_label = method == "background"
      )
    }

    selected_rows[[index]] <- data.frame(
      sample_id = sample_id,
      calc_type = base$calc_type,
      calc_distribution = base$calc_distribution,
      breast_density = base$breast_density,
      top = top, left = left, patch_size = size,
      mask_area = mask_area,
      background_sd = background_sd,
      representative_rank_within_stratum = 1L,
      selection_rule = paste(
        "Closest-to-median case within the morphology-density stratum",
        "using mask area, background SD, ASCR lesion delta p95 and",
        "ASCR outside-mask MAE"
      ),
      real_reference_patch_id = real_row$patch_id,
      compared_methods = paste(
        c(
          "simple_insert", "copy_paste_v2", "poisson_blending",
          "ddpm_inpainting", "spade", "gcdm_5k", "lefusion_15k", "ascr"
        ),
        collapse = ";"
      ),
      real_reference_rule = paste(
        "Lexicographically first validation patch matched by",
        "calcification type and breast density"
      ),
      stringsAsFactors = FALSE
    )
  }

  write_public_csv(
    do.call(rbind, selected_rows),
    file.path(source_dir, "figure2_selected_cases.csv"),
    row.names = FALSE
  )
  write_public_csv(
    do.call(rbind, metric_rows),
    file.path(source_dir, "figure2_case_method_metrics.csv"),
    row.names = FALSE
  )
  group_header <- function(label) {
    ggplot() +
      annotate(
        "text", x = 0, y = 0.5, label = label,
        hjust = 0, size = 3.0, fontface = "bold"
      ) +
      xlim(0, 1) + ylim(0, 1) + theme_void()
  }
  traditional <- wrap_plots(traditional_plots, ncol = 6)
  generative <- wrap_plots(generative_plots, ncol = 6)
  combined <- (
    group_header("a  Traditional and base synthesis methods") /
      traditional /
      group_header("b  Generative-model methods") /
      generative
  ) +
    plot_layout(heights = c(0.07, 1, 0.07, 1)) +
    plot_annotation(
      title = "Qualitative comparison on identical locked backgrounds and lesion masks",
      subtitle = paste(
        "Deterministic median-representative cases from three morphology-density",
        "strata; lower panels show 48 x 48 grayscale zooms"
      ),
      caption = paste(
        "Red frames define 48 x 48 zooms; cyan boxes mark lesion-mask bounds.",
        "All grayscale panels retain the original intensity scale without",
        "per-method normalization.\nReal references are type- and",
        "density-matched but not spatially paired."
      ),
      theme = theme(
        plot.title = element_text(size = 8.3, face = "bold"),
        plot.subtitle = element_text(size = 6.6, colour = "#4B5563"),
        plot.caption = element_text(size = 5.8, colour = "#4B5563")
      )
    )
  save_pub_r(combined, "figure2_qualitative_comparison_R", 183, 182)
}

# ---------------------------------------------------------------------------
# Figure 4: generation quality
# ---------------------------------------------------------------------------

quality_panel <- function(
  frame, metric, title, xlab, real_mean = NULL, real_sd = NULL,
  include_global_only = TRUE
) {
  x <- frame
  if (!include_global_only) {
    x <- x[x$method != "global_only_repaint", ]
  }
  order_methods <- c(
    "global_only_repaint", "single_local_repaint", "local_posthoc",
    "global_local_no_grad", "repaired_ascr"
  )
  x$method <- factor(x$method, levels = order_methods)
  x$method_label <- factor(
    unname(method_labels[as.character(x$method)]),
    levels = rev(unname(method_labels[order_methods[order_methods %in% x$method]]))
  )
  x$highlight <- ifelse(x$method == "repaired_ascr", "repaired", "other")

  p <- ggplot(x, aes(x = method_label, y = .data[[metric]], fill = highlight))
  if (!is.null(real_mean) && !is.null(real_sd)) {
    p <- p +
      annotate(
        "rect", xmin = -Inf, xmax = Inf,
        ymin = real_mean - real_sd, ymax = real_mean + real_sd,
        fill = "#BFC5CC", alpha = 0.20
      ) +
      geom_hline(
        yintercept = real_mean, colour = "#6B7280", linetype = "22", size = 0.42
      )
  }
  p +
    geom_boxplot(
      width = 0.62, outlier.size = 0.55, outlier.alpha = 0.35,
      size = 0.38
    ) +
    coord_flip() +
    scale_fill_manual(
      values = c(other = "#A7AFB9", repaired = "#C83E4D"), guide = "none"
    ) +
    labs(title = title, x = NULL, y = xlab) +
    theme_pub(6.7) +
    theme(axis.text.y = element_text(size = 6.1))
}

figure4 <- function() {
  mechanism_rows <- read_csv(
    file.path(
      data_root, "ascr-mechanism-ablation-v1/audit/three_axis_rows.csv"
    )
  )
  mechanism_rows$method <- normalize_method(mechanism_rows$group)
  mechanism_rows$method[
    mechanism_rows$group == "ascr"
  ] <- "original_ascr"
  mechanism_rows <- mechanism_rows[
    mechanism_rows$method %in% c(
      "global_only_repaint", "single_local_repaint",
      "local_posthoc", "global_local_no_grad"
    ),
  ]

  repaired_rows <- read_csv(
    file.path(
      data_root,
      "ascr-rectification-diagnosis-v1/audit/three_axis_rows.csv"
    )
  )
  repaired_rows <- repaired_rows[
    repaired_rows$group == "rect_step_020",
  ]
  repaired_rows$method <- "repaired_ascr"
  common_columns <- intersect(names(mechanism_rows), names(repaired_rows))
  rows <- rbind(
    mechanism_rows[, common_columns],
    repaired_rows[, common_columns]
  )

  real <- read_csv(
    file.path(
      data_root,
      "ascr-mechanism-ablation-v1/audit/real_lesion_reference_rows.csv"
    )
  )
  write_public_csv(
    rows, file.path(source_dir, "figure3_generation_quality_rows.csv"),
    row.names = FALSE
  )

  p1 <- quality_panel(
    rows, "support_background_mae",
    "Background preservation", "Support-background MAE"
  )
  p2 <- quality_panel(
    rows, "support_background_ssim",
    "Structural preservation", "Support-background SSIM"
  )
  p3 <- quality_panel(
    rows, "lesion_highpass_p95",
    "High-frequency realism", "Lesion high-pass p95",
    mean(real$lesion_highpass_p95), sd(real$lesion_highpass_p95),
    include_global_only = FALSE
  )
  p4 <- quality_panel(
    rows, "calc_area_p50",
    "Component-scale realism", "Median component area (pixels)",
    mean(real$calc_area_p50), sd(real$calc_area_p50),
    include_global_only = FALSE
  )
  combined <- (p1 + p2) / (p3 + p4) +
    plot_annotation(
      title = "Generation quality on 66 locked CBIS pairs",
      subtitle = paste(
        "Boxes show median and IQR; whiskers use 1.5 x IQR.",
        "Gray bands in c-d show real-training mean +/- 1 s.d."
      ),
      caption = paste(
        "Global-only is excluded from lesion-realism panels because it produced",
        "almost no calcification components."
      ),
      tag_levels = "a",
      theme = theme(
        plot.title = element_text(size = 8.2, face = "bold"),
        plot.subtitle = element_text(size = 6.5, colour = "#4B5563"),
        plot.caption = element_text(size = 5.8, colour = "#4B5563")
      )
    )
  save_pub_r(combined, "figure3_generation_quality_R", 183, 126)
}

# ---------------------------------------------------------------------------
# Figure 5: frozen CBIS lesion-level FROC
# ---------------------------------------------------------------------------

figure5 <- function() {
  raw <- load_frozen_rows()

  summarise_curves <- function(curves) {
    means <- aggregate(sensitivity ~ method + fp_target, curves, mean)
    sds <- aggregate(sensitivity ~ method + fp_target, curves, sd)
    counts <- aggregate(sensitivity ~ method + fp_target, curves, length)
    names(means)[3] <- "mean_sensitivity"
    names(sds)[3] <- "sd_sensitivity"
    names(counts)[3] <- "n_seeds"
    out <- Reduce(
      function(left, right) merge(
        left, right, by = c("method", "fp_target")
      ),
      list(means, sds, counts)
    )
    half <- qt(0.975, out$n_seeds - 1L) *
      out$sd_sensitivity / sqrt(out$n_seeds)
    out$ci95_low <- pmax(0, out$mean_sensitivity - half)
    out$ci95_high <- pmin(1, out$mean_sensitivity + half)
    out
  }

  main_methods <- c(
    "real_only", "gcdm_5k", "lefusion_15k", "repaired_ascr"
  )
  main_labels <- c(
    real_only = "Real-only",
    gcdm_5k = "GCDM 5k",
    lefusion_15k = "LeFusion 15k",
    repaired_ascr = "ASCR (\u03b7 = 0.20)"
  )
  main_colors <- method_colors[main_methods]
  main_linetypes <- c(
    real_only = "22",
    gcdm_5k = "42",
    lefusion_15k = "31",
    repaired_ascr = "solid"
  )
  main_raw <- raw[raw$method %in% main_methods, c(
    "method", "seed", "fp_target", "sensitivity"
  )]
  main_summary <- summarise_curves(main_raw)
  main_summary$method_label <- unname(main_labels[main_summary$method])
  main_summary$method <- factor(
    main_summary$method, levels = main_methods
  )
  main_raw$method_label <- unname(main_labels[main_raw$method])
  write_public_csv(
    main_raw,
    file.path(source_dir, "figure5_froc_seed_operating_points.csv"),
    row.names = FALSE
  )
  write_public_csv(
    main_summary, file.path(source_dir, "figure5_froc_curves.csv"),
    row.names = FALSE
  )

  ascr_band <- main_summary[
    main_summary$method == "repaired_ascr", , drop = FALSE
  ]
  p_main <- ggplot(
    main_summary,
    aes(
      x = fp_target, y = mean_sensitivity,
      colour = method, linetype = method, group = method
    )
  ) +
    geom_ribbon(
      data = ascr_band,
      aes(
        ymin = ci95_low, ymax = ci95_high,
        x = fp_target, group = method
      ),
      inherit.aes = FALSE,
      fill = unname(main_colors["repaired_ascr"]),
      alpha = 0.16, colour = NA
    ) +
    geom_line(
      aes(size = method == "repaired_ascr")
    ) +
    geom_point(size = 1.65, stroke = 0) +
    scale_size_manual(values = c(`FALSE` = 0.68, `TRUE` = 1.02), guide = "none") +
    scale_x_continuous(
      limits = c(0, 5),
      breaks = c(0, 0.25, 0.5, 1, 2, 4, 5),
      labels = c("0", "0.25", "0.5", "1", "2", "4", "5"),
      expand = expansion(mult = c(0, 0))
    ) +
    scale_y_continuous(
      limits = c(0, 1),
      breaks = seq(0, 1, by = 0.2),
      labels = function(value) sprintf("%d", round(100 * value)),
      expand = expansion(mult = c(0, 0.015))
    ) +
    scale_colour_manual(
      values = main_colors,
      breaks = main_methods,
      labels = unname(main_labels[main_methods])
    ) +
    scale_linetype_manual(
      values = main_linetypes,
      breaks = main_methods,
      labels = unname(main_labels[main_methods])
    ) +
    labs(
      title = "Lesion-level FROC on the frozen CBIS-DDSM test set",
      subtitle = paste(
        "Mean sensitivity across five independent detector-training seeds;",
        "ASCR shading shows the seed-level 95% t interval"
      ),
      x = "False positives per evaluation patch",
      y = "Lesion-level sensitivity (%)",
      caption = paste(
        "Markers denote the five locked CPM operating points:",
        "0.25, 0.5, 1, 2 and 4 FP/evaluation patch."
      )
    ) +
    theme_pub(base_size = 8.0) +
    theme(
      legend.position = "bottom",
      legend.key.width = grid::unit(7.0, "mm"),
      legend.spacing.x = grid::unit(1.4, "mm"),
      panel.grid.major.y = element_line(
        size = 0.28, colour = "#E6E8EB"
      ),
      axis.text.x = element_text(size = 7.3)
    ) +
    guides(
      colour = guide_legend(nrow = 1, byrow = TRUE),
      linetype = guide_legend(nrow = 1, byrow = TRUE)
    )
  save_pub_r(p_main, "figure5_frozen_cbis_froc_R", 183, 112)

  full_methods <- c(
    "real_only", "real_only_positive_oversampling", "simple_insert",
    "copy_paste_v2", "poisson_blending", "ddpm_inpainting", "spade",
    "gcdm_5k", "lefusion_15k", "repaired_ascr"
  )
  full_raw <- raw[raw$method %in% full_methods, c(
    "method", "seed", "fp_target", "sensitivity"
  )]
  full_summary <- summarise_curves(full_raw)
  full_summary$method_label <- unname(
    method_labels[full_summary$method]
  )
  full_summary$method <- factor(
    full_summary$method, levels = full_methods
  )
  full_raw$method_label <- unname(method_labels[full_raw$method])
  write_public_csv(
    full_raw,
    file.path(source_dir, "figureS1_full_froc_seed_operating_points.csv"),
    row.names = FALSE
  )
  write_public_csv(
    full_summary,
    file.path(source_dir, "figureS1_full_froc_curves.csv"),
    row.names = FALSE
  )
  full_colors <- c(
    real_only = "#4D535B",
    real_only_positive_oversampling = "#9CA3AF",
    simple_insert = "#D4A72C",
    copy_paste_v2 = "#9C755F",
    poisson_blending = "#F28E2B",
    ddpm_inpainting = "#76B7B2",
    spade = "#59A14F",
    gcdm_5k = "#B07AA1",
    lefusion_15k = "#4E79A7",
    repaired_ascr = "#C83E4D"
  )
  full_linetypes <- rep(
    c("solid", "22", "42", "31", "13"), length.out = length(full_methods)
  )
  names(full_linetypes) <- full_methods
  p_full <- ggplot(
    full_summary,
    aes(
      x = fp_target, y = mean_sensitivity,
      colour = method, linetype = method, group = method
    )
  ) +
    geom_line(size = 0.62) +
    geom_point(size = 1.25, stroke = 0) +
    scale_x_continuous(
      limits = c(0, 5),
      breaks = c(0, 0.25, 0.5, 1, 2, 4, 5),
      labels = c("0", "0.25", "0.5", "1", "2", "4", "5"),
      expand = expansion(mult = c(0, 0))
    ) +
    scale_y_continuous(
      limits = c(0, 1),
      breaks = seq(0, 1, by = 0.2),
      labels = function(value) sprintf("%d", round(100 * value)),
      expand = expansion(mult = c(0, 0.015))
    ) +
    scale_colour_manual(
      values = full_colors,
      breaks = full_methods,
      labels = unname(method_labels[full_methods])
    ) +
    scale_linetype_manual(
      values = full_linetypes,
      breaks = full_methods,
      labels = unname(method_labels[full_methods])
    ) +
    labs(
      title = "Full augmentation comparison on frozen CBIS-DDSM",
      subtitle = "Mean lesion-level sensitivity across five detector-training seeds",
      x = "False positives per evaluation patch",
      y = "Lesion-level sensitivity (%)",
      caption = "Markers denote the five locked CPM operating points."
    ) +
    theme_pub(base_size = 7.6) +
    theme(
      legend.position = "bottom",
      legend.key.width = grid::unit(5.7, "mm"),
      legend.spacing.x = grid::unit(0.8, "mm"),
      panel.grid.major.y = element_line(
        size = 0.28, colour = "#E6E8EB"
      ),
      axis.text.x = element_text(size = 7.0)
    ) +
    guides(
      colour = guide_legend(nrow = 2, byrow = TRUE),
      linetype = guide_legend(nrow = 2, byrow = TRUE)
    )
  save_pub_r(p_full, "figureS1_full_frozen_cbis_froc_R", 183, 118)
}

# ---------------------------------------------------------------------------
# Figure 6: mechanism ablation and repair effect
# ---------------------------------------------------------------------------

figure6 <- function() {
  ablation <- read_csv(
    file.path(root, "docs/tables/current/ascr_repaired_mechanism_ablation.csv")
  )
  paired <- read_csv(
    file.path(root, "docs/tables/current/ascr_repaired_paired_comparisons.csv")
  )
  ablation$method <- normalize_method(ablation$method)
  ablation$method_label <- unname(method_labels[ablation$method])
  ablation$highlight <- ifelse(
    ablation$method == "repaired_ascr", "repaired",
    ifelse(ablation$method == "global_local_no_grad", "no_grad", "other")
  )
  paired$contrast_label <- c(
    "vs Single Local RePaint",
    "vs Local post-hoc",
    "vs dual-prior, no rectification",
    "vs ASCR (step size 0.40)"
  )[match(paired$contrast, c(
    "repaired_ascr_minus_single_local_repaint",
    "repaired_ascr_minus_local_posthoc",
    "repaired_ascr_minus_global_local_no_grad",
    "repaired_ascr_minus_original_ascr"
  ))]
  write_public_csv(
    ablation, file.path(source_dir, "figure6_ablation.csv"),
    row.names = FALSE
  )
  write_public_csv(
    paired, file.path(source_dir, "figure6_paired_contrasts.csv"),
    row.names = FALSE
  )

  p1 <- ggplot(
    ablation,
    aes(x = reorder(method_label, cpm_mean), y = cpm_mean, colour = highlight)
  ) +
    geom_pointrange(
      aes(ymin = cpm_mean - cpm_std, ymax = cpm_mean + cpm_std),
      size = 0.48, fatten = 2.1
    ) +
    coord_flip() +
    scale_colour_manual(
      values = c(
        other = "#9AA1AA",
        no_grad = unname(method_colors["global_local_no_grad"]),
        repaired = unname(method_colors["repaired_ascr"])
      ),
      guide = "none"
    ) +
    labs(
      title = "Locked ablation",
      subtitle = "5-seed mean ± s.d.",
      x = NULL, y = "Validation CPM"
    ) +
    theme_pub(6.7) +
    theme(axis.text.y = element_text(size = 6.1))

  p2 <- ggplot(
    paired,
    aes(x = reorder(contrast_label, mean_delta_cpm), y = mean_delta_cpm)
  ) +
    geom_hline(
      yintercept = 0, linetype = "22", colour = "#6B7280", size = 0.4
    ) +
    geom_pointrange(
      aes(ymin = ci95_low, ymax = ci95_high),
      colour = unname(method_colors["repaired_ascr"]),
      size = 0.52, fatten = 2.1
    ) +
    coord_flip() +
    labs(
      title = "ASCR\ncontrasts",
      subtitle = "Paired-seed 95% CI",
      x = NULL, y = "Delta CPM"
    ) +
    theme_pub(6.7) +
    theme(
      axis.text.y = element_text(size = 5.9),
      plot.title = element_text(size = 6.4, face = "bold", lineheight = 0.92),
      plot.subtitle = element_text(size = 5.7, colour = "#4B5563")
    )

  quality <- read_csv(
    file.path(root, "docs/tables/current/ascr_repaired_three_axis.csv")
  )
  q0 <- quality[quality$method == "global_local_no_grad", ]
  qr <- quality[quality$method == "repaired_ascr", ]
  cpm0 <- ablation$cpm_mean[ablation$method == "global_local_no_grad"]
  cpmr <- ablation$cpm_mean[ablation$method == "repaired_ascr"]
  relative <- data.frame(
    metric = c(
      "CPM increase", "Background MAE reduction",
      "Support-edge MAE reduction", "|HF shift| reduction"
    ),
    improvement = c(
      100 * (cpmr - cpm0) / cpm0,
      100 * (q0$support_background_mae - qr$support_background_mae) /
        q0$support_background_mae,
      100 * (
        q0$support_background_edge_mae - qr$support_background_edge_mae
      ) / q0$support_background_edge_mae,
      100 * (
        abs(q0$highpass_p95_standardized_shift) -
          abs(qr$highpass_p95_standardized_shift)
      ) / abs(q0$highpass_p95_standardized_shift)
    )
  )
  write_public_csv(
    relative, file.path(source_dir, "figure6_relative_improvements.csv"),
    row.names = FALSE
  )
  p3 <- ggplot(
    relative,
    aes(x = reorder(metric, improvement), y = improvement)
  ) +
    geom_col(
      width = 0.62, fill = unname(method_colors["repaired_ascr"])
    ) +
    geom_text(
      aes(
        label = sprintf("+%.1f%%", improvement),
        hjust = ifelse(improvement < 5, -0.12, 1.08),
        colour = ifelse(improvement < 5, "#111111", "#FFFFFF")
      ),
      size = 2.0
    ) +
    scale_colour_identity() +
    coord_flip() +
    expand_limits(y = max(relative$improvement) * 1.25) +
    labs(
      title = "ASCR vs\nno rectification",
      subtitle = "Relative improvement",
      x = NULL, y = "Improvement (%)"
    ) +
    theme_pub(6.7) +
    theme(
      axis.text.y = element_text(size = 5.9),
      plot.title = element_text(size = 6.4, face = "bold", lineheight = 0.92),
      plot.subtitle = element_text(size = 5.7, colour = "#4B5563")
    )

  combined <- p1 + p2 + p3 +
    plot_layout(widths = c(1.0, 1.15, 0.85)) +
    plot_annotation(tag_levels = "a") &
    theme(plot.tag.position = c(0.01, 0.99))
  save_pub_r(combined, "figure6_mechanism_ablation_R", 183, 88)
}

# ---------------------------------------------------------------------------
# Figure 7: external sensitivity-false-positive trade-off
# ---------------------------------------------------------------------------

figure7 <- function(external) {
  plot_data <- external
  plot_data$fp_audit_mean <-
    plot_data$mean_external_nonlesion_fp_across_targets
  plot_data$fp_audit_sd <- plot_data$mean_external_nonlesion_fp_sd
  order_methods <- c(
    "real_only", "lefusion_15k", "gcdm_5k",
    "no_gradient", "original_ascr", "repaired_ascr"
  )
  plot_data$dataset <- factor(
    plot_data$dataset, levels = c("INbreast", "VinDr-Mammo")
  )
  plot_data$method <- factor(plot_data$method, levels = order_methods)
  write_public_csv(
    plot_data, file.path(source_dir, "figure4_external_generalization.csv"),
    row.names = FALSE
  )

  preferred <- do.call(rbind, lapply(
    split(plot_data, plot_data$dataset),
    function(x) {
      xrange <- range(
        c(
          x$fp_audit_mean - x$fp_audit_sd,
          x$fp_audit_mean + x$fp_audit_sd
        )
      )
      yrange <- range(c(x$cpm_mean - x$cpm_sd, x$cpm_mean + x$cpm_sd))
      data.frame(
        dataset = unique(x$dataset),
        x = xrange[1] + 0.05 * diff(xrange),
        y = yrange[2] - 0.05 * diff(yrange),
        label = "preferred:\nhigher CPM, lower FP"
      )
    }
  ))

  p <- ggplot(
    plot_data,
    aes(x = fp_audit_mean, y = cpm_mean, colour = method, fill = method)
  ) +
    geom_segment(
      aes(
        x = fp_audit_mean - fp_audit_sd,
        xend = fp_audit_mean + fp_audit_sd,
        yend = cpm_mean
      ),
      size = 0.46
    ) +
    geom_errorbar(
      aes(ymin = cpm_mean - cpm_sd, ymax = cpm_mean + cpm_sd),
      width = 0.08, size = 0.46
    ) +
    geom_point(shape = 21, size = 2.8, stroke = 0.45, colour = "white") +
    geom_text(
      data = preferred,
      aes(x = x, y = y, label = label),
      inherit.aes = FALSE, hjust = 0, vjust = 1,
      size = 2.1, colour = "#4B5563", lineheight = 0.95
    ) +
    facet_wrap(~dataset, scales = "free", nrow = 1) +
    scale_colour_manual(
      values = method_colors[order_methods],
      breaks = order_methods,
      labels = unname(method_labels[order_methods])
    ) +
    scale_fill_manual(
      values = method_colors[order_methods],
      breaks = order_methods,
      labels = unname(method_labels[order_methods])
    ) +
    labs(
      title = "External sensitivity–false-positive trade-off",
      subtitle = "Audit summary: means +/- 1 s.d. across five fixed seeds",
      x = "Mean external non-lesion FP across five locked CBIS targets",
      y = "CPM"
    ) +
    theme_pub() +
    theme(
      strip.background = element_blank(),
      strip.text = element_text(size = 8, face = "bold"),
      legend.position = "bottom",
      legend.key.width = grid::unit(3.8, "mm"),
      legend.spacing.x = grid::unit(0.9, "mm")
    ) +
    guides(
      colour = guide_legend(nrow = 1, byrow = TRUE),
      fill = guide_legend(nrow = 1, byrow = TRUE)
    )
  save_pub_r(p, "figure4_external_generalization_R", 183, 90)
}

figure4_external_main <- function(external) {
  main_methods <- c(
    "real_only", "real_only_positive_oversampling",
    "simple_insert", "copy_paste_v2", "poisson_blending",
    "ddpm_inpainting", "spade", "gcdm_5k",
    "lefusion_15k", "repaired_ascr"
  )
  external <- external[external$method %in% main_methods, ]
  write_public_csv(
    external, file.path(source_dir, "figure4_external_generalization.csv"),
    row.names = FALSE, na = ""
  )

  make_order <- function(dataset) {
    z <- external[external$dataset == dataset, ]
    missing <- main_methods[main_methods %in% z$method[is.na(z$cpm_mean)]]
    evaluated <- z[is.finite(z$cpm_mean), ]
    evaluated <- evaluated$method[order(evaluated$cpm_mean)]
    c(missing, evaluated)
  }

  make_forest <- function(dataset, title) {
    z <- external[external$dataset == dataset, ]
    order_methods <- make_order(dataset)
    z$method_factor <- factor(z$method, levels = order_methods)
    evaluated <- z[is.finite(z$cpm_mean), ]
    missing <- z[!is.finite(z$cpm_mean), ]
    p <- ggplot(z, aes(y = method_factor)) +
      geom_segment(
        data = evaluated,
        aes(
          x = cpm_ci95_low, xend = cpm_ci95_high,
          yend = method_factor, colour = method
        ),
        size = 0.62
      ) +
      geom_point(
        data = evaluated,
        aes(x = cpm_mean, colour = method),
        size = 2.25
      )
    if (nrow(missing)) {
      p <- p + geom_text(
        data = missing,
        aes(x = 0.04, label = "not evaluated"),
        hjust = 0, size = 1.85, colour = "#9AA1AA"
      )
    }
    p +
      scale_colour_manual(
        values = method_colors[main_methods], guide = "none"
      ) +
      scale_y_discrete(
        drop = FALSE, labels = unname(method_labels[order_methods])
      ) +
      scale_x_continuous(
        limits = c(0, 1), breaks = seq(0, 1, 0.2),
        expand = expansion(mult = c(0, 0.02))
      ) +
      labs(title = title, x = "External CPM [seed 95% CI]", y = NULL) +
      theme_pub(6.4) +
      theme(
        axis.text.y = element_text(size = 5.4),
        plot.title = element_text(size = 7.0, face = "bold")
      )
  }

  make_heatmap <- function(dataset, title) {
    z <- external[external$dataset == dataset, ]
    order_methods <- make_order(dataset)
    targets <- data.frame(
      target = c("0.25", "0.5", "1", "2", "4"),
      column = c(
        "sens_025_mean", "sens_05_mean", "sens_1_mean",
        "sens_2_mean", "sens_4_mean"
      ),
      stringsAsFactors = FALSE
    )
    rows <- list()
    for (index in seq_len(nrow(targets))) {
      block <- z[, c("method", targets$column[index])]
      names(block)[2] <- "sensitivity"
      block$target <- targets$target[index]
      rows[[index]] <- block
    }
    heat <- do.call(rbind, rows)
    heat$method_factor <- factor(heat$method, levels = order_methods)
    heat$target <- factor(
      heat$target, levels = c("0.25", "0.5", "1", "2", "4")
    )
    heat$label <- ifelse(
      is.na(heat$sensitivity), "—", sprintf("%.2f", heat$sensitivity)
    )
    ggplot(heat, aes(x = target, y = method_factor, fill = sensitivity)) +
      geom_tile(colour = "white", size = 0.32) +
      geom_text(
        aes(label = label, colour = sensitivity > 0.65),
        size = 1.75
      ) +
      scale_colour_manual(
        values = c(`FALSE` = "#111111", `TRUE` = "#FFFFFF"),
        na.value = "#7A7F87", guide = "none"
      ) +
      scale_fill_gradient(
        low = "#EEF3F7", high = "#C83E4D",
        limits = c(0, 1), na.value = "#ECEFF2",
        name = "Sensitivity"
      ) +
      scale_y_discrete(
        drop = FALSE, labels = unname(method_labels[order_methods])
      ) +
      labs(
        title = title, x = "Transferred CBIS FP target", y = NULL
      ) +
      theme_pub(6.4) +
      theme(
        axis.text.y = element_text(size = 5.4),
        axis.ticks = element_blank(),
        axis.line = element_blank(),
        plot.title = element_text(size = 7.0, face = "bold"),
        legend.position = "none"
      )
  }

  p1 <- make_forest("INbreast", "INbreast CPM")
  p2 <- make_forest("VinDr-Mammo", "VinDr-Mammo CPM")
  p3 <- make_heatmap("INbreast", "INbreast sensitivity")
  p4 <- make_heatmap("VinDr-Mammo", "VinDr-Mammo sensitivity")
  combined <- (p1 + p2) / (p3 + p4) +
    plot_layout(heights = c(1.0, 1.1)) +
    plot_annotation(
      title = "External generalization of main-experiment methods",
      subtitle = paste(
        "Points show five-seed CPM means with seed-based 95% CIs;",
        "heatmaps show sensitivity at transferred CBIS operating points"
      ),
      caption = paste(
        "All main-experiment methods use per-seed thresholds calibrated only",
        "on CBIS-DDSM validation non-lesion candidates."
      ),
      tag_levels = "A",
      theme = theme(
        plot.title = element_text(size = 8.3, face = "bold"),
        plot.subtitle = element_text(size = 6.5, colour = "#4B5563"),
        plot.caption = element_text(size = 5.7, colour = "#4B5563")
      )
    ) &
    theme(plot.tag.position = c(0.01, 0.99))
  save_pub_r(combined, "figure4_external_generalization_R", 183, 150)
}

# ---------------------------------------------------------------------------
# LaTeX table writers
# ---------------------------------------------------------------------------

tex_escape <- function(x) {
  x <- gsub("\\", "\\textbackslash{}", x, fixed = TRUE)
  x <- gsub("&", "\\&", x, fixed = TRUE)
  x <- gsub("%", "\\%", x, fixed = TRUE)
  x <- gsub("_", "\\_", x, fixed = TRUE)
  x
}

fmt <- function(x, digits) {
  ifelse(is.na(x), "--", formatC(x, digits = digits, format = "f"))
}

fmt_pm <- function(mean, sd, digits = 3) {
  ifelse(
    is.na(mean) | is.na(sd), "--",
    paste0(fmt(mean, digits), " $\\pm$ ", fmt(sd, digits))
  )
}

fmt_p <- function(x) {
  ifelse(
    is.na(x), "--",
    ifelse(x < 0.001, "<0.001", formatC(x, digits = 3, format = "f"))
  )
}

fmt_ci <- function(mean, low, high, digits = 3) {
  ifelse(
    is.na(mean), "--",
    ifelse(
      is.na(low) | is.na(high),
      fmt(mean, digits),
      paste0(
        fmt(mean, digits), " [", fmt(low, digits), ", ",
        fmt(high, digits), "]"
      )
    )
  )
}

write_table1_tex <- function(frame) {
  rows <- vapply(seq_len(nrow(frame)), function(i) {
    x <- frame[i, ]
    paste(
      tex_escape(x$dataset_split),
      ifelse(is.na(x$patients), "--", x$patients),
      ifelse(is.na(x$studies), "--", x$studies),
      ifelse(is.na(x$images), "--", x$images),
      ifelse(is.na(x$lesions), "--", x$lesions),
      ifelse(is.na(x$positive_patches), "--", x$positive_patches),
      ifelse(is.na(x$background_patches), "--", x$background_patches),
      ifelse(
        is.na(x$synthetic_positive_patches), "--",
        x$synthetic_positive_patches
      ),
      tex_escape(x$use),
      sep = " & "
    )
  }, character(1))
  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\scriptsize",
    "\\caption{Patient-disjoint datasets, derived patch banks and their experimental use. Patch-bank rows inherit the CBIS-DDSM patient split and are not additional subjects.}",
    "\\label{tab:data_splits}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{lrrrrrrrl}",
    "\\toprule",
    "Dataset / split & Patients & Studies & Images & Lesions & Positive patches & Background patches & Synthetic positive patches & Use \\\\",
    "\\midrule",
    paste0(rows, " \\\\"),
    "\\bottomrule",
    "\\end{tabular}}",
    "\\par\\vspace{2pt}\\footnotesize The detector manifest contains 445 real-positive, 3,908 real-background and 66 synthetic-positive patches for every augmentation-matched training run. VinDr is grouped by 254 studies; its location controls use official boxes.",
    "\\end{table*}"
  )
  writeLines(
    lines, file.path(table_dir, "table1_dataset_splits_R.tex"),
    useBytes = TRUE
  )
}

write_table2_tex <- function(frame) {
  rows <- vapply(seq_len(nrow(frame)), function(i) {
    x <- frame[i, ]
    paste(
      tex_escape(x$component), tex_escape(x$input),
      tex_escape(x$objective),
      ifelse(
        nzchar(x$trainable_parameters),
        tex_escape(x$trainable_parameters), "--"
      ),
      ifelse(
        nzchar(x$reused_frozen_parameters),
        tex_escape(x$reused_frozen_parameters), "--"
      ),
      tex_escape(x$selected_checkpoint),
      tex_escape(x$locked_setting),
      sep = " & "
    )
  }, character(1))
  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\scriptsize",
    "\\caption{Method components and locked implementation settings.}",
    "\\label{tab:method_configuration}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{lllrrll}",
    "\\toprule",
    "Component & Input & Objective & Trainable parameters & Reused frozen parameters & Selected checkpoint & Locked setting \\\\",
    "\\midrule",
    paste0(rows, " \\\\"),
    "\\bottomrule",
    "\\end{tabular}}",
    "\\end{table*}"
  )
  writeLines(
    lines, file.path(table_dir, "table2_method_configuration_R.tex"),
    useBytes = TRUE
  )
}

write_generation_quality_tex <- function(frame) {
  rows <- vapply(seq_len(nrow(frame)), function(i) {
    x <- frame[i, ]
    method <- tex_escape(x$method_label)
    if (x$method == "repaired_ascr") method <- paste0("\\textbf{", method, "}")
    paste(
      method,
      fmt(x$background_mae, 4),
      fmt(x$background_ssim, 3),
      fmt(x$support_edge_mae, 4),
      fmt(x$lesion_highpass_p95, 4),
      fmt(x$component_area_median, 1),
      fmt(x$component_count_mean, 3),
      sep = " & "
    )
  }, character(1))

  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\small",
    "\\caption{Generation quality on 66 locked CBIS-DDSM pairs. Background MAE and SSIM are computed within the non-lesion support background; support-edge MAE measures boundary preservation.}",
    "\\label{tab:generation_quality}",
    "\\begin{tabular}{lcccccc}",
    "\\toprule",
    "Method & Background MAE $\\downarrow$ & Background SSIM $\\uparrow$ & Support-edge MAE $\\downarrow$ & Lesion HF p95 & Component area & Component count \\\\",
    "\\midrule",
    paste0(rows, " \\\\"),
    "\\bottomrule",
    "\\end{tabular}",
    "\\end{table*}"
  )
  writeLines(
    lines, file.path(table_dir, "table3_generation_quality_R.tex"),
    useBytes = TRUE
  )
}

write_tableS3_tex <- function(frame) {
  rows <- character()
  for (dataset in c("INbreast", "VinDr-Mammo")) {
    z <- frame[frame$dataset == dataset, ]
    for (i in seq_len(nrow(z))) {
      x <- z[i, ]
      method <- tex_escape(x$method_label)
      if (x$method == "repaired_ascr") {
        method <- paste0("\\textbf{", method, "}")
      }
      rows <- c(rows, paste(
        tex_escape(dataset), method,
        fmt(x$frd_v1, 2), fmt(x$fid_clean, 1),
        fmt_ci(
          x$lesion_iou, x$lesion_iou_ci95_low,
          x$lesion_iou_ci95_high, 3
        ),
        fmt_ci(
          x$component_recall, x$component_recall_ci95_low,
          x$component_recall_ci95_high, 3
        ),
        fmt_ci(
          x$mask_spill_ratio, x$mask_spill_ratio_ci95_low,
          x$mask_spill_ratio_ci95_high, 3
        ),
        sep = " & "
      ))
    }
    if (dataset == "INbreast") rows <- c(rows, "\\midrule")
  }
  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\scriptsize",
    "\\caption{Supplementary external generation quality on 54 locked samples per dataset. Bootstrap 95\\% intervals are shown for location-control metrics; FRD and FID intervals are not yet evaluated.}",
    "\\label{tab:supp_external_generation_quality}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{llccccc}",
    "\\toprule",
    "Dataset & Method & FRD $\\downarrow$ & FID $\\downarrow$ & IoU [95\\% CI] $\\uparrow$ & Recall [95\\% CI] $\\uparrow$ & Spill [95\\% CI] $\\downarrow$ \\\\",
    "\\midrule",
    paste0(rows, ifelse(rows == "\\midrule", "", " \\\\")),
    "\\bottomrule",
    "\\end{tabular}}",
    "\\par\\vspace{2pt}\\footnotesize FRD uses frd-score 1.0.1 (v1, norm-ref d1); FID uses clean-fid 0.1.35 in clean mode on 80$\\times$80 lesion-centred crops. At $n=54$, FID is descriptive because covariance estimation is unstable. VinDr IoU, Recall and Spill quantify control relative to the official box-derived locked local prior, not pixel-level segmentation ground truth. ASCR shows a quality trade-off rather than universal superiority.",
    "\\end{table*}"
  )
  writeLines(
    lines,
    file.path(table_dir, "tableS3_external_generation_quality_R.tex"),
    useBytes = TRUE
  )
}

write_table3_tex <- function(frame) {
  sensitivity_columns <- c(
    "sens_025_mean", "sens_05_mean", "sens_1_mean", "sens_2_mean",
    "sens_4_mean"
  )
  best_sensitivity <- vapply(
    sensitivity_columns,
    function(column) max(frame[[column]], na.rm = TRUE),
    numeric(1)
  )
  best_cpm <- max(frame$cpm_mean, na.rm = TRUE)
  rows <- vapply(seq_len(nrow(frame)), function(i) {
    x <- frame[i, ]
    method <- tex_escape(x$method_label)
    sensitivity_values <- c(
      x$sens_025_mean, x$sens_05_mean, x$sens_1_mean,
      x$sens_2_mean, x$sens_4_mean
    )
    sensitivities <- c(
      fmt(x$sens_025_mean, 3),
      fmt(x$sens_05_mean, 3),
      fmt(x$sens_1_mean, 3),
      fmt(x$sens_2_mean, 3),
      fmt(x$sens_4_mean, 3)
    )
    is_best_sensitivity <- abs(sensitivity_values - best_sensitivity) < 1e-12
    sensitivities[is_best_sensitivity] <- paste0(
      "\\textbf{", sensitivities[is_best_sensitivity], "}"
    )
    cpm <- fmt_pm(x$cpm_mean, x$cpm_sd)
    if (abs(x$cpm_mean - best_cpm) < 1e-12) {
      cpm <- paste0("\\textbf{", cpm, "}")
    }
    delta <- ifelse(
      is.na(x$delta_cpm), "--", paste0("+", fmt(x$delta_cpm, 3))
    )
    ci <- ifelse(
      is.na(x$seed_ci95_low), "--",
      paste0(
        "[", fmt(x$seed_ci95_low, 3), ", ",
        fmt(x$seed_ci95_high, 3), "]"
      )
    )
    p_value <- fmt_p(x$p_value)
    if (x$method == "repaired_ascr") {
      method <- paste0("\\textbf{", method, "}")
    }
    paste(
      method, paste(sensitivities, collapse = " & "),
      cpm, delta, ci, p_value, sep = " & "
    )
  }, character(1))
  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\scriptsize",
    "\\caption{Downstream lesion detection on the frozen CBIS-DDSM test set. Sensitivities are five-seed means; CPM is mean $\\pm$ s.d. across the five fixed detector seeds.}",
    "\\label{tab:downstream_detection}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{lccccccccc}",
    "\\toprule",
    "Method & Sens.@0.25 & Sens.@0.5 & Sens.@1 & Sens.@2 & Sens.@4 & CPM $\\uparrow$ & $\\Delta$CPM & Seed 95\\% CI & $p$ value \\\\",
    "\\midrule",
    paste0(rows, " \\\\"),
    "\\bottomrule",
    "\\end{tabular}}",
    "\\par\\vspace{2pt}\\footnotesize CPM averages sensitivity at 0.25, 0.5, 1, 2 and 4 false positives per 256$\\times$256 evaluation patch. $\\Delta$CPM, confidence intervals and two-sided paired $t$-tests are against Real-only across matched seeds. LeFusion 15k was selected by pre-evaluation training loss; GCDM 5k was the last finite checkpoint before numerical divergence at step 5,812.",
    "\\end{table*}"
  )
  writeLines(
    lines, file.path(table_dir, "table3_downstream_detection_R.tex"),
    useBytes = TRUE
  )
}

write_tableS4_tex <- function(frame) {
  rows <- vapply(seq_len(nrow(frame)), function(i) {
    x <- frame[i, ]
    method <- tex_escape(x$method_label)
    delta <- ifelse(
      is.na(x$delta_cpm), "--", paste0("+", fmt(x$delta_cpm, 3))
    )
    ci <- ifelse(
      is.na(x$seed_ci95_low), "--",
      paste0(
        "[", fmt(x$seed_ci95_low, 3), ", ",
        fmt(x$seed_ci95_high, 3), "]"
      )
    )
    if (x$method == "repaired_ascr") {
      method <- paste0("\\textbf{", method, "}")
    }
    paste(
      method, fmt_pm(x$cpm_mean, x$cpm_sd), delta, ci,
      fmt_p(x$p_value), sep = " & "
    )
  }, character(1))
  lines <- c(
    "\\begin{table}[t]",
    "\\centering",
    "\\small",
    "\\caption{Supplementary paired-seed statistics for frozen CBIS-DDSM detection. Differences, 95\\% confidence intervals and two-sided paired $t$-tests are against Real-only across five matched seeds.}",
    "\\label{tab:supp_frozen_cbis_statistics}",
    "\\begin{tabular}{lcccc}",
    "\\toprule",
    "Method & CPM & $\\Delta$CPM & Seed 95\\% CI & $p$ value \\\\",
    "\\midrule",
    paste0(rows, " \\\\"),
    "\\bottomrule",
    "\\end{tabular}",
    "\\par\\vspace{2pt}\\footnotesize No multiple-comparison correction is applied; ASCR versus Real-only is the prespecified primary comparison.",
    "\\end{table}"
  )
  writeLines(
    lines, file.path(table_dir, "tableS4_frozen_cbis_statistics_R.tex"),
    useBytes = TRUE
  )
}

write_table4_tex <- function(frame) {
  yes_no <- function(x) ifelse(is.na(x), "--", ifelse(x == 1, "Yes", "No"))
  rows <- vapply(seq_len(nrow(frame)), function(i) {
    x <- frame[i, ]
    method <- tex_escape(x$method_label)
    cpm <- fmt_pm(x$cpm_mean, x$cpm_std)
    gain <- if (is.na(x$ascr_gain_cpm)) {
      "--"
    } else {
      paste0(
        "+", fmt(x$ascr_gain_cpm, 3), " [",
        fmt(x$ascr_gain_ci95_low, 3), ", ",
        fmt(x$ascr_gain_ci95_high, 3), "]"
      )
    }
    if (!is.na(x$ascr_gain_p) && x$ascr_gain_p < 0.05) {
      gain <- paste0("\\textbf{", gain, "}")
    }
    wins <- ifelse(is.na(x$ascr_wins), "--", paste0(x$ascr_wins, "/5"))
    if (x$method == "repaired_ascr") {
      method <- paste0("\\textbf{", method, "}")
      cpm <- paste0("\\textbf{", cpm, "}")
    }
    paste(
      method,
      yes_no(x$global_prior), yes_no(x$local_prior),
      yes_no(x$joint_trajectory), yes_no(x$gradient_rectification),
      ifelse(is.na(x$step_size), "--", fmt(x$step_size, 2)),
      cpm,
      gain,
      wins,
      fmt_p(x$ascr_gain_p),
      sep = " & "
    )
  }, character(1))
  body <- c(
    paste0(rows[seq_len(nrow(frame) - 1L)], " \\\\"),
    "\\midrule",
    paste0(rows[nrow(frame)], " \\\\")
  )
  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\scriptsize",
    "\\caption{Validation-set mechanism ablation. CPM is mean $\\pm$ s.d. across five fixed seeds. Pairwise columns report the CPM advantage of the final ASCR configuration over each ablation.}",
    "\\label{tab:mechanism_ablation}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{lccccccccc}",
    "\\toprule",
    "Variant & Global & Local & Joint trajectory & Score rect. & Step size & CPM $\\uparrow$ & ASCR gain [95\\% CI] & ASCR wins & $p$ value \\\\",
    "\\midrule",
    body,
    "\\bottomrule",
    "\\end{tabular}}",
    "\\par\\vspace{2pt}\\footnotesize Positive gains favor ASCR. Confidence intervals and two-sided paired $t$-tests use the five matched detector seeds; no multiple-comparison correction is applied. Generation-quality evidence is reported separately in Table 3.",
    "\\end{table*}"
  )
  writeLines(
    lines, file.path(table_dir, "table4_mechanism_ablation_R.tex"),
    useBytes = TRUE
  )
}

write_table5_tex <- function(frame) {
  rows <- character()
  for (dataset in c("INbreast", "VinDr-Mammo")) {
    z <- frame[frame$dataset == dataset, ]
    for (i in seq_len(nrow(z))) {
      x <- z[i, ]
      method <- tex_escape(x$method_label)
      cpm <- fmt_ci(
        x$cpm_mean, x$cpm_ci95_low, x$cpm_ci95_high, digits = 3
      )
      if (x$method == "repaired_ascr") {
        method <- paste0("\\textbf{", method, "}")
        cpm <- paste0("\\textbf{", cpm, "}")
      }
      rows <- c(rows, paste(
        tex_escape(dataset), method,
        fmt_pm(x$sens_025_mean, x$sens_025_sd),
        fmt_pm(x$sens_05_mean, x$sens_05_sd),
        fmt_pm(x$sens_1_mean, x$sens_1_sd),
        fmt_pm(x$sens_2_mean, x$sens_2_sd),
        fmt_pm(x$sens_4_mean, x$sens_4_sd),
        cpm, sep = " & "
      ))
    }
    if (dataset == "INbreast") rows <- c(rows, "\\midrule")
  }
  lines <- c(
    "\\begin{table*}[t]",
    "\\centering",
    "\\small",
    "\\caption{External detection generalization for all main-experiment methods. Sensitivities are mean $\\pm$ s.d.; CPM is reported with a seed-based 95\\% confidence interval across five fixed seeds.}",
    "\\label{tab:external_generalization}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{llcccccc}",
    "\\toprule",
    "Dataset & Method & Sens.@0.25 & Sens.@0.5 & Sens.@1 & Sens.@2 & Sens.@4 & CPM [95\\% CI] $\\uparrow$ \\\\",
    "\\midrule",
    paste0(rows, ifelse(rows == "\\midrule", "", " \\\\")),
    "\\bottomrule",
    "\\end{tabular}}",
    "\\par\\vspace{2pt}\\footnotesize Per-method, per-seed thresholds are calibrated only on CBIS-DDSM validation non-lesion candidates. The FP targets define the CBIS calibration points, and realized external FP burdens may differ under domain shift.",
    "\\end{table*}"
  )
  writeLines(
    lines, file.path(table_dir, "table5_external_generalization_R.tex"),
    useBytes = TRUE
  )
}

write_index <- function() {
  lines <- c(
    "# Main-text manuscript figure and table package",
    "",
    "## Figures",
    "",
    "1. Figure 1 — overall method framework.",
    "2. Figure 2 — qualitative comparison of lesion-synthesis methods.",
    "3. Figure 3 — quantitative comparison of synthesis quality.",
    "4. Figure 4 — external validation and generalization.",
    "5. Figure 5 — lesion-level FROC on the frozen CBIS-DDSM test set.",
    "",
    "## Supplementary figures",
    "",
    "1. Figure S1 — full ten-method frozen CBIS-DDSM FROC comparison.",
    "2. Figure S2 — validation constraint leave-one-out ablation.",
    "",
    "## Tables",
    "",
    "1. Table 1 — datasets and splits.",
    "2. Table 2 — method and implementation configuration.",
    "3. Table 3 — downstream detection main result.",
    "4. Table 4 — validation-set mechanism ablation.",
    "5. Table 5 — external generalization.",
    "6. Table S1 — validation constraint leave-one-out statistics.",
    "",
    "## Intentionally blank fields",
    "",
    "- Patch-detector trainable parameter count is not yet consolidated.",
    "",
    "Blank cells mean not yet evaluated; they must not be interpreted as zero.",
    "",
    "## Formal method naming",
    "",
    "- Anatomy-Conditioned Score-Consistency Rectification (ASCR) is the formal manuscript method name.",
    "- ASCR (step size 0.40) is the large-step ablation of the final ASCR configuration.",
    "- Dual-prior, no rectification replaces Global+Local no-gradient.",
    "",
    "## Checkpoint fairness note",
    "",
    "LeFusion 15k was selected by pre-evaluation training loss. GCDM 5k was",
    "the last finite checkpoint before numerical divergence at step 5,812;",
    "10k, 15k, 20k and final checkpoints were invalid before downstream evaluation."
  )
  writeLines(lines, file.path(table_dir, "README.md"), useBytes = TRUE)
}

main <- function() {
  datasets <- build_dataset_table()
  configuration <- build_method_configuration_table()
  detection <- build_detection_table()
  ablation <- build_ablation_table()
  external <- build_external_detection_table()

  write_table1_tex(datasets)
  write_table2_tex(configuration)
  write_table3_tex(detection)
  write_table4_tex(ablation)
  write_table5_tex(external)
  write_index()

  figure1()
  figure2_main_qualitative()
  figure4()
  figure4_external_main(external)
  figure5()

  cat("R figures:", figure_dir, "\n")
  cat("R tables:", table_dir, "\n")
}

main()

sys.source(
  file.path(root, "ascr/scripts/figures/build_constraint_leave_one_out_figure.R"),
  envir = new.env(parent = globalenv())
)
