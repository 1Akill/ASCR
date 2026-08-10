#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

data_root <- "/root/autodl-tmp/dmgr-data/ascr-constraint-leave-one-out-v1"
figure_dir <- "/root/code/docs/figures/current"
source_dir <- "/root/code/docs/tables/source_data"
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

group_order <- c(
  "full_ascr", "w_o_sparse_hf", "w_o_component_count", "w_o_x0_dc",
  "w_o_contrast", "w_o_boundary_preservation"
)
group_labels <- c(
  full_ascr = "Full ASCR",
  w_o_sparse_hf = "w/o sparse-HF",
  w_o_component_count = "w/o component count",
  w_o_x0_dc = "w/o x0/DC",
  w_o_contrast = "w/o contrast",
  w_o_boundary_preservation = "w/o boundary preservation"
)

theme_set(
  theme_classic(base_size = 7, base_family = "Arial") +
    theme(
      axis.line = element_line(size = 0.35),
      axis.ticks = element_line(size = 0.35),
      legend.title = element_blank(),
      plot.title = element_text(size = 8, face = "bold"),
      plot.subtitle = element_text(size = 6.6, colour = "#4B5563"),
      plot.tag = element_text(size = 9, face = "bold")
    )
)

per_seed <- read.csv(file.path(data_root, "analysis/per_seed_cpm.csv"))
per_seed <- per_seed[per_seed$group %in% group_order, ]
per_seed$group <- factor(per_seed$group, levels = group_order)
per_seed$method <- factor(
  unname(group_labels[as.character(per_seed$group)]),
  levels = unname(group_labels[group_order])
)
per_seed$cpm_percent <- 100 * per_seed$cpm

summary_parts <- lapply(group_order, function(group_name) {
  values <- per_seed$cpm_percent[as.character(per_seed$group) == group_name]
  data.frame(
    group = factor(group_name, levels = group_order),
    method = factor(group_labels[group_name], levels = unname(group_labels[group_order])),
    mean = mean(values),
    sd = sd(values),
    half = qt(0.975, df = length(values) - 1) * sd(values) / sqrt(length(values))
  )
})
summary <- do.call(rbind, summary_parts)

comparisons <- read.csv(file.path(data_root, "analysis/paired_leave_one_out.csv"))
comparisons$group <- sub("full_ascr_minus_", "", comparisons$contrast)
comparisons$method <- factor(
  unname(group_labels[comparisons$group]),
  levels = rev(unname(group_labels[group_order[-1]]))
)
comparisons$delta_percent <- 100 * comparisons$mean_delta_cpm
comparisons$low_percent <- 100 * comparisons$ci95_low
comparisons$high_percent <- 100 * comparisons$ci95_high
comparisons$p_label <- sprintf("p[H] == %.3f", comparisons$p_holm)

audit_long <- read.csv(file.path(data_root, "audit/three_axis_summary.csv"))
audit_long <- audit_long[
  audit_long$group %in% group_order &
    audit_long$metric %in% c(
      "support_background_mae", "support_background_edge_mae",
      "support_background_ssim", "lesion_highpass_p95"
    ),
  c("group", "metric", "mean")
]

quality_rows <- list()
for (group in group_order[-1]) {
  for (metric in unique(audit_long$metric)) {
    full <- audit_long$mean[
      audit_long$group == "full_ascr" & audit_long$metric == metric
    ]
    value <- audit_long$mean[
      audit_long$group == group & audit_long$metric == metric
    ]
    degradation <- if (metric == "support_background_ssim") {
      100 * (full - value) / full
    } else {
      100 * (value - full) / full
    }
    quality_rows[[length(quality_rows) + 1]] <- data.frame(
      group = group,
      metric = metric,
      degradation_percent = degradation
    )
  }
}
quality <- do.call(rbind, quality_rows)
quality$method <- factor(
  unname(group_labels[quality$group]),
  levels = rev(unname(group_labels[group_order[-1]]))
)
metric_labels <- c(
  support_background_mae = "Background MAE",
  support_background_edge_mae = "Edge MAE",
  support_background_ssim = "SSIM loss",
  lesion_highpass_p95 = "High-pass shift"
)
quality$metric_label <- factor(
  unname(metric_labels[quality$metric]),
  levels = c("Background MAE", "Edge MAE", "SSIM loss", "High-pass shift")
)
quality$value_label <- sprintf("%+.1f%%", quality$degradation_percent)

write.csv(
  per_seed, file.path(source_dir, "figureS2_constraint_leave_one_out_per_seed.csv"),
  row.names = FALSE
)
write.csv(
  comparisons, file.path(source_dir, "figureS2_constraint_leave_one_out_contrasts.csv"),
  row.names = FALSE
)
write.csv(
  quality, file.path(source_dir, "figureS2_constraint_leave_one_out_quality.csv"),
  row.names = FALSE
)

p_a <- ggplot(per_seed, aes(method, cpm_percent, group = factor(seed))) +
  geom_line(colour = "#CBD5E1", size = 0.35) +
  geom_point(colour = "#64748B", size = 1.25, alpha = 0.85) +
  geom_errorbar(
    data = summary,
    aes(x = method, ymin = mean - half, ymax = mean + half, group = NULL),
    inherit.aes = FALSE, width = 0.16, size = 0.5, colour = "#B91C1C"
  ) +
  geom_point(
    data = summary, aes(x = method, y = mean, group = NULL), inherit.aes = FALSE,
    size = 2.1, shape = 21, fill = "#DC3C4A", colour = "white", stroke = 0.4
  ) +
  labs(
    title = "Validation CPM across detector-training seeds",
    subtitle = "Mean and seed-level 95% t interval in red; grey lines connect paired seeds",
    x = NULL, y = "Five-point CPM (%)"
  ) +
  scale_y_continuous(limits = c(60, 69), breaks = seq(60, 69, 3)) +
  theme(axis.text.x = element_text(angle = 28, hjust = 1))

p_b <- ggplot(comparisons, aes(delta_percent, method)) +
  geom_vline(xintercept = 0, colour = "#9CA3AF", size = 0.4, linetype = "dashed") +
  geom_segment(
    aes(x = low_percent, xend = high_percent, y = method, yend = method),
    size = 0.55, colour = "#475569"
  ) +
  geom_point(size = 2.1, shape = 21, fill = "#DC3C4A", colour = "white", stroke = 0.4) +
  geom_text(
    aes(label = p_label), x = 3.25, hjust = 0, size = 2.15,
    colour = "#4B5563", parse = TRUE
  ) +
  labs(
    title = "Paired effect of retaining each constraint",
    subtitle = paste0(
      "Positive values favour full ASCR.\n",
      "No comparison remains significant after Holm correction."
    ),
    x = expression(Delta * "CPM: full ASCR - leave-one-out (%)"), y = NULL
  ) +
  scale_x_continuous(limits = c(-3.5, 5.5), breaks = seq(-3, 3, 1.5))

limit <- max(abs(quality$degradation_percent))
p_c <- ggplot(quality, aes(metric_label, method, fill = degradation_percent)) +
  geom_tile(colour = "white", size = 0.45) +
  geom_text(aes(label = value_label), size = 2.05) +
  scale_fill_gradient2(
    low = "#3B82F6", mid = "white", high = "#DC3C4A",
    midpoint = 0, limits = c(-limit, limit), name = "Relative\nchange"
  ) +
  labs(
    title = "Generation-property change relative to full ASCR",
    subtitle = "Positive values indicate degradation; blue values indicate improvement",
    x = NULL, y = NULL
  ) +
  theme(
    axis.text.x = element_text(angle = 25, hjust = 1),
    legend.position = "right"
  )

figure <- (p_a | p_b) / p_c +
  plot_annotation(
    title = "Constraint leave-one-out ablation on CBIS-DDSM validation",
    subtitle = paste0(
      "n = 5 paired detector-training seeds (9201-9205); 66 locked synthesis pairs per group.\n",
      "Validation-only retrospective mechanism analysis; frozen model selection remained closed."
    ),
    tag_levels = "a",
    theme = theme(
      plot.title = element_text(size = 10, face = "bold"),
      plot.subtitle = element_text(size = 7, colour = "#4B5563")
    )
  ) +
  plot_layout(heights = c(1.15, 0.85))

width_in <- 183 / 25.4
height_in <- 155 / 25.4
ggsave(
  file.path(figure_dir, "figureS2_constraint_leave_one_out_R.pdf"),
  figure, width = width_in, height = height_in, device = cairo_pdf
)
ggsave(
  file.path(figure_dir, "figureS2_constraint_leave_one_out_R.svg"),
  figure, width = width_in, height = height_in, device = svglite::svglite
)
ggsave(
  file.path(figure_dir, "figureS2_constraint_leave_one_out_R.png"),
  figure, width = width_in, height = height_in, dpi = 300, device = ragg::agg_png
)
ggsave(
  file.path(figure_dir, "figureS2_constraint_leave_one_out_R.tiff"),
  figure, width = width_in, height = height_in, dpi = 600,
  device = ragg::agg_tiff, compression = "lzw"
)

cat("Wrote Figure S2 and source data.\n")
