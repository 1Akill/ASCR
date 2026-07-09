# Composite Quality: trajectory_x0_ascr_score_rect

- Samples: 128
- Boundary definition: support-mask morphological ring, width=5

## Generation Metadata

- injection_mode: `ascr_score_rect`
- lambda_schedule: `late`
- lambda_min: `0.0`
- lambda_max: `1.5`
- ring_width: `0`
- ring_alpha: `0.0`
- anatomy_gate_gamma: `0.0`
- anatomy_complexity_window: `9`
- anatomy_complexity_tissue_mask: `1`
- ascr_step_size: `0.4`
- ascr_hf_weight: `0.2`
- ascr_sparse_boost: `1.0`
- ascr_dc_weight: `3.0`
- ascr_x0_target_weight: `1.0`
- ascr_topk_fraction: `0.05`
- ascr_topk_min_pixels: `8`
- ascr_topk_max_pixels: `64`
- ascr_topk_temperature: `0.05`
- ascr_adaptive_topk: `0`
- ascr_topk_small_area_threshold: `100.0`
- ascr_topk_large_area_threshold: `400.0`
- ascr_topk_small_fraction: `0.1`
- ascr_topk_medium_fraction: `0.05`
- ascr_topk_large_fraction: `0.03`
- ascr_count_weight: `0.1`
- ascr_calibrated_x0_weight: `1.0`
- ascr_contrast_weight: `4.0`
- ascr_contrast_target: `0.28`
- ascr_boundary_preserve_weight: `0.0`
- ascr_core_erode: `0`
- ascr_boundary_guard_width: `2`
- ascr_boundary_blend: `0.5`
- ascr_boundary_blend_distance_width: `2`
- ascr_boundary_blend_distance_power: `1.0`
- ascr_soft_update_width: `0`
- ascr_soft_update_floor: `1.0`
- ascr_soft_update_power: `1.0`
- ascr_boundary_trajectory_lock_width: `2`
- ascr_boundary_trajectory_lock_weight: `0.25`
- ascr_boundary_trajectory_lock_distance_width: `2`
- ascr_boundary_trajectory_lock_distance_power: `1.0`
- ascr_edge_preserve_weight: `0.0`
- ascr_edge_laplacian_weight: `0.0`
- ascr_dark_halo_weight: `0.0`
- ascr_dark_halo_margin: `0.0`
- eval_boundary_width: `5`
- manifest: `/root/autodl-tmp/dmgr-data/rectified/ascr_boundary_trajectory_lock_distance_v7a_n128/manifest.csv`

## Metrics

| Metric | Mean | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| outside_mae | 0 | 0 | 0 | 0 |
| outside_p95_abs_diff | 0 | 0 | 0 | 0 |
| outside_ssim | 1 | 1 | 1 | 1 |
| boundary_mae | 0.00566053 | 0.00542811 | 0.00855217 | 0.0119554 |
| boundary_laplacian_abs_shift | 0.0106649 | 0.0102488 | 0.0142137 | 0.0298514 |
| lesion_background_contrast | 0.172235 | 0.196732 | 0.236029 | 0.25098 |
| lesion_peak_background_contrast | 0.284975 | 0.288471 | 0.467486 | 0.607843 |
| lesion_laplacian_abs_mean | 0.404351 | 0.375104 | 0.742353 | 0.823529 |
| lesion_highpass_abs_mean | 0.116145 | 0.118849 | 0.170397 | 0.183613 |
| lesion_highpass_abs_p95 | 0.188948 | 0.188392 | 0.308214 | 0.375756 |
| lesion_component_count | 1.73438 | 1 | 5.3 | 12 |
| lesion_component_area_p50 | 5.67188 | 4 | 13.65 | 38 |
| lesion_component_area_p95 | 7.55078 | 6 | 22 | 45.5 |
| lesion_component_area_max | 7.9375 | 6 | 25.25 | 49 |
| bright_component_count_near_insert | 1.08594 | 1 | 2.65 | 10 |
| topk_mean_intensity | 0.632711 | 0.642157 | 0.921691 | 0.948235 |
| topk_response_sum | 0.685647 | 0.646571 | 1.41848 | 2.12032 |
| bright_component_count | 0.570312 | 0 | 2 | 5 |
| component_per_image | 0.570312 | 0 | 2 | 5 |
| border_touching | 0 | 0 | 0 | 0 |
| tissue_violation_fraction | 0 | 0 | 0 | 0 |

## Assessment-Stratified Metrics

| Assessment | Count | outside_mae | boundary_mae | boundary_laplacian_abs_shift | lesion_highpass_abs_mean | lesion_background_contrast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14 | 0 | 0.00568256 | 0.0102236 | 0.134542 | 0.19635 |
| 2 | 34 | 0 | 0.00569341 | 0.0113429 | 0.122116 | 0.172909 |
| 3 | 11 | 0 | 0.00644364 | 0.0103691 | 0.105962 | 0.152219 |
| 4 | 46 | 0 | 0.00548044 | 0.0102693 | 0.107063 | 0.16203 |
| 5 | 23 | 0 | 0.00558415 | 0.0108637 | 0.119152 | 0.186541 |

## Nearest Neighbor Screen

| Metric | Value |
| --- | ---: |
| distance_min | 0.000449667 |
| distance_p01 | 0.000501467 |
| distance_p05 | 0.000605868 |
| distance_p50 | 0.00152863 |
| repetition_count | 0 |
| memorization_count | 0 |
