# Composite Quality: trajectory_x0_ascr_score_rect

- Samples: 16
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
- manifest: `/root/autodl-tmp/dmgr-data/rectified-smoke-step50k30k/ascr_boundary_trajectory_lock_distance_v7a_n16/manifest.csv`

## Metrics

| Metric | Mean | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| outside_mae | 0 | 0 | 0 | 0 |
| outside_p95_abs_diff | 0 | 0 | 0 | 0 |
| outside_ssim | 1 | 1 | 1 | 1 |
| boundary_mae | 0.00523857 | 0.00510172 | 0.00672954 | 0.00689253 |
| boundary_laplacian_abs_shift | 0.00959147 | 0.00941706 | 0.0106459 | 0.0108342 |
| lesion_background_contrast | 0.185904 | 0.198693 | 0.228799 | 0.240196 |
| lesion_peak_background_contrast | 0.259985 | 0.254235 | 0.387049 | 0.454078 |
| lesion_laplacian_abs_mean | 0.440811 | 0.426237 | 0.74902 | 0.760784 |
| lesion_highpass_abs_mean | 0.124889 | 0.125612 | 0.173174 | 0.180705 |
| lesion_highpass_abs_p95 | 0.174051 | 0.175938 | 0.222194 | 0.249221 |
| lesion_component_count | 1.25 | 1 | 2.25 | 3 |
| lesion_component_area_p50 | 5 | 3 | 13 | 22 |
| lesion_component_area_p95 | 5.61875 | 4.8 | 13 | 22 |
| lesion_component_area_max | 5.6875 | 5 | 13 | 22 |
| bright_component_count_near_insert | 0.875 | 1 | 1 | 1 |
| topk_mean_intensity | 0.642545 | 0.641961 | 0.914216 | 0.939216 |
| topk_response_sum | 0.585222 | 0.519018 | 1.09679 | 1.32242 |
| bright_component_count | 0.5 | 0 | 1.25 | 2 |
| component_per_image | 0.5 | 0 | 1.25 | 2 |
| border_touching | 0 | 0 | 0 | 0 |
| tissue_violation_fraction | 0 | 0 | 0 | 0 |

## Assessment-Stratified Metrics

| Assessment | Count | outside_mae | boundary_mae | boundary_laplacian_abs_shift | lesion_highpass_abs_mean | lesion_background_contrast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5 | 0 | 0.00516521 | 0.00952913 | 0.146863 | 0.198308 |
| 3 | 2 | 0 | 0.00616009 | 0.0105493 | 0.115921 | 0.232598 |
| 4 | 6 | 0 | 0.00530408 | 0.00941408 | 0.100651 | 0.164066 |
| 5 | 3 | 0 | 0.00461546 | 0.0094116 | 0.142724 | 0.177778 |

## Nearest Neighbor Screen

| Metric | Value |
| --- | ---: |
| distance_min | 0.000492476 |
| distance_p01 | 0.000510806 |
| distance_p05 | 0.000584124 |
| distance_p50 | 0.00150636 |
| repetition_count | 0 |
| memorization_count | 0 |
