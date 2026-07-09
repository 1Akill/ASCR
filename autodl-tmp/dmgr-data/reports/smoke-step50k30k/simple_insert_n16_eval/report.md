# Composite Quality: simple_insert

- Samples: 16
- Boundary definition: support-mask morphological ring, width=5

## Generation Metadata

- manifest: `/root/autodl-tmp/dmgr-data/rectified-smoke-step50k30k/simple_insert_n16/manifest.csv`

## Metrics

| Metric | Mean | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| outside_mae | 0 | 0 | 0 | 0 |
| outside_p95_abs_diff | 0 | 0 | 0 | 0 |
| outside_ssim | 1 | 1 | 1 | 1 |
| boundary_mae | 0.00220794 | 0.00194741 | 0.00404983 | 0.00513333 |
| boundary_laplacian_abs_shift | 0.00394984 | 0.00363571 | 0.00541346 | 0.00572184 |
| lesion_background_contrast | 0.182973 | 0.191176 | 0.227966 | 0.24951 |
| lesion_peak_background_contrast | 0.243257 | 0.201824 | 0.444873 | 0.445725 |
| lesion_laplacian_abs_mean | 0.267402 | 0.23848 | 0.491176 | 0.568627 |
| lesion_highpass_abs_mean | 0.0981242 | 0.0956403 | 0.148602 | 0.15891 |
| lesion_highpass_abs_p95 | 0.134988 | 0.127474 | 0.200753 | 0.249018 |
| lesion_component_count | 1.25 | 1 | 2.25 | 3 |
| lesion_component_area_p50 | 5 | 3 | 13 | 22 |
| lesion_component_area_p95 | 5.61875 | 4.8 | 13 | 22 |
| lesion_component_area_max | 5.6875 | 5 | 13 | 22 |
| bright_component_count_near_insert | 1.0625 | 1 | 1.5 | 3 |
| topk_mean_intensity | 0.635085 | 0.650735 | 0.911275 | 0.935294 |
| topk_response_sum | 0.473448 | 0.387441 | 0.971812 | 1.04472 |
| bright_component_count | 0.375 | 0 | 1 | 1 |
| component_per_image | 0.375 | 0 | 1 | 1 |
| border_touching | 0 | 0 | 0 | 0 |
| tissue_violation_fraction | 0 | 0 | 0 | 0 |

## Assessment-Stratified Metrics

| Assessment | Count | outside_mae | boundary_mae | boundary_laplacian_abs_shift | lesion_highpass_abs_mean | lesion_background_contrast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5 | 0 | 0.00274106 | 0.00340313 | 0.0929707 | 0.174129 |
| 3 | 2 | 0 | 0.00203675 | 0.00333761 | 0.103049 | 0.234314 |
| 4 | 6 | 0 | 0.00227328 | 0.00468946 | 0.0939461 | 0.178441 |
| 5 | 3 | 0 | 0.00130282 | 0.00378993 | 0.111787 | 0.172549 |

## Nearest Neighbor Screen

| Metric | Value |
| --- | ---: |
| distance_min | 0.000491342 |
| distance_p01 | 0.000509993 |
| distance_p05 | 0.000584595 |
| distance_p50 | 0.00150277 |
| repetition_count | 0 |
| memorization_count | 0 |
