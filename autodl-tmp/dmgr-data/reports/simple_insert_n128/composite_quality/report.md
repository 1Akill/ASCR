# Composite Quality: simple_insert

- Samples: 128
- Boundary definition: support-mask morphological ring, width=5

## Generation Metadata

- manifest: `/root/autodl-tmp/dmgr-data/synthetic/simple_insert_n128/manifest.csv`

## Metrics

| Metric | Mean | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| outside_mae | 4.73792e-10 | 0 | 0 | 6.06453e-08 |
| outside_p95_abs_diff | 0 | 0 | 0 | 0 |
| outside_ssim | 1 | 1 | 1 | 1 |
| boundary_mae | 0.00297638 | 0.00208915 | 0.00842068 | 0.0200122 |
| boundary_laplacian_abs_shift | 0.00468761 | 0.00430167 | 0.00810266 | 0.0140382 |
| lesion_background_contrast | 0.18618 | 0.18125 | 0.259131 | 0.337968 |
| lesion_peak_background_contrast | 0.279851 | 0.266039 | 0.464694 | 0.632667 |
| lesion_laplacian_abs_mean | 0.262569 | 0.231373 | 0.510719 | 0.619608 |
| lesion_highpass_abs_mean | 0.0956373 | 0.0904934 | 0.159501 | 0.218718 |
| lesion_highpass_abs_p95 | 0.158537 | 0.136537 | 0.26901 | 0.413602 |
| lesion_component_count | 1.73438 | 1 | 5.3 | 12 |
| lesion_component_area_p50 | 5.67188 | 4 | 13.65 | 38 |
| lesion_component_area_p95 | 7.55078 | 6 | 22 | 45.5 |
| lesion_component_area_max | 7.9375 | 6 | 25.25 | 49 |
| bright_component_count_near_insert | 1.07812 | 1 | 2 | 7 |
| topk_mean_intensity | 0.640514 | 0.631863 | 0.92683 | 0.988725 |
| topk_response_sum | 0.568749 | 0.554654 | 1.09616 | 1.73879 |
| bright_component_count | 0.398438 | 0 | 1 | 2 |
| component_per_image | 0.398438 | 0 | 1 | 2 |
| border_touching | 0 | 0 | 0 | 0 |
| tissue_violation_fraction | 0 | 0 | 0 | 0 |

## Assessment-Stratified Metrics

| Assessment | Count | outside_mae | boundary_mae | boundary_laplacian_abs_shift | lesion_highpass_abs_mean | lesion_background_contrast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14 | 0 | 0.00229591 | 0.0044316 | 0.0998427 | 0.181632 |
| 2 | 34 | 0 | 0.00391644 | 0.00515618 | 0.0900769 | 0.178824 |
| 3 | 11 | 0 | 0.00318236 | 0.00434124 | 0.0959803 | 0.185091 |
| 4 | 46 | 1.31838e-09 | 0.0024084 | 0.00452548 | 0.0958225 | 0.187829 |
| 5 | 23 | 0 | 0.00303837 | 0.00464071 | 0.100763 | 0.197044 |

## Nearest Neighbor Screen

| Metric | Value |
| --- | ---: |
| distance_min | 0.000463484 |
| distance_p01 | 0.000500766 |
| distance_p05 | 0.000606211 |
| distance_p50 | 0.00152776 |
| repetition_count | 0 |
| memorization_count | 0 |
