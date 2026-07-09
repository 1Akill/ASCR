# ASCR vs Simple-Insert n128 Metric Distribution

| dataset | metric | mean | p50 | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| simple_insert | lesion_background_contrast | 0.18618 | 0.18125 | 0.259131 | 0.337968 |
| simple_insert | lesion_peak_background_contrast | 0.279851 | 0.266039 | 0.464694 | 0.632667 |
| simple_insert | lesion_highpass_abs_mean | 0.0956373 | 0.0904934 | 0.159501 | 0.218718 |
| simple_insert | lesion_highpass_abs_p95 | 0.158537 | 0.136537 | 0.26901 | 0.413602 |
| simple_insert | topk_mean_intensity | 0.640514 | 0.631863 | 0.92683 | 0.988725 |
| simple_insert | topk_response_sum | 0.568749 | 0.554654 | 1.09616 | 1.73879 |
| simple_insert | bright_component_count | 0.398438 | 0 | 1 | 2 |
| simple_insert | boundary_mae | 0.00297638 | 0.00208915 | 0.00842068 | 0.0200122 |
| ascr | lesion_background_contrast | 0.150313 | 0.171373 | 0.412255 | 0.503081 |
| ascr | lesion_peak_background_contrast | 0.402063 | 0.450196 | 0.726433 | 0.895137 |
| ascr | lesion_highpass_abs_mean | 0.179488 | 0.168719 | 0.328546 | 0.400305 |
| ascr | lesion_highpass_abs_p95 | 0.349647 | 0.35969 | 0.53448 | 0.597979 |
| ascr | topk_mean_intensity | 0.630342 | 0.672876 | 0.957157 | 1 |
| ascr | topk_response_sum | 0.882859 | 0.810626 | 2.22895 | 2.76629 |
| ascr | bright_component_count | 0.65625 | 1 | 2 | 5 |
| ascr | boundary_mae | 0.00682031 | 0.00606057 | 0.0113582 | 0.0174364 |
