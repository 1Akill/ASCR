# ASCR v6-v9 model-improvement screen

## Locked protocol

- Detector seeds: 9201-9205.
- Candidate reducer: fixed HistGB and fixed alpha = 4.
- First gate: CBIS seed 9201 CPM may decrease by at most 0.005 versus v3.
- External data were not used to select v6, v7, v8, or v9.
- The detector architecture, detector loss, training steps, and number of
  synthetic positives remained unchanged.

## Results

| Candidate | Intervention | CBIS seed 9201 CPM | Positive nonlesion FP | Decision |
|---|---|---:|---:|---|
| v3 reference | Real-reference conditional distribution | 0.879426 | 0.099522 | Reference |
| v6 | Weak/strong endpoint sampling, 50/50 | 0.873684 | 0.098565 | Internal gate failed |
| v7 | Weak/strong endpoint sampling, 75/25 | 0.866029 | 0.105263 | Internal gate failed |
| v8 | Blob-isotropic projection on all 11 weak samples | 0.877512 | 0.085167 | Expanded to five seeds |
| v9 | Projection only below CBIS real morphology p05 | 0.871770 | 0.092823 | Internal gate failed |

## v8 five-seed result

| Metric | v8 | v3 | Paired delta | 95% CI | p value |
|---|---:|---:|---:|---:|---:|
| CBIS CPM | 0.880191 | 0.876364 | +0.003828 | [-0.009615, 0.017271] | 0.4734 |
| CBIS positive nonlesion FP | 0.091675 | 0.096459 | -0.004785 | [-0.018565, 0.008995] | 0.3896 |

The internal mean moved in the desired direction, but the paired effects were
not stable across seeds.

## v8 frozen external transfer

| Dataset | v8 CPM | Delta vs v3 | v8 normal FP | Delta vs v3 |
|---|---:|---:|---:|---:|
| INbreast | 0.822255 | -0.024608 | 2.004536 | -0.075876 |
| VinDr | 0.883130 | -0.012174 | 5.719850 | +0.188772 |

The external CPM loss outweighed the small and inconsistent FP change. v8 was
therefore rejected as the replacement for v3.

## Current conclusion

Changing the strength or residual geometry of the same 11 v3 weak samples
moves performance along a sensitivity-FP trade-off. It has not produced a
stable Pareto improvement. The next model-development experiment should add
new independent lesion/background carriers selected with the frozen v3 rule,
instead of sweeping more projection weights or morphology thresholds on the
same 66 pairs.

## Existing-data expansion

The existing filtered source pool contained 128 locked pairs. The original v3
used only the first 66. A continuation was generated for samples 66-127 while
preserving the original 66-row v3 prefix exactly. The combined manifest has
128 unique backgrounds, 95 unique local sources, no overlapping pair IDs, and
five-component counts of 26/26/26/25/25.

At seed 9201, the unweighted 128-pair run reached CPM 0.877512 but increased
positive nonlesion FP from 0.099522 to 0.108134. A prespecified dose-matched
control used synthetic loss weight 66/128 = 0.515625. It improved CPM to
0.888995 but further increased nonlesion FP to 0.110048. The dose-matched
candidate therefore failed the FP gate and was not expanded to the remaining
seeds.

Increasing pair diversity with the current positive-only ASCR distribution
improves sensitivity but does not solve false positives.
