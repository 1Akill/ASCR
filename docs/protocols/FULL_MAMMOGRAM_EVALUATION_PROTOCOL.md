# Full-mammogram evaluation protocol v1

## Purpose

This evaluation tests whether the canonical patch-trained ASCR detector retains its CBIS sensitivity advantage when false positives are counted per complete mammogram rather than per 256×256 evaluation patch.

No model is trained or selected. The compared groups are the existing five-seed Small CNN checkpoints for canonical ASCR, Real-only, and SPADE.

## Cohorts

### CBIS-DDSM

- Validation: 248 complete mammograms, 322 annotated lesions, 121 patients.
- Frozen test: 284 complete mammograms, 326 annotated lesions, 151 patients.
- Train, validation, and test have zero patient and full-image overlap.
- Multiple annotations sharing one mammogram are merged for false-positive classification but remain separate lesions for sensitivity.
- Two test masks whose dimensions differ from the full image are aligned with nearest-neighbor resizing, following the existing lesion-patch builder.

CBIS calcification does not provide an independent normal full-mammogram cohort. Validation thresholds are therefore calibrated from candidates that overlap no annotated lesion on complete validation mammograms. This is validation-only threshold calibration, not test tuning.

### INbreast

- All 410 DICOM mammograms use the deterministic 0.5–99.5 percentile normalization from the existing external-patch pipeline.
- Calcification ROIs are clustered at 140 pixels and clusters require at least three ROIs.
- CBIS validation thresholds transfer without recalibration.
- INbreast is authorized only after frozen CBIS test completion under the same validation lock.

## Inference

- Window: 80×80 pixels; stride: 32 pixels, including the final border position.
- Candidate ranking and threshold locking use raw logits. Applying a float32 sigmoid is prohibited because it collapses distinct extreme-tail scores to exactly 1.0 at full-mammogram scale.
- Tissue eligibility: at least 25% of window pixels exceed intensity 5.
- NMS IoU: 0.30; component filter: existing `light` filter.
- Pre-NMS pool: highest 2048 window scores per mammogram.
- Retained post-filter candidates: 128 per mammogram.

The maximum endpoint is 4 FP/full mammogram. Retaining 128 candidates gives a 32-fold margin. Capping occurs only after 128 filter-passing candidates have been found within the top 2048 raw scores; lower raw scores cannot cross a higher locked threshold.

## Metrics

- A candidate hits a lesion when its 80×80 window overlaps at least one lesion-mask pixel.
- A candidate is a false positive only when it overlaps no lesion mask on that mammogram.
- Sensitivity is detected annotated lesions divided by all annotated lesions.
- Thresholds target 0.25, 0.5, 1, 2, and 4 FP/full mammogram.
- CPM is mean sensitivity over those five targets.

## Execution gate

1. `audit` verifies split disjointness and hashes all 15 checkpoints.
2. `validation` scores only CBIS validation and creates a protocol/checkpoint-hashed threshold lock.
3. `test` refuses missing locks and changed protocol or checkpoint hashes.
4. `inbreast` additionally requires a completed CBIS test result using the same lock.

The frozen CBIS full-mammogram claim requires a positive ASCR CPM delta over Real-only, at least four of five seed wins, and paired `p≤0.05`. Failure limits the paper to its existing patch-level evidence; it does not invalidate that result.
