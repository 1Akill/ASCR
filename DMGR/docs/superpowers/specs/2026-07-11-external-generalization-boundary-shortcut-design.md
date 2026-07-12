# External Generalization and Boundary Shortcut Design

## Scope

Evaluate whether CBIS-DDSM detectors trained with ASCR generalize better than detectors trained with simple insertion, without using INbreast for training, threshold calibration, or model selection. In parallel, test whether detectors rely on lesion-adjacent boundary cues after the lesion core is removed or the surrounding ring is perturbed.

## External dataset

- Source: INbreast Release 1.0, acquired through the `tommyngx/inbreast2012` Kaggle mirror.
- Original citation: Moreira et al., *INbreast*, Academic Radiology (2012), DOI `10.1016/j.acra.2011.09.014`.
- Inputs: 410 DICOM images, `INbreast.csv`, and Apple-plist XML annotations.
- The external set is evaluation-only. No INbreast statistic may choose a model, threshold, crop rule, or perturbation parameter after results are inspected.

## External lesion-patch protocol

1. Decode DICOM pixels with modality transforms and MONOCHROME1 inversion when required.
2. Convert each image to a reproducible 8-bit analysis image using a fixed percentile window (`0.5`, `99.5`) computed inside non-zero breast pixels.
3. Parse `Calcification` and `Calcifications` XML ROIs. Convert polygon annotations and single-point annotations to a binary point/component mask.
4. Cluster calcification ROI centers with a fixed connected-distance rule in native pixels. Each cluster becomes one lesion object.
5. Extract a 256×256 patch centred on each cluster, padding at image boundaries. Export the cluster mask in the same patch coordinates.
6. Export deterministic 256×256 normal patches from images with no calcification annotations. Normal patches must lie inside breast tissue and must not overlap any annotated ROI.
7. Use existing CBIS-trained checkpoints unchanged. Thresholds are calibrated only with the existing CBIS validation normal manifest. INbreast contributes positive and normal evaluation images only.
8. Report CPM over `{0.25, 0.5, 1, 2, 4}` FP/image, per seed and group, plus domain drop relative to CBIS validation CPM.

This is an external lesion-patch validation, not a full-mammogram detector benchmark.

## Boundary shortcut protocol

For each lesion patch and binary lesion mask, generate two deterministic interventions:

- `core_removed`: fill the lesion mask from a local annulus using deterministic Telea inpainting. The surrounding ring remains unchanged.
- `ring_perturbed`: preserve the lesion core and replace only an annulus around the lesion with a Gaussian-blurred, local-intensity-matched version.

Run frozen `real_only`, `simple_insert`, and `ascr` checkpoints on original and intervened patches.

Metrics:

- `core_residual = sigmoid(logit_core_removed) / max(sigmoid(logit_original), eps)`.
- `ring_drop = sigmoid(logit_original) - sigmoid(logit_ring_perturbed)`.
- Per-seed paired means, bootstrap confidence intervals, and group contrasts.

Evaluate the interventions on real CBIS lesion patches, simple-insert synthetic patches, and ASCR synthetic patches. Synthetic-source results diagnose shortcut availability; real-lesion results diagnose whether the learned shortcut transfers to real data.

## Success criteria

- External CPM: ASCR minus simple insertion is at least `+0.03` with at least two of three seeds positive, or ASCR domain drop is at least `0.03` smaller.
- Internal non-inferiority: ASCR remains within `-0.02` CPM of simple insertion on the frozen CBIS protocol.
- Boundary evidence: simple-insert detectors have larger core residual or ring drop than ASCR detectors with a consistent seed direction.

## Failure handling

- Reject DICOM/XML pairs with missing coordinates, incompatible dimensions, or unreadable pixels and list them in an audit CSV.
- Do not silently reinterpret non-calcification ROI names as calcifications.
- Do not tune clustering distance or perturbation width from downstream results.
- Report all dataset counts before running detectors.

