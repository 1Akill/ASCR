# ASCR Signal Calibration and Gray-Domain Robustness Design

## Objective

Run two sequential, leakage-safe interventions intended to improve mean zero-shot INbreast CPM: first match ASCR lesion-frequency strength to real CBIS training lesions, then add stronger gray-domain augmentation to the calibrated condition.

## Evidence and Direction

Using only CBIS local training lesions, the mean top-k positive high-frequency response is approximately 0.0324. The current ASCR manifest has a mean of approximately 0.1294. ASCR therefore contains overly sharp sparse responses rather than uniformly weak peaks. Earlier broad-contrast diagnostics do not contradict this: sparse peaks can be too strong while the wider lesion support remains weak.

The intervention will match the sparse high-frequency distribution instead of globally brightening lesions.

## Signal Score

For an image and lesion mask:

1. normalize uint8 intensity to `[0,1]`;
2. compute a Gaussian low-pass image with sigma 1.2;
3. compute positive residual `max(image - lowpass, 0)`;
4. retain residuals inside the lesion mask;
5. average the largest `k` residuals, where `k=clip(round(mask_area*0.01), 8, 64)` and never exceeds the available mask pixels.

The CBIS reference distribution uses only rows with `kind=local` and `split=train`. No CBIS validation or INbreast sample contributes.

## Empirical Quantile Calibration

Rank all ASCR samples by their original signal score. A sample at empirical quantile `q` receives the CBIS-train signal target at quantile `q`. This preserves low/mid/high signal strata while matching the overall distribution.

For each ASCR 80-by-80 injection crop:

- compute its Gaussian low-pass and residual;
- calculate gain `target_score / original_score`, clipped to `[0.10, 2.00]`;
- replace the crop with `lowpass + gain * residual`;
- blend the calibrated crop with the original using the existing alpha mask;
- leave every pixel outside the alpha mask unchanged;
- clip to uint8 and write a new image.

Masks and crop coordinates remain unchanged. The output manifest adds original score, target score, calibrated score, empirical stratum (`low`, `mid`, `high`), and applied gain.

## Gray-Domain Robustness

The calibrated condition receives a stronger but fixed training augmentation policy:

- contrast range: ±0.20;
- normalized intensity shift: ±0.10;
- Gaussian noise standard deviation: 0.03;
- gamma sampled log-uniformly from `[0.70, 1.40]`;
- existing translation and horizontal flip remain enabled.

The standard calibrated condition retains the current contrast 0.08, shift 0.04, noise 0.015, and gamma 1.0. Validation and evaluation images are never augmented.

## Conditions and Training

Train three paired conditions with model seeds 9201–9205:

1. `ascr_baseline`: current ASCR manifest and current augmentation;
2. `ascr_signal_calibrated`: calibrated manifest and current augmentation;
3. `ascr_calibrated_gray_robust`: calibrated manifest and robust gray augmentation.

Use 66 synthetic positives, 800 steps, batch size 64, sampler seed 9101, augmentation seed 9101, and negative-crop seed 9101. Use the existing WeightedRandomSampler protocol; do not use mixed hard-negative mode.

## Evaluation

Calibrate thresholds only on CBIS validation normals and evaluate CBIS lesion CPM, INbreast lesion CPM, and achieved INbreast normal FP/image at targets 0.25, 0.5, 1, 2, and 4.

Signal calibration passes if relative to baseline it has higher mean INbreast CPM, at least three paired wins, no higher mean INbreast FP/image, and CBIS CPM loss no worse than 0.02.

Gray robustness passes if relative to standard signal calibration it meets the same criteria. Results are reported even if the signal stage fails; gray augmentation is evaluated as a separate mechanism and not chosen using INbreast.

## Outputs and Verification

Produce the calibrated image directory and manifest, score audit tables, 15 checkpoints, combined FROC outputs, per-seed paired deltas for both stages, and a Markdown report.

Tests cover score computation, quantile mapping, support-exterior preservation, gamma determinism, disabled-gamma legacy behavior, 15-run completeness, paired analysis, and no evaluation augmentation. Run a two-step smoke before formal training and run the full test suite after results are generated.

## Interpretation Boundary

This experiment calibrates existing generated images and training photometry. It does not retrain the ASCR generator, use INbreast for parameter selection, or claim that empirical signal matching recovers every aspect of real calcification morphology.
