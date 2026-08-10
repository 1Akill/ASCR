# Step 1 — Decompose the novelty

Timestamp: 2026-08-03T11:34:14Z

## Inferred inputs

- **Research problem:** Generate mammographic microcalcification-positive patches
  that improve patient-disjoint lesion detection under a frozen FROC protocol,
  while preserving background anatomy and controlling false positives during
  transfer from CBIS-DDSM to INbreast and VinDr-Mammo.
- **Claimed novelty:** ASCR combines separate mammographic anatomy and local
  microcalcification diffusion priors during sampling through support-constrained
  score/predicted-$x_0$ rectification, then calibrates lesion/carrier strength to
  a real-reference conditional distribution and evaluates the resulting
  augmentation with locked five-seed downstream detection.

## Four atomic axes

1. **Problem framing:** Synthetic positive-patch generation is judged primarily
   by patient-disjoint microcalcification FROC utility, not only by image realism;
   the main unit is a 256×256 evaluation patch with sensitivity averaged at
   0.25, 0.5, 1, 2, and 4 FP per patch. External threshold transfer and realized
   false-positive burden are reported separately.
2. **Core mechanism:** A Global anatomy DDPM and a Local lesion DDPM are coupled
   during reverse sampling. Lesion-support gradient rectification acts on the
   Global predicted clean image using contrast, intensity/DC, component and
   boundary terms with exact support-exterior preservation. The current v3
   development reference removes sparse-HF, uses a balanced conditional residual
   strength distribution whose adaptive component is solved against CBIS-train
   real references, and feeds a fixed 13-feature HistGradientBoosting candidate
   reducer with alpha=4.
3. **Key insight:** Generic visual fidelity is not a sufficient target for
   microcalcification augmentation. Separating anatomy from lesion texture,
   restricting edits to the lesion support, and matching residual strength to
   real lesion statistics can improve detector utility even when global FID/FRD
   or mask filling metrics are not best.
4. **Application domain:** Grayscale mammography, specifically patch-level
   microcalcification synthesis and candidate detection on CBIS-DDSM with
   supporting transfer to INbreast and VinDr-Mammo. Current evidence does not
   establish full-mammogram clinical detection.

## Evidence tracks kept separate

- **Frozen single-stage reference:** repaired ASCR CPM 0.62429±0.01535 versus
  Real-only 0.53620±0.03321 and LeFusion 0.62663±0.03032 under the harmonized
  frozen CBIS protocol.
- **Current fixed two-stage development reference:** real-reference v3 CPM
  0.87636±0.00517 on the CBIS patient holdout. External fixed-threshold averages
  are not dataset-internal CPM and the configuration lacks a new untouched
  patient cohort.

These tracks are not pooled when scoring experimental strength.
