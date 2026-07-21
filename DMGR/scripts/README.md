# Scripts Index

This directory contains compatibility command-line wrappers for the current
CBIS-DDSM implementation workspace.

The canonical implementations now live under `dmgr_medical/`, especially
`dmgr_medical/evaluation/` and `dmgr_medical/ascr_pipeline.py`.

The wrappers are grouped by use, not by history.

## Stable Mainline Entry Points

- `build_cbis_manifest.py`: build the UID-resolved CBIS-DDSM calcification manifest.
- `generate_cbis_patches.py`: generate raw grayscale global anatomy and local lesion training patches.
- `export_fixed_threshold_false_positives.py`: export ASCR false positives at locked validation thresholds from lesion-free 256x256 test patches; its FP/image unit is one evaluated patch, not one full mammogram.
- `run_full_mammogram_evaluation.py`: staged audit, CBIS validation lock, frozen CBIS test, and INbreast evaluation using FP per complete mammogram; no model training is allowed.
- `build_real_lesion_level_patches.py`: build real 256x256 lesion-level patches from the manifest.
- `build_vindr_external_patches.py`: generate and hash-lock the pre-evaluation
  VinDr 256x256 positive/normal external manifests; it does not run models.
- `train_diffusion.py`: train a single-channel Global or Local diffusion branch.
- `sample_medical.py`: generate reproducible grayscale medical-image samples from EMA weights.
- `sample_global_local_rectified.py`: wrapper for `dmgr_medical.ascr_pipeline`.
- `run_rectification_config.py`: run a versioned trajectory-rectification sampling config.
- `compose_synthetic_dataset.py`: compose Global backgrounds and Local lesions into synthetic patches.
- `reject_generated_samples.py`: filter generated samples with nearest-neighbor and duplicate rejection.
- `evaluate_generation.py`: wrapper for `dmgr_medical.evaluation.generation`.
- `evaluate_composites.py`: evaluate composed Global-Local synthetic samples.
- `train_downstream_patch_classifier.py`: compatibility CLI for downstream
  patch classifiers and augmentation groups; reusable implementation lives in
  `dmgr_medical/downstream/`.
- `evaluate_froc.py`: wrapper for `dmgr_medical.evaluation.froc`.

## Generative Baselines

- `train_spade_lesion_generator.py`: train the mask-conditioned SPADE baseline.
- `generate_spade_dataset.py`: generate the fixed SPADE comparison set.
- `train_ddpm_inpainting.py`: train the mask-conditioned pixel DDPM baseline.
- `generate_ddpm_inpainting_dataset.py`: generate the fixed DDPM comparison set.
- `build_poisson_blending.py`: build the Poisson blending comparison set.

## Experiment Workflows

These scripts reproduce bounded ablations. They are not new library APIs.
Check `../experiments/registry.csv` before running them.

- `run_seed_instability_matrix.py` / `analyze_seed_instability.py`
- `run_hard_negative_experiment.py` / `analyze_hard_negative_experiment.py`
- `run_mixed_hard_negative_experiment.py` / `analyze_mixed_hard_negative_experiment.py`
- `run_signal_gray_experiment.py` / `analyze_signal_gray_experiment.py`
- `run_gray_ablation_experiment.py`
- `run_gray_shrink_experiment.py`
- `run_paired_ascr_experiment.py`: generate Paired-ASCR ring counterfactuals and run the lambda-zero controlled comparison; only smoke and single-seed validation stages are allowed.
- `evaluate_paired_ascr_gate.py`: compare the center configuration with canonical ASCR on CBIS validation and apply canonical ASCR's locked 1 FP/patch thresholds to all groups.
- `run_paired_ascr_grid.py`: run the locked 3 x 3 x 4 hyperparameter grid over five seeds with resumable artifacts; it has no frozen-test or external-data arguments.
- `evaluate_paired_ascr_grid.py`: cache candidate-level CBIS-validation evaluation for all 180 grid models, apply the canonical ASCR threshold, enforce the preregistered selection rule, and write a checkpoint-hashed selection lock.
- `evaluate_locked_paired_ascr_frozen.py`: verify the selection lock and run the single authorized frozen CBIS evaluation, including canonical FROC and fixed-validation-threshold comparisons; it has no INbreast input.
- `generate_paired_ascr_counterfactuals.py`: construct provenance-checked `x_base/x_low` pairs with ring-only PGD.
- `train_paired_ascr.py`: train `paired_lambda0` and `paired_ascr` with synchronized augmentation and the attraction-margin loss.
- `run_paired_ascr_bnlocked_diagnostic.py`: run the v2 two-condition diagnostic where the low counterfactual branch retains gradients but cannot update BatchNorm running statistics.

## Data And Calibration Utilities

- `build_hard_negative_manifests.py`: create deterministic multi-crop and hard-negative manifests.
- `calibrate_ascr_signal.py`: calibrate ASCR lesion signal using CBIS-train statistics.
- `stratify_synthetic_by_drift.py`: stratify synthetic samples for diagnostics.

## Analysis And Audits

- `compare_local_morphology.py`: compare real and generated Local bright-spot morphology.
- `diagnose_generation_readiness.py`: run no-GPU diagnostics before medical generation experiments.
- `evaluate_weak_detection.py`: wrapper for `dmgr_medical.evaluation.weak_detection`.
- `audit_split_leakage.py`: wrapper for `dmgr_medical.evaluation.split_leakage`.
- `evaluate_ascr_final_generation_metrics.py`: compute FRDv1, descriptive CleanFID,
  lesion IoU, component recall and mask spill on the locked 66-pair local-crop
  protocol.
- `bootstrap_frozen_cbis_by_patient.py`: resample frozen CBIS patients as intact
  clusters and report conditional patient-bootstrap intervals for repaired ASCR
  CPM differences.
- `analyze_vindr_external.py`: validate the six-method locked VinDr transfer,
  exclude duplicate directory aliases, compute paired statistics, and hash the
  30 included checkpoints and evaluation inputs.
- `bootstrap_vindr_by_study.py`: resample the 54 positive and 200 normal VinDr
  studies as intact clusters for conditional CPM and normal-FP intervals.
- `build_final_provenance_v2.py`: extend the immutable provenance v1 bundle by
  hash with the frozen VinDr inputs, 30 checkpoints, raw evaluation, bootstrap,
  reports, and implementation sources.

## Internal Helper

- `_bootstrap.py`: make repository-local packages importable when running scripts directly.

## Notes

- The current research positioning lives in `../docs/research_positioning_v1/`.
- Downstream training responsibilities and compatibility guarantees are
  documented in `../../docs/engineering/ARCHITECTURE.md`.
- Script classification may change as the mainline changes, but the wrappers stay in this directory.
