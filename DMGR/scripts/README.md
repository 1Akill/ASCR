# Scripts Index

This directory contains the command-line entry points for the current CBIS-DDSM
implementation workspace.

The scripts are grouped by use, not by history.

## Mainline Entry Points

- `build_cbis_manifest.py`: build the UID-resolved CBIS-DDSM calcification manifest.
- `generate_cbis_patches.py`: generate raw grayscale global anatomy and local lesion training patches.
- `build_real_lesion_level_patches.py`: build real 256x256 lesion-level patches from the manifest.
- `train_diffusion.py`: train a single-channel Global or Local diffusion branch.
- `sample_medical.py`: generate reproducible grayscale medical-image samples from EMA weights.
- `sample_global_local_rectified.py`: run the trajectory-level Global/Local rectified synthesis pilot.
- `run_rectification_config.py`: run a versioned trajectory-rectification sampling config.
- `compose_synthetic_dataset.py`: compose Global backgrounds and Local lesions into synthetic patches.
- `reject_generated_samples.py`: filter generated samples with nearest-neighbor and duplicate rejection.
- `evaluate_generation.py`: evaluate Global and Local generated medical-image patches.
- `evaluate_composites.py`: evaluate composed Global-Local synthetic samples.
- `train_downstream_patch_classifier.py`: run the fixed downstream patch-classification sanity experiment.
- `evaluate_froc.py`: evaluate weak detectors with NMS-based FROC and fixed-FP sensitivity.

## Analysis And Audits

- `compare_local_morphology.py`: compare real and generated Local bright-spot morphology.
- `diagnose_generation_readiness.py`: run no-GPU diagnostics before medical generation experiments.
- `evaluate_weak_detection.py`: evaluate 80x80 patch classifiers as weak detectors on 256x256 patches.
- `audit_split_leakage.py`: audit patient split leakage and validation-only experiment selection.
- `audit_trajectory_cleanup.py`: audit trajectory final-cleanup effects and boundary-ring definitions.
- `summarize_trajectory_rectification.py`: summarize trajectory-level rectification composite-quality sweeps.
- `apply_calc_specific_consistency.py`: materialize calc-specific consistency variants from an A0 manifest.

## Internal Helper

- `_bootstrap.py`: make repository-local packages importable when running scripts directly.

## Notes

- The current research positioning lives in `../docs/research_positioning_v1/`.
- The archived PCB/demo line lives in `../archive/DMGR_legacy_20260705/`.
- Script classification may change as the mainline changes, but the files stay in this directory.

