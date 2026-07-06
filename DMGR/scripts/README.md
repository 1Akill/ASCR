# Scripts Index

This directory contains compatibility command-line wrappers for the current
CBIS-DDSM implementation workspace.

The canonical implementations now live under `dmgr_medical/`, especially
`dmgr_medical/evaluation/` and `dmgr_medical/ascr_pipeline.py`.

The wrappers are grouped by use, not by history.

## Mainline Entry Points

- `build_cbis_manifest.py`: build the UID-resolved CBIS-DDSM calcification manifest.
- `generate_cbis_patches.py`: generate raw grayscale global anatomy and local lesion training patches.
- `build_real_lesion_level_patches.py`: build real 256x256 lesion-level patches from the manifest.
- `train_diffusion.py`: train a single-channel Global or Local diffusion branch.
- `sample_medical.py`: generate reproducible grayscale medical-image samples from EMA weights.
- `sample_global_local_rectified.py`: wrapper for `dmgr_medical.ascr_pipeline`.
- `run_rectification_config.py`: run a versioned trajectory-rectification sampling config.
- `compose_synthetic_dataset.py`: compose Global backgrounds and Local lesions into synthetic patches.
- `reject_generated_samples.py`: filter generated samples with nearest-neighbor and duplicate rejection.
- `evaluate_generation.py`: wrapper for `dmgr_medical.evaluation.generation`.
- `evaluate_composites.py`: evaluate composed Global-Local synthetic samples.
- `train_downstream_patch_classifier.py`: run the fixed downstream patch-classification sanity experiment.
- `evaluate_froc.py`: wrapper for `dmgr_medical.evaluation.froc`.

## Analysis And Audits

- `compare_local_morphology.py`: compare real and generated Local bright-spot morphology.
- `diagnose_generation_readiness.py`: run no-GPU diagnostics before medical generation experiments.
- `evaluate_weak_detection.py`: wrapper for `dmgr_medical.evaluation.weak_detection`.
- `audit_split_leakage.py`: wrapper for `dmgr_medical.evaluation.split_leakage`.

## Internal Helper

- `_bootstrap.py`: make repository-local packages importable when running scripts directly.

## Notes

- The current research positioning lives in `../docs/research_positioning_v1/`.
- Script classification may change as the mainline changes, but the wrappers stay in this directory.
