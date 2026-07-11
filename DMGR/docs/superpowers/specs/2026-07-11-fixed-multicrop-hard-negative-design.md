# Fixed Multi-Crop and Hard-Negative Training Design

## Objective

Increase mean zero-shot INbreast CPM for the ASCR-augmented downstream classifier by reducing its dependence on a single randomly selected CBIS training-negative crop.

The experiment changes only the downstream negative training set. ASCR synthetic samples, positive training samples, model architecture, optimizer, augmentation magnitudes, and external evaluation protocol remain fixed.

## Data Boundary

Hard negatives are mined only from CBIS training-normal global patches. CBIS validation images and all INbreast images are excluded from candidate generation, scoring, selection, and parameter choice.

The mining detector is a frozen three-model Real-only ensemble from downstream seeds 9101, 9102, and 9103. It is independent of ASCR and Simple Insert synthetic positives. Candidate scores are the arithmetic mean of the three predicted lesion probabilities.

## Candidate Generation

For every CBIS training-normal 256-by-256 global patch, generate exactly 16 deterministic 80-by-80 candidate crops on a four-by-four grid. Grid coordinates include both image boundaries and are evenly spaced along each axis. For nonstandard dimensions, compute the same four evenly spaced integer coordinates over `[0, dimension - 80]`.

Each candidate record contains:

- `sample_id` unique across image and crop coordinates;
- source global `image_path` and source `patch_id`;
- `patient_id` when available;
- `crop_top`, `crop_left`, and `crop_size=80`;
- `candidate_index` from 0 through 15;
- ensemble probability after scoring.

Generation fails if any source row is not a CBIS training-normal global patch or is smaller than 80-by-80.

## Fixed Multi-Crop Selection

Select four candidates per source image using candidate indices 0, 5, 10, and 15. These correspond to the diagonal grid positions from upper-left to lower-right and provide deterministic spatial coverage without detector feedback.

This manifest is the fixed multi-crop control.

## Hard-Negative Selection

Rank the 16 candidates within each source image by descending Real-only ensemble probability. Select the top four. Break probability ties by ascending `candidate_index`.

The selected manifest records the rank and ensemble probability. The selection is computed once and reused by every model seed.

## Trainer Interface

Add an optional `--negative-crop-manifest` argument to `train_downstream_patch_classifier.py`.

When omitted, existing single-crop behavior remains unchanged. When provided, the trainer reads exact crop coordinates from the manifest and does not use `negative_crop_seed` to construct training negatives. Validation negatives remain the existing centered CBIS validation crops and can never be replaced by the training-negative manifest.

The trainer validates that:

- all required columns exist;
- sample IDs are unique;
- crop size equals the configured image size;
- every crop lies inside its source image;
- the manifest contains training negatives only;
- no validation patient or validation patch ID is present.

## Controlled Experiment

Train the following three ASCR conditions:

1. `ascr_single_crop`: current fixed one-crop protocol using `negative_crop_seed=9101`;
2. `ascr_fixed_multicrop`: fixed candidates 0, 5, 10, and 15 per training-normal image;
3. `ascr_hard_negative`: top-four Real-only ensemble candidates per training-normal image.

Use model seeds 9201, 9202, 9203, 9204, and 9205. Fix sampler seed and augmentation seed to 9101 for all 15 fits. Use 66 ASCR synthetic positives and 800 training steps.

The changed negative pool increases from one to four records per source image, but `WeightedRandomSampler` and fixed 800-step budget keep the number of optimizer samples and class balance constant. The intervention therefore changes negative diversity, not the number of gradient steps.

## Evaluation

Use the existing FROC protocol:

- calibrate thresholds only on CBIS validation normals;
- report CBIS lesion CPM;
- report INbreast lesion CPM;
- report achieved INbreast normal FP/image;
- use FP targets 0.25, 0.5, 1, 2, and 4;
- preserve per-seed pairing across the three conditions.

Primary success criterion:

- `ascr_hard_negative` improves mean INbreast CPM over `ascr_single_crop`.

Required safety criteria:

- improvement occurs in at least three of five paired model seeds;
- mean achieved INbreast normal FP/image does not increase;
- mean CBIS CPM does not decrease by more than 0.02.

`ascr_fixed_multicrop` separates the benefit of additional background diversity from detector-aware hard-negative selection. If both multi-crop conditions improve similarly, attribute the gain to negative diversity rather than hard mining.

## Outputs

The workflow produces:

- full 16-candidate manifest with ensemble scores;
- fixed four-crop manifest;
- hard-negative top-four manifest;
- candidate and selected-score distribution summaries;
- 15 downstream model checkpoints;
- combined CBIS and INbreast FROC outputs;
- paired per-seed delta table and Markdown report.

All outputs use new directories and do not overwrite the existing seed-instability experiment.

## Verification

Automated tests cover deterministic grid coordinates, exact four-per-image selection, tie-breaking, ensemble averaging, split-leakage rejection, manifest crop bounds, legacy trainer behavior, and validation-negative invariance.

Before formal training, run a two-step smoke fit for each of the three conditions. Final verification requires 15 checkpoints, complete three-condition by five-seed FROC rows, `git diff --check`, and the full pytest suite.

## Interpretation Boundary

This experiment can establish whether fixed background diversity or Real-only hard-negative mining improves ASCR downstream generalization. It does not modify or validate the ASCR generator itself, and it does not use INbreast for tuning.
