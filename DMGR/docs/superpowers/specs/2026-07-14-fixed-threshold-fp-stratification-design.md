# Fixed-Threshold ASCR False-Positive Stratification Design

## Objective

Identify which visual patterns produce ASCR false positives on the frozen CBIS-DDSM test set without changing the detector, threshold, candidate filter, or NMS settings.

This experiment analyzes only the 1,136 lesion-free `256 x 256` normal test patches. It does not analyze non-lesion detections inside positive patches. Consequently, every retained detection is a false positive relative to the current test manifest.

## Locked Evaluation Inputs

- Normal test manifest: `/root/autodl-tmp/dmgr-data/patches-test-v1/patch_manifest.csv`
- Model runs: ASCR checkpoints for seeds 9201 through 9205 under `/root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1`
- Threshold source: the ASCR normal-validation threshold at the predeclared `1 FP/image` operating point for the matching seed
- Threshold file: `/root/autodl-tmp/dmgr-data/reports/froc/augmentation_baselines_v1/froc_metrics.csv`
- Step 2 reproduction reference: `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_per_seed.csv`
- Crop size: 80 pixels
- Sliding-window stride: 32 pixels
- NMS IoU: 0.3
- Component filter: `light`
- Evaluation unit: one lesion-free `256 x 256` test patch

The reported FP/image value therefore means false positives per evaluated `256 x 256` patch, not false positives per original full mammogram.

## Scope

The experiment will:

1. score the normal test patches with each of the five ASCR models;
2. retain candidates at or above that seed's locked ASCR validation threshold;
3. export candidate coordinates, scores, source metadata, and reproducible appearance descriptors;
4. save the corresponding `80 x 80` candidate crops;
5. merge identical spatial candidates across seeds to measure detector consensus;
6. create context images and contact sheets for manual review;
7. create an annotation template for reviewer-assigned visual categories;
8. verify that exported candidate counts reproduce the fixed-threshold FP/image results from Step 2.

The experiment will not:

- retrain or modify a detector;
- select a new threshold from the test data;
- modify NMS or the component filter;
- assign anatomy labels from image heuristics alone;
- claim full-mammogram false-positive rates;
- include candidates from positive test patches.

## Data Flow

For every seed, the exporter loads the seed-specific validation threshold and ASCR checkpoint. It applies the existing FROC sliding-window scorer, light component filter, and NMS implementation to all normal test patches. Candidates with scores greater than or equal to the locked threshold are emitted as false-positive records.

Each record includes:

- seed and locked threshold;
- patch ID, patient ID, source image path, breast density, laterality, and view;
- candidate score and `left`, `top`, `right`, `bottom` coordinates within the `256 x 256` patch;
- coordinates in the original mammogram, computed from the patch origin and candidate location;
- mean intensity, intensity standard deviation, maximum intensity, and selected intensity percentiles;
- Laplacian variance and high-frequency energy;
- bright-component count, largest bright-component area, and candidate-to-patch-edge distance;
- paths to the exported crop and context image where applicable.

## Cross-Seed Consensus

An exact candidate key consists of the normal patch path and the four sliding-window coordinates. Records sharing this key are merged across seeds.

The consensus table reports:

- number of seeds detecting the candidate (`seed_consensus`, 1 through 5);
- detecting seed list;
- mean and maximum raw score;
- mean normalized threshold margin, where each seed's margin is normalized by the remaining score range above its threshold;
- the appearance descriptors and test-manifest metadata.

Exact coordinate matching is intentional because all models use the same crop size and stride. No post-hoc spatial tolerance will be introduced in the first analysis.

## Review Artifacts

All false-positive crops are saved for audit. Context images are produced for the highest-priority consensus candidates, ranked first by `seed_consensus` and then by normalized threshold margin. Each context image shows the full `256 x 256` patch with the `80 x 80` candidate box overlaid.

Contact sheets will display the context image, consensus count, score summary, density, and view. The annotation template will contain one row per reviewed consensus candidate and blank columns for:

- `visual_category`;
- `review_confidence`;
- `review_notes`.

The initial manual category vocabulary is:

- overlapping parenchyma;
- vessel-like linear structure;
- isolated bright focus;
- tissue or patch boundary;
- acquisition artifact;
- low-contrast texture;
- other;
- uncertain.

These labels are reviewer assignments. Numeric descriptors may support review but cannot determine the semantic label.

## Output Layout

The default output directory is:

`/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal`

It contains:

- `false_positive_candidates.csv`: every seed-level false-positive candidate;
- `consensus_false_positives.csv`: spatial candidates merged across seeds;
- `false_positive_summary_by_seed.csv`: counts and FP/image by seed;
- `false_positive_summary_by_density_view.csv`: descriptive counts stratified by density and view;
- `annotation_template.csv`: high-priority consensus candidates awaiting manual labels;
- `crops/`: all `80 x 80` false-positive crops;
- `contexts/`: ranked `256 x 256` context overlays;
- `contact_sheets/`: paginated review sheets;
- `config.json`: complete input paths and locked evaluation settings.

## Integrity Checks

The exporter must stop with a clear error if:

- the threshold table does not contain exactly one ASCR normal-validation threshold at `1 FP/image` for each seed;
- any ASCR checkpoint is missing;
- the normal manifest does not contain exactly 1,136 global test patches;
- a source patch is not `256 x 256`;
- an output directory already contains files unless overwrite is explicitly requested;
- an exported candidate lies outside its source patch.

After scoring, the exporter compares each seed's candidate count divided by 1,136 with the Step 2 `normal_fp_per_image` value. The difference must be below a numerical tolerance of `1e-6`. This check detects threshold, filter, NMS, and manifest drift.

## Testing and Verification

Unit tests will cover:

- seed-specific threshold extraction and duplicate rejection;
- exact cross-seed candidate aggregation;
- normalized threshold-margin calculation;
- coordinate conversion from patch space to source-mammogram space;
- deterministic ranking of consensus candidates;
- FP/image reproduction checks.

A small CPU smoke test will use synthetic patches and a minimal checkpoint fixture to verify output schemas and image artifacts. The final experiment will run on CUDA and will be accepted only if all five per-seed FP/image values reproduce Step 2.

## Interpretation Rule

The main output is a descriptive mechanism audit. A visual category is considered a recurring ASCR failure mode only when it is supported by manually reviewed candidates and reported with both candidate counts and unique patch counts. Cross-seed consensus indicates reproducibility of a false-positive location; it does not establish that ASCR is worse than another augmentation method.
