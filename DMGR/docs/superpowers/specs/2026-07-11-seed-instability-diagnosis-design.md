# Seed Instability Diagnosis Design

## Objective

Identify which randomized component of downstream patch-classifier training causes the large cross-seed variation in external INbreast performance, and determine whether that sensitivity is specific to ASCR or shared by Simple Insert.

This experiment diagnoses variance. It does not change the ASCR generator, regenerate synthetic samples, tune preprocessing against INbreast, or use INbreast to choose a checkpoint or threshold.

## Existing Evidence

The three existing runs use the same patient split, hyperparameters, ASCR manifest, and first 66 synthetic samples. However, the single training seed jointly controls four randomized components:

1. model parameter initialization;
2. weighted-sampler draw order;
3. online augmentation;
4. crop locations for real training negatives.

The seed-9103 ASCR classifier is more confident on both classes than the other runs. Its CBIS validation positive mean probability is 0.9398, its negative mean probability is 0.0631, and its false-positive rate at 0.5 is 0.0313. It has the best external INbreast CPM but the worst CBIS validation average precision of the three seeds. This pattern motivates separating calibration and decision-boundary drift from genuine feature improvement.

## Experimental Factors

The downstream training interface will expose four independent seeds while preserving the current `--seed` behavior as the default:

- `model_seed`: model initialization and deterministic framework seeding;
- `sampler_seed`: `WeightedRandomSampler` draws;
- `augmentation_seed`: per-sample online augmentation;
- `negative_crop_seed`: real training-negative crop coordinates.

If an individual seed is omitted, it inherits `--seed`. Existing commands must therefore reproduce their current configuration without changes.

## Controlled Matrix

Use 9101 as the reference value. Run one reference configuration and change one factor at a time to 9102 or 9103:

| Configuration | Model | Sampler | Augmentation | Negative crop |
|---|---:|---:|---:|---:|
| reference | 9101 | 9101 | 9101 | 9101 |
| model-9102 | 9102 | 9101 | 9101 | 9101 |
| model-9103 | 9103 | 9101 | 9101 | 9101 |
| sampler-9102 | 9101 | 9102 | 9101 | 9101 |
| sampler-9103 | 9101 | 9103 | 9101 | 9101 |
| augmentation-9102 | 9101 | 9101 | 9102 | 9101 |
| augmentation-9103 | 9101 | 9101 | 9103 | 9101 |
| crop-9102 | 9101 | 9101 | 9101 | 9102 |
| crop-9103 | 9101 | 9101 | 9101 | 9103 |

Train both `ascr` and `simple_insert` for every configuration. This produces 18 small 800-step classifier fits. Real training data, validation data, synthetic manifests, synthetic limit, optimizer, learning rate, augmentation magnitude, and training duration remain fixed.

The one-factor-at-a-time matrix measures local sensitivity around seed 9101. It is a causal diagnostic for these exact seed choices, not a complete variance-components estimate over all possible random seeds.

## Evaluation Protocol

### Training and CBIS validation

Record for each fit:

- logged training loss and batch accuracy;
- validation AUC and average precision;
- sensitivity at fixed validation FPR;
- positive and negative probability distributions;
- false-positive rate at threshold 0.5.

### CBIS domain-internal detection

Use the existing FROC protocol and CBIS validation-normal calibration. Report:

- CPM over FP targets 0.25, 0.5, 1, 2, and 4;
- sensitivity at each FP target;
- achieved FP/image.

### INbreast external detection

Apply each fitted classifier zero-shot to the existing INbreast lesion and normal patches. Reuse only its CBIS-derived thresholds. Report:

- external CPM at the same five CBIS FP targets;
- sensitivity at each target;
- achieved INbreast normal FP/image;
- lesion-score and normal-score distributions.

No INbreast result may select a seed, checkpoint, preprocessing transform, threshold, or hyperparameter.

## Attribution Analysis

For each factor and method, calculate the change from the shared reference configuration for every primary metric. Summarize the two alternate values by their signed changes, absolute range, and standard deviation. Bootstrap patients within each evaluation dataset to attach 95% confidence intervals to CPM and achieved FP/image where patient identifiers are available.

A factor is a plausible primary variance source when both conditions hold:

1. changing only that factor reproduces a material shift in external CPM or external normal FP/image;
2. the direction is supported by corresponding changes in score distributions or CBIS validation behavior.

The instability is ASCR-specific only if ASCR changes materially more than the paired Simple Insert fits under the same factor intervention. If both methods move together, attribute the effect to the downstream classifier or domain shift rather than ASCR augmentation.

Because only two alternate values are tested per factor, results will be described as sensitivity evidence rather than formal ANOVA variance decomposition. No paired significance test with only two contrasts will be treated as confirmatory.

## Outputs

The diagnostic will create a new report directory containing:

- the full 9-configuration matrix and resolved seeds;
- one directory per configuration with ASCR and Simple Insert artifacts;
- combined training and validation metrics;
- CBIS and INbreast FROC details;
- factor-wise delta tables;
- patient-bootstrap confidence intervals;
- a concise Markdown report stating the supported and unsupported causes.

Existing runs and reports remain unchanged.

## Verification

Automated tests must verify:

- omitted component seeds inherit `--seed`;
- each component seed controls only its intended random source;
- the reference configuration reproduces the legacy record selection and deterministic CPU behavior;
- the matrix contains exactly nine unique configurations;
- analysis pairs ASCR and Simple Insert within the same configuration;
- INbreast thresholds originate only from CBIS validation normals.

Before running the full matrix, execute one short smoke configuration. Before reporting conclusions, run the relevant test suite, `git diff --check`, and validate that all 18 expected model artifacts and evaluation rows exist.

## Interpretation Boundaries

This design can locate sensitivity within downstream classifier training. It cannot prove that ASCR generation itself is stable across generator seeds because all fits reuse one fixed ASCR synthetic manifest. Generator-seed stability, if needed later, requires a separate experiment with independently generated ASCR sample sets.
