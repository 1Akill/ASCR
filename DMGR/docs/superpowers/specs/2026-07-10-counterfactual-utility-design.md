# Counterfactual Utility Design

## Scope

Score frozen ASCR intervention pairs using real-only patch-classifier checkpoints and select a stratified synthetic subset. Baseline training and pair loss remain out of scope.

## Data Flow

Each manifest row supplies `image_path` (`x_plus`), `background_path` (`x_minus`), `mask_path`, `sample_id`, and `patient_id`. The scoring CLI binds rows to a supplied fold column and requires an explicit `FOLD=PATH` real-only checkpoint for every fold.

For each model, fixed-grid logits are produced for both images. The grid boxes must match exactly. Boxes intersecting the lesion mask are lesion candidates; all others are background candidates. Checkpoint-wise logit differences are aggregated by median, then:

```
lesion_margin = median(delta_lesion)
background_drift = median(abs(delta_background))
utility = lesion_margin - eta * background_drift
```

## Selection

Rows are stratified by normalized `(assessment, pathology)`. Within each stratum, order by descending utility and ascending `sample_id`; retain `ceil(stratum_count * select_fraction)`. The selected manifest retains every source column and appends fold, metrics, and selection state.

## Validation

The module rejects absent required columns, duplicate sample IDs, absent lesion or background candidates, duplicate fold checkpoint specifications, missing checkpoint coverage, and a patient assigned to multiple folds. Tests establish utility directionality, stratified counts, deterministic ties, fold isolation, and script output fields.
