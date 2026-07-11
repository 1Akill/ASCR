# Seed Instability Diagnosis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Separate four downstream-classifier random sources, run a nine-configuration ASCR/Simple Insert matrix, and report which source explains CBIS and INbreast performance variation.

**Architecture:** Extend the existing trainer with four backward-compatible component seeds. Keep matrix construction and attribution logic in a small evaluation module, use a CLI runner to train the matrix, and add stable run identifiers to the existing FROC output so one combined report can join each evaluation row to its controlled configuration.

**Tech Stack:** Python 3.12, PyTorch, pandas, NumPy, pytest, existing DMGR FROC evaluator.

## Global Constraints

- Reuse the fixed ASCR and Simple Insert manifests; do not regenerate synthetic samples.
- Train exactly `ascr` and `simple_insert`, with 66 synthetic positives and 800 steps per fit.
- Use component seed values 9101, 9102, and 9103 in the predeclared nine-configuration matrix.
- Use INbreast only for zero-shot evaluation; never use it to select a checkpoint, preprocessing transform, threshold, or hyperparameter.
- Calibrate every FROC threshold only on CBIS validation normals.
- Preserve legacy `--seed` behavior when component-seed arguments are omitted.
- Do not overwrite existing downstream runs or reports.

---

### Task 1: Decouple downstream training random sources

**Files:**
- Modify: `scripts/train_downstream_patch_classifier.py`
- Create: `tests/test_downstream_component_seeds.py`

**Interfaces:**
- Consumes: existing `_seed_everything`, `_global_negative_records`, `PatchClassificationDataset`, and `_train_group`.
- Produces: CLI options `--model-seed`, `--sampler-seed`, `--augmentation-seed`, and `--negative-crop-seed`, plus `resolve_component_seeds(args: argparse.Namespace) -> argparse.Namespace`.

- [ ] **Step 1: Write failing inheritance and isolation tests**

```python
from argparse import Namespace

from scripts.train_downstream_patch_classifier import resolve_component_seeds


def test_component_seeds_inherit_legacy_seed() -> None:
    args = Namespace(
        seed=9101,
        model_seed=None,
        sampler_seed=None,
        augmentation_seed=None,
        negative_crop_seed=None,
    )
    resolved = resolve_component_seeds(args)
    assert (
        resolved.model_seed,
        resolved.sampler_seed,
        resolved.augmentation_seed,
        resolved.negative_crop_seed,
    ) == (9101, 9101, 9101, 9101)


def test_component_seed_override_changes_only_requested_value() -> None:
    args = Namespace(
        seed=9101,
        model_seed=None,
        sampler_seed=9103,
        augmentation_seed=None,
        negative_crop_seed=None,
    )
    resolved = resolve_component_seeds(args)
    assert vars(resolved) == {
        "seed": 9101,
        "model_seed": 9101,
        "sampler_seed": 9103,
        "augmentation_seed": 9101,
        "negative_crop_seed": 9101,
    }
```

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `pytest -q tests/test_downstream_component_seeds.py`

Expected: collection fails because `resolve_component_seeds` does not exist.

- [ ] **Step 3: Add component arguments and resolver**

Add the four optional integer arguments in `parse_args`, then resolve them before writing `config.json`:

```python
def resolve_component_seeds(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("model_seed", "sampler_seed", "augmentation_seed", "negative_crop_seed"):
        if getattr(args, name) is None:
            setattr(args, name, int(args.seed))
    return args
```

Route seeds explicitly:

```python
_seed_everything(args.model_seed)

train_dataset = PatchClassificationDataset(
    train_records,
    image_size=args.image_size,
    train=True,
    seed=args.augmentation_seed,
    # existing augmentation magnitudes remain unchanged
)

sampler = WeightedRandomSampler(
    _class_weights(train_records),
    num_samples=args.steps * args.batch_size,
    replacement=True,
    generator=torch.Generator().manual_seed(args.sampler_seed),
)
```

Pass `args.negative_crop_seed` only to the training call of `_global_negative_records`; keep the centered validation crop unchanged. Save all four resolved seeds in `config.json` and every `model.pt` checkpoint through the existing `vars(args)` payload.

- [ ] **Step 4: Test augmentation and crop isolation**

Extend `tests/test_downstream_component_seeds.py` with deterministic fixtures showing that changing `augmentation_seed` changes a training tensor without changing its record, and changing `negative_crop_seed` changes at least one training-negative coordinate without changing sample IDs. Also assert that validation-negative coordinates are unchanged.

- [ ] **Step 5: Run focused and existing downstream tests**

Run: `pytest -q tests/test_downstream_component_seeds.py tests/test_patch_dataset.py`

Expected: all tests pass.

- [ ] **Step 6: Commit the seed split**

```bash
git add scripts/train_downstream_patch_classifier.py tests/test_downstream_component_seeds.py
git commit -m "Add independent downstream training seeds"
```

---

### Task 2: Define and validate the predeclared matrix

**Files:**
- Create: `dmgr_medical/evaluation/seed_instability.py`
- Create: `tests/test_seed_instability.py`

**Interfaces:**
- Produces: frozen `SeedConfiguration` dataclass; `seed_matrix(reference: int = 9101, alternates: tuple[int, ...] = (9102, 9103)) -> list[SeedConfiguration]`; `configuration_frame(...) -> pd.DataFrame`.
- Consumed by: Tasks 3 and 5.

- [ ] **Step 1: Write the failing matrix test**

```python
from dmgr_medical.evaluation.seed_instability import seed_matrix


def test_seed_matrix_has_predeclared_nine_unique_configurations() -> None:
    matrix = seed_matrix()
    assert len(matrix) == 9
    assert len({item.name for item in matrix}) == 9
    assert matrix[0].name == "reference"
    assert matrix[0].seed_tuple == (9101, 9101, 9101, 9101)
    assert sum(item.model_seed != 9101 for item in matrix) == 2
    assert sum(item.sampler_seed != 9101 for item in matrix) == 2
    assert sum(item.augmentation_seed != 9101 for item in matrix) == 2
    assert sum(item.negative_crop_seed != 9101 for item in matrix) == 2
```

- [ ] **Step 2: Run the test and verify failure**

Run: `pytest -q tests/test_seed_instability.py::test_seed_matrix_has_predeclared_nine_unique_configurations`

Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement the immutable configuration and matrix**

```python
from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class SeedConfiguration:
    name: str
    factor: str
    level: int
    model_seed: int
    sampler_seed: int
    augmentation_seed: int
    negative_crop_seed: int

    @property
    def seed_tuple(self) -> tuple[int, int, int, int]:
        return (
            self.model_seed,
            self.sampler_seed,
            self.augmentation_seed,
            self.negative_crop_seed,
        )


def configuration_frame(configurations: list[SeedConfiguration]) -> pd.DataFrame:
    return pd.DataFrame([asdict(item) for item in configurations])
```

Implement `seed_matrix` in the exact table order from the approved design. The reference row uses `factor="reference"` and `level=9101`; intervention names use `model-9102`, `sampler-9102`, `augmentation-9102`, and `crop-9102` conventions.

- [ ] **Step 4: Add validation tests**

Test rejection of duplicate alternate values, an alternate equal to the reference, and fewer or more than two alternate values. Expected exception type: `ValueError` with the invalid values in the message.

- [ ] **Step 5: Run and commit**

Run: `pytest -q tests/test_seed_instability.py`

Expected: all tests pass.

```bash
git add dmgr_medical/evaluation/seed_instability.py tests/test_seed_instability.py
git commit -m "Define seed instability experiment matrix"
```

---

### Task 3: Add a resumable matrix training runner

**Files:**
- Create: `scripts/run_seed_instability_matrix.py`
- Modify: `tests/test_seed_instability.py`

**Interfaces:**
- Consumes: `seed_matrix` and the existing downstream trainer CLI.
- Produces: `training_matrix.csv`, nine uniquely named run directories, and `build_training_command(configuration, args) -> list[str]`.

- [ ] **Step 1: Write a failing command-construction test**

```python
def test_training_command_contains_exact_component_seeds(tmp_path: Path) -> None:
    config = seed_matrix()[4]
    command = build_training_command(config, fixture_args(tmp_path))
    joined = " ".join(command)
    assert "--include-group ascr" in joined
    assert "--include-group simple_insert" in joined
    assert "--synthetic-limit 66" in joined
    assert "--steps 800" in joined
    assert f"--model-seed {config.model_seed}" in joined
    assert f"--sampler-seed {config.sampler_seed}" in joined
    assert f"--augmentation-seed {config.augmentation_seed}" in joined
    assert f"--negative-crop-seed {config.negative_crop_seed}" in joined
```

- [ ] **Step 2: Verify the test fails**

Run: `pytest -q tests/test_seed_instability.py::test_training_command_contains_exact_component_seeds`

Expected: FAIL because the runner does not exist.

- [ ] **Step 3: Implement the runner**

The CLI accepts all four source manifests, `--output-root`, `--device`, `--steps` defaulting to 800, `--synthetic-limit` fixed by default to 66, and `--dry-run`. For each configuration, launch `scripts/train_downstream_patch_classifier.py` through `subprocess.run(..., check=True)`.

Name run directories as:

```python
run_name = f"seeddiag-{configuration.name}-seed{configuration.model_seed}-patch-classifier"
```

Before launching, skip a configuration only when both `ascr/model.pt` and `simple_insert/model.pt` exist. Write the resolved nine-row `training_matrix.csv` before any subprocess starts. In `--dry-run` mode, print shell-escaped commands and create no run directories.

- [ ] **Step 4: Add resume and dry-run tests**

Mock `subprocess.run`. Assert nine calls for an empty output root, eight calls when the reference contains both expected checkpoints, no calls for `--dry-run`, and propagation of a nonzero child exit through `CalledProcessError`.

- [ ] **Step 5: Run and commit**

Run: `pytest -q tests/test_seed_instability.py`

Expected: all tests pass.

```bash
git add scripts/run_seed_instability_matrix.py tests/test_seed_instability.py
git commit -m "Add resumable seed diagnosis runner"
```

---

### Task 4: Preserve configuration identity in FROC results

**Files:**
- Modify: `dmgr_medical/evaluation/froc.py`
- Create: `tests/test_froc_run_identity.py`

**Interfaces:**
- Produces: `run_name` column in normal metrics, positive metrics, and positive-detail rows.
- Consumed by: Task 5 attribution joins.

- [ ] **Step 1: Write a failing identity test**

Add a focused test around a helper:

```python
def test_run_identity_preserves_directory_name(tmp_path: Path) -> None:
    run_dir = tmp_path / "seeddiag-sampler-9103-seed9101-patch-classifier"
    identity = _run_identity(run_dir)
    assert identity == {
        "run_name": run_dir.name,
        "seed": 9101,
    }
```

- [ ] **Step 2: Verify failure**

Run: `pytest -q tests/test_froc_run_identity.py::test_run_identity_preserves_directory_name`

Expected: FAIL because `_run_identity` does not exist.

- [ ] **Step 3: Implement and route identity**

```python
def _run_identity(run_dir: Path) -> dict[str, object]:
    return {"run_name": run_dir.name, "seed": _seed_from_run_dir(run_dir)}
```

Create the identity once per `run_dir` and expand it into every metrics and detail row. Include `run_name` in all grouping keys used for summary CSVs so configurations sharing model seed 9101 cannot collapse together. Existing reports retain their old values plus the new column.

- [ ] **Step 4: Run FROC regression tests and commit**

Run: `pytest -q tests/test_froc_run_identity.py tests/test_counterfactual_froc.py`

Expected: all tests pass.

```bash
git add dmgr_medical/evaluation/froc.py tests/test_froc_run_identity.py
git commit -m "Preserve run identity in FROC reports"
```

---

### Task 5: Aggregate factor deltas and patient-bootstrap intervals

**Files:**
- Modify: `dmgr_medical/evaluation/seed_instability.py`
- Create: `scripts/analyze_seed_instability.py`
- Modify: `tests/test_seed_instability.py`

**Interfaces:**
- Consumes: `training_matrix.csv`, per-run `summary.csv`, combined `froc_metrics.csv`, and `froc_positive_details.csv`.
- Produces: `combined_validation_metrics.csv`, `factor_deltas.csv`, `bootstrap_intervals.csv`, `score_distribution_summary.csv`, and `report.md`.
- Produces functions `factor_deltas(metrics, matrix, reference_name="reference") -> pd.DataFrame` and `patient_bootstrap(frame, value_column, statistic, *, samples=2000, seed=20260711) -> tuple[float, float, float]`.

- [ ] **Step 1: Write failing paired-delta tests**

```python
def test_factor_deltas_pair_methods_within_configuration() -> None:
    metrics = pd.DataFrame(
        [
            {"run_name": "reference", "group": "ascr", "cpm": 0.50},
            {"run_name": "reference", "group": "simple_insert", "cpm": 0.40},
            {"run_name": "model-9102", "group": "ascr", "cpm": 0.35},
            {"run_name": "model-9102", "group": "simple_insert", "cpm": 0.38},
        ]
    )
    result = factor_deltas(metrics, minimal_matrix_fixture())
    ascr = result[(result.group == "ascr") & (result.configuration == "model-9102")].iloc[0]
    simple = result[(result.group == "simple_insert") & (result.configuration == "model-9102")].iloc[0]
    assert np.isclose(ascr.delta_from_reference, -0.15)
    assert np.isclose(simple.delta_from_reference, -0.02)
    assert np.isclose(ascr.method_specific_delta, -0.13)
```

- [ ] **Step 2: Write failing patient-bootstrap tests**

Use a fixture with repeated patches for the same patient. Assert deterministic output for bootstrap seed 20260711, bounds ordered as `lower <= estimate <= upper`, and identical results after duplicating rows within a patient only when the supplied statistic first aggregates by patient.

- [ ] **Step 3: Verify failures**

Run: `pytest -q tests/test_seed_instability.py`

Expected: FAIL because analysis functions are missing.

- [ ] **Step 4: Implement strict joins and deltas**

Require exactly one matrix row for every `run_name`, both methods for every configuration, and one reference per method. Raise `ValueError` listing missing or duplicate keys. Calculate:

```python
delta_from_reference = intervention_metric - method_reference_metric
method_specific_delta = ascr_delta_from_reference - simple_insert_delta_from_reference
```

For each factor and method, report both intervention deltas, their absolute range, and sample standard deviation. Do not calculate or label a paired significance test from two interventions.

- [ ] **Step 5: Implement patient bootstrap and report generation**

Resample unique `patient_id` values with replacement, bringing all rows from each selected patient into the replicate. Use 2,000 replicates and RNG seed 20260711 by default. Report percentile 2.5% and 97.5% bounds for CPM and achieved FP/image. If a source lacks usable patient IDs, emit a clear `bootstrap_status` value rather than silently switching to patch-level resampling.

The Markdown report must state:

- the factor with the largest ASCR external-CPM range;
- the factor with the largest ASCR external-FP/image range;
- whether Simple Insert moves in the same direction;
- whether the evidence is ASCR-specific, shared downstream sensitivity, or inconclusive;
- that the matrix does not test ASCR generator-seed variance.

- [ ] **Step 6: Run and commit**

Run: `pytest -q tests/test_seed_instability.py`

Expected: all tests pass.

```bash
git add dmgr_medical/evaluation/seed_instability.py scripts/analyze_seed_instability.py tests/test_seed_instability.py
git commit -m "Add seed instability attribution analysis"
```

---

### Task 6: Smoke-test, run, and verify the experiment

**Files:**
- Modify only if needed after test evidence: files from Tasks 1–5.
- Generate outside git: `$DMGR_DATA_ROOT/downstream/seed_instability_v1/` and `$DMGR_DATA_ROOT/reports/seed_instability/v1/`.

**Interfaces:**
- Consumes: completed CLIs from Tasks 3 and 5 plus `scripts/evaluate_froc.py`.
- Produces: 18 checkpoints and the final diagnostic report.

- [ ] **Step 1: Run all targeted tests**

Run:

```bash
pytest -q \
  tests/test_downstream_component_seeds.py \
  tests/test_patch_dataset.py \
  tests/test_seed_instability.py \
  tests/test_froc_run_identity.py \
  tests/test_counterfactual_froc.py
```

Expected: all tests pass.

- [ ] **Step 2: Preview all training commands**

Run the matrix runner with the approved ASCR and Simple manifests, `--steps 800`, `--synthetic-limit 66`, and `--dry-run`. Confirm exactly nine commands, each containing exactly two `--include-group` options.

- [ ] **Step 3: Run a disposable 2-step smoke configuration**

Use a separate `seed_instability_smoke` output root, `--steps 2`, and CPU or CUDA as available. Confirm both `ascr/model.pt` and `simple_insert/model.pt` are created, then run one FROC invocation against that run directory. Do not mix smoke artifacts with the formal matrix.

- [ ] **Step 4: Run the formal matrix**

Run the matrix runner with output root:

```text
$DMGR_DATA_ROOT/downstream/seed_instability_v1
```

Expected: nine run directories and 18 total `model.pt` files.

- [ ] **Step 5: Evaluate CBIS and INbreast with frozen CBIS thresholds**

Invoke `scripts/evaluate_froc.py` once with all nine run directories, groups `ascr` and `simple_insert`, CBIS global manifest for calibration, and positive manifests for CBIS lesions, INbreast positives, and INbreast normals. Use FP targets 0.25, 0.5, 1, 2, and 4. Confirm that the INbreast rows reuse thresholds derived from `real_global_val_normal` and that no INbreast manifest is passed as `--global-manifest`.

- [ ] **Step 6: Generate attribution outputs**

Run `scripts/analyze_seed_instability.py` with the matrix CSV, downstream output root, combined FROC metrics and details, 2,000 bootstrap samples, and output directory:

```text
$DMGR_DATA_ROOT/reports/seed_instability/v1
```

Expected: all five declared CSV/Markdown outputs exist and contain both groups and all nine configurations.

- [ ] **Step 7: Perform final verification**

Run:

```bash
find "$DMGR_DATA_ROOT/downstream/seed_instability_v1" -path '*/model.pt' | wc -l
git diff --check
pytest -q
```

Expected: checkpoint count is 18, `git diff --check` produces no output, and the full test suite passes.

- [ ] **Step 8: Record the evidence without overstating it**

Update `EXPERIMENT_LOG.md` only after checking the final report. State which random source is supported, whether it is ASCR-specific, the CBIS and INbreast effect sizes with intervals, and the explicit limitation that generator-seed stability remains untested.

```bash
git add EXPERIMENT_LOG.md
git commit -m "Record seed instability diagnosis results"
```
