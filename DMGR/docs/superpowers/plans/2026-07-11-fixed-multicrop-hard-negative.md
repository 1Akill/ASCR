# Fixed Multi-Crop Hard-Negative Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build leakage-safe fixed multi-crop and Real-only ensemble hard-negative manifests, train three paired ASCR conditions over five model seeds, and evaluate zero-shot INbreast performance.

**Architecture:** Put deterministic crop generation, scoring, and selection in a focused evaluation module. Expose exact negative crop manifests through a backward-compatible trainer argument, then use a resumable experiment runner to build the 15-run matrix without changing ASCR samples or external thresholds.

**Tech Stack:** Python 3.12, PyTorch, pandas, NumPy, Pillow, pytest, existing SmallPatchCNN and FROC evaluator.

## Global Constraints

- Generate candidates only from CBIS training-normal global patches.
- Exclude CBIS validation and every INbreast image from mining and selection.
- Generate exactly 16 deterministic 80-by-80 candidates per source image on a four-by-four grid.
- Use the frozen Real-only seed 9101, 9102, and 9103 ensemble; average probabilities arithmetically.
- Select candidate indices 0, 5, 10, and 15 for the fixed multi-crop control.
- Select the top four ensemble scores per image for hard negatives; break ties by candidate index.
- Train 66 ASCR synthetic positives for 800 steps with model seeds 9201–9205 and sampler/augmentation seed 9101.
- Calibrate thresholds only on CBIS validation normals; INbreast remains evaluation-only.
- Do not overwrite existing downstream or report directories.

---

### Task 1: Deterministic candidates and selection

**Files:**
- Create: `dmgr_medical/evaluation/hard_negatives.py`
- Create: `tests/test_hard_negatives.py`

**Interfaces:**
- Produces `grid_coordinates(height: int, width: int, crop_size: int = 80, grid_size: int = 4) -> list[tuple[int, int]]`.
- Produces `build_candidate_frame(global_manifest: Path, crop_size: int = 80) -> pd.DataFrame`.
- Produces `select_fixed_multicrop(candidates: pd.DataFrame) -> pd.DataFrame` and `select_hard_negatives(scored: pd.DataFrame, per_image: int = 4) -> pd.DataFrame`.

- [ ] Write a failing test asserting a 256-by-256 image yields 16 row-major unique coordinates, including `(0, 0)` and `(176, 176)`.
- [ ] Run `pytest -q tests/test_hard_negatives.py::test_grid_coordinates_cover_four_by_four_grid` and confirm failure because the module is absent.
- [ ] Implement `grid_coordinates` with `np.linspace(0, dimension - crop_size, grid_size).round().astype(int)` and reject dimensions smaller than the crop.
- [ ] Add failing manifest tests requiring only `kind=global`, `split=train`, and normal rows; assert stable sample IDs and exactly 16 candidates per source patch.
- [ ] Implement `build_candidate_frame`, resolving relative image paths against the manifest parent and retaining patient IDs when present.
- [ ] Add failing selection tests for indices `[0, 5, 10, 15]`, four hard negatives per image, and score-tie ordering by candidate index.
- [ ] Implement both selectors with explicit required-column and uniqueness validation.
- [ ] Run `pytest -q tests/test_hard_negatives.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Add deterministic hard-negative candidates"`.

---

### Task 2: Real-only ensemble scoring CLI

**Files:**
- Modify: `dmgr_medical/evaluation/hard_negatives.py`
- Create: `scripts/build_hard_negative_manifests.py`
- Modify: `tests/test_hard_negatives.py`

**Interfaces:**
- Produces `ensemble_probabilities(models: list[nn.Module], batch: torch.Tensor) -> np.ndarray`.
- CLI consumes three or more `--model` paths and writes `candidates_scored.csv`, `fixed_multicrop_manifest.csv`, `hard_negative_manifest.csv`, `score_summary.csv`, and `config.json`.

- [ ] Add a failing unit test with two constant-logit models and assert arithmetic probability averaging.
- [ ] Implement `ensemble_probabilities` under `torch.no_grad()` and reject an empty model list.
- [ ] Add a failing CLI test using tiny image/checkpoint fixtures; assert exact output filenames, 16 candidate rows, and four rows in each selected manifest.
- [ ] Implement batched crop loading, SmallPatchCNN checkpoint loading, ensemble scoring, selectors, and atomic output-directory creation.
- [ ] Validate that every checkpoint group is `real_only` when checkpoint metadata contains a group field; record all checkpoint paths and SHA256 hashes in `config.json`.
- [ ] Run `pytest -q tests/test_hard_negatives.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Add Real-only hard-negative mining CLI"`.

---

### Task 3: Exact negative crop manifests in the trainer

**Files:**
- Modify: `scripts/train_downstream_patch_classifier.py`
- Modify: `tests/test_downstream_component_seeds.py`

**Interfaces:**
- Adds optional CLI argument `--negative-crop-manifest PATH`.
- Produces `_negative_records_from_manifest(path: Path, *, image_size: int, validation_patch_ids: set[str], validation_patient_ids: set[str]) -> list[Record]`.

- [ ] Add failing tests for exact crop-coordinate loading, duplicate sample IDs, missing columns, out-of-bounds crops, wrong crop size, and validation leakage.
- [ ] Implement strict manifest loading with required columns `sample_id,image_path,source_patch_id,split,crop_top,crop_left,crop_size,height,width`; accept only `split=train`.
- [ ] Add a failing compatibility test showing omitted `--negative-crop-manifest` preserves legacy seed-derived crop records.
- [ ] Route the optional manifest only to real training negatives. Keep validation negatives centered and generated from the CBIS validation manifest.
- [ ] Save the manifest path and SHA256 hash in `config.json` and `model.pt` metadata.
- [ ] Run `pytest -q tests/test_downstream_component_seeds.py tests/test_patch_dataset.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Support fixed negative crop manifests"`.

---

### Task 4: Resumable three-condition five-seed runner

**Files:**
- Create: `scripts/run_hard_negative_experiment.py`
- Create: `tests/test_hard_negative_experiment.py`

**Interfaces:**
- Produces `experiment_matrix.csv` with 15 rows.
- Conditions are `ascr_single_crop`, `ascr_fixed_multicrop`, and `ascr_hard_negative`.
- Supports `--dry-run`, `--steps`, `--device`, and checkpoint-based resume.

- [ ] Add a failing matrix test asserting three conditions paired across seeds 9201–9205 and exactly 15 unique run names.
- [ ] Implement immutable condition records and the matrix builder.
- [ ] Add a failing command test asserting `--negative-crop-manifest` is absent for single-crop and points to the correct selected manifest for the two multi-crop conditions.
- [ ] Implement command construction with fixed sampler/augmentation seed 9101, negative-crop seed 9101, 66 synthetic positives, and ASCR as the only trained group.
- [ ] Add resume and dry-run tests; a run is complete only when `ascr/model.pt` exists.
- [ ] Implement the CLI and write `experiment_matrix.csv` before training.
- [ ] Run `pytest -q tests/test_hard_negative_experiment.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Add hard-negative experiment runner"`.

---

### Task 5: Paired experiment report

**Files:**
- Create: `scripts/analyze_hard_negative_experiment.py`
- Modify: `tests/test_hard_negative_experiment.py`

**Interfaces:**
- Consumes `experiment_matrix.csv`, combined `froc_metrics.csv`, and downstream summaries.
- Writes `per_seed_metrics.csv`, `paired_deltas.csv`, `summary_mean_std.csv`, and `report.md`.

- [ ] Add a failing analysis test with three conditions and two synthetic seeds; assert paired deltas always use the same model seed.
- [ ] Implement CPM aggregation over FP targets 0.25, 0.5, 1, 2, and 4, plus INbreast normal FP/image and CBIS CPM.
- [ ] Add tests for missing seed-condition cells, duplicate rows, and success-criterion evaluation.
- [ ] Implement the three predeclared decisions: mean external CPM improvement, at least three of five paired wins, no mean external FP increase, and CBIS CPM loss no worse than 0.02.
- [ ] Generate a Markdown report separating fixed diversity effects from detector-aware selection effects.
- [ ] Run `pytest -q tests/test_hard_negative_experiment.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Add paired hard-negative experiment analysis"`.

---

### Task 6: Verification and executable commands

**Files:**
- Generate outside git under `$DMGR_DATA_ROOT/reports/hard_negatives/` and `$DMGR_DATA_ROOT/downstream/ascr_hard_negative_v1/`.

- [ ] Run all new focused tests and `git diff --check`.
- [ ] Run the mining CLI on a one-image fixture or constrained smoke input and verify 16 scored, four fixed, and four hard rows.
- [ ] Run a two-step smoke for all three conditions and verify three checkpoints.
- [ ] Run the experiment runner with `--dry-run`; verify exactly 15 commands.
- [ ] Provide the user four copyable command blocks: mining, 15-fit training, combined FROC, and paired analysis.
- [ ] Run `pytest -q`; expect zero failures.
