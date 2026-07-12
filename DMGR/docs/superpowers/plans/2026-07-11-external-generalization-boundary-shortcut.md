# External Generalization and Boundary Shortcut Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible INbreast external lesion-patch set and quantify boundary shortcut reliance for frozen CBIS detectors.

**Architecture:** One pure INbreast parser/patch builder owns DICOM normalization, plist ROI parsing, calcification clustering, and manifest serialization. Existing FROC gains an external-normal manifest input so thresholds remain CBIS-calibrated while false positives are measured on INbreast. A separate boundary intervention module creates deterministic paired images and scores frozen checkpoints.

**Tech Stack:** Python, NumPy, pandas, pydicom, OpenCV, PyTorch, pytest.

## Global Constraints

- Never train or calibrate on INbreast.
- Preserve existing CBIS FROC behavior.
- Use fixed preprocessing and intervention parameters recorded in output configs.
- Do not modify downstream detector training.

---

### Task 1: INbreast parsing and patch construction

**Files:**
- Create: `dmgr_medical/data/inbreast.py`
- Create: `scripts/build_inbreast_external_patches.py`
- Test: `tests/test_inbreast_external_patches.py`

**Interfaces:**
- Produces `parse_inbreast_plist`, `normalize_mammogram`, `cluster_calcifications`, and external positive/normal manifests.

- [ ] Write failing unit tests for plist parsing, MONOCHROME1 normalization, deterministic clustering, and patch-mask alignment.
- [ ] Implement the pure functions and CLI.
- [ ] Run focused tests and a real-data dry run that reports counts.

### Task 2: External-normal FROC evaluation

**Files:**
- Modify: `dmgr_medical/evaluation/froc.py`
- Test: `tests/test_external_froc.py`

**Interfaces:**
- Adds `--external-normal-manifest NAME=PATH`.
- Keeps CBIS validation normals as the only threshold calibration source.
- Produces external normal FP metrics and external positive sensitivity under the CBIS threshold.

- [ ] Add a failing test proving external normals do not change the calibrated threshold.
- [ ] Implement external normal evaluation and serialization.
- [ ] Run FROC regression tests.

### Task 3: Boundary interventions and scoring

**Files:**
- Create: `dmgr_medical/evaluation/boundary_shortcut.py`
- Create: `scripts/evaluate_boundary_shortcut.py`
- Test: `tests/test_boundary_shortcut.py`

**Interfaces:**
- Produces deterministic `core_removed` and `ring_perturbed` images.
- Scores original/intervened patches with frozen checkpoints and writes per-sample and summary CSV files.

- [ ] Write failing tests for core removal, core preservation during ring perturbation, and paired metric formulas.
- [ ] Implement interventions, checkpoint loading, scoring, and bootstrap summaries.
- [ ] Run focused and full tests.

### Task 4: Real-data execution handoff

**Files:**
- Update: `EXPERIMENT_LOG.md` only after results exist.

- [ ] Build and audit INbreast external manifests.
- [ ] Run external FROC for real-only, simple-insert, and ASCR checkpoints.
- [ ] Run boundary shortcut evaluation on real and synthetic sources.
- [ ] Compare results to the predeclared success criteria.

