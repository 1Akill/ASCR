# ASCR Smoke Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the smallest ASCR sampler path and run a dual-gate smoke experiment against the current alpha-blend sampler.

**Architecture:** Extend the existing trajectory sampler with one new injection mode that applies score-level guidance inside the local crop instead of pixel-space blending. Reuse the current sampling, compositing, and downstream evaluation stack so the only changed variable is the sampler mechanism.

**Tech Stack:** Python, PyTorch, existing DMGR sampling/evaluation scripts, pytest

## Global Constraints

- Compare only against current `legacy_blend`.
- Keep Global and Local diffusion checkpoints frozen.
- Use one seed and small `n` for smoke.
- Treat all results as smoke-only, not final reportable numbers.

---

### Task 1: Add sampler regression tests

**Files:**
- Modify: `tests/test_medical_sampling.py`
- Test: `tests/test_medical_sampling.py`

**Interfaces:**
- Consumes: existing sampler helper behavior in `dmgr_medical/ascr_pipeline.py`
- Produces: failing tests for a new `ascr_score_rect` injection mode

- [ ] Step 1: Write failing tests for the new mode and for unchanged legacy behavior.
- [ ] Step 2: Run `pytest tests/test_medical_sampling.py -q` and confirm the new test fails.
- [ ] Step 3: Implement the minimal sampler support.
- [ ] Step 4: Re-run `pytest tests/test_medical_sampling.py -q` and confirm it passes.

### Task 2: Implement minimal ASCR guidance

**Files:**
- Modify: `dmgr_medical/ascr_pipeline.py`
- Modify: `dmgr_medical/ascr.py` or `dmgr_medical/composition.py` if a reusable sparse-response helper is needed
- Test: `tests/test_medical_sampling.py`

**Interfaces:**
- Consumes: current crop-wise `pred_xstart` from Global and Local samplers
- Produces: new CLI mode `ascr_score_rect` with parameters for guidance strength and sparse-response weighting

- [ ] Step 1: Add a new injection mode branch without disturbing existing modes.
- [ ] Step 2: Implement the smallest score-style correction on the Global crop using Local-driven sparse/high-frequency guidance and anatomy gating.
- [ ] Step 3: Add CLI arguments with conservative defaults.
- [ ] Step 4: Run focused tests.

### Task 3: Run generation-side smoke

**Files:**
- Reuse existing package modules and thin wrappers under `scripts/`
- Write outputs under a new smoke report directory

**Interfaces:**
- Consumes: one fixed seed, same background/local sources, same insertion settings
- Produces: alpha-blend and ASCR manifests plus side-by-side metrics

- [ ] Step 1: Run `legacy_blend` smoke with `n=16`.
- [ ] Step 2: Run `ascr_score_rect` smoke with the same seed and inputs.
- [ ] Step 3: Summarize lesion-signal and background-preservation metrics in one report.
- [ ] Step 4: Stop here if generation-side gate does not directionally favor ASCR.

### Task 4: Run downstream smoke if gate 1 passes

**Files:**
- Reuse `scripts/train_downstream_patch_classifier.py`
- Reuse `dmgr_medical/evaluation/froc.py`; the `scripts/` wrapper remains available if needed

**Interfaces:**
- Consumes: alpha-blend and ASCR synthetic manifests
- Produces: one fixed-seed downstream comparison

- [ ] Step 1: Train/evaluate downstream with alpha-blend synthetic positives.
- [ ] Step 2: Train/evaluate downstream with ASCR synthetic positives.
- [ ] Step 3: Compare one primary downstream metric and issue continue/stop verdict.

### Task 5: Write smoke verdict

**Files:**
- Create: `docs/ascr_smoke_verdict.md` or report under the smoke output directory

**Interfaces:**
- Consumes: generation and downstream smoke metrics
- Produces: explicit continue/stop recommendation

- [ ] Step 1: State whether gate 1 passed.
- [ ] Step 2: If applicable, state whether gate 2 passed.
- [ ] Step 3: Make one recommendation: continue ASCR or stop ASCR.
