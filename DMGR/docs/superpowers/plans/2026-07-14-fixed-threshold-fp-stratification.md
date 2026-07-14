# Fixed-Threshold ASCR False-Positive Stratification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible exporter that identifies, describes, aggregates, and prepares for manual review every ASCR false-positive candidate on the 1,136 lesion-free CBIS-DDSM test patches at the locked validation thresholds.

**Architecture:** Put pure validation, descriptor, consensus, and rendering helpers in one focused evaluation module. Add a thin CLI wrapper that reuses the existing FROC model loading, sliding-window scoring, component filtering, and NMS functions, then writes seed-level candidates, cross-seed consensus tables, crops, overlays, contact sheets, summaries, and a locked configuration record.

**Tech Stack:** Python 3.12, PyTorch, NumPy, pandas, OpenCV, Pillow, pytest.

## Global Constraints

- Analyze only the 1,136 `kind=global`, `split=test` lesion-free patches in `/root/autodl-tmp/dmgr-data/patches-test-v1/patch_manifest.csv`.
- Use only ASCR checkpoints for seeds 9201, 9202, 9203, 9204, and 9205.
- Read each seed's ASCR threshold from the normal-validation `1 FP/image` row in `/root/autodl-tmp/dmgr-data/reports/froc/augmentation_baselines_v1/froc_metrics.csv`.
- Reproduce `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_per_seed.csv` within `1e-6` FP/image.
- Keep crop size 80, stride 32, NMS IoU 0.3, and component filter `light` unchanged.
- Treat FP/image as false positives per `256 x 256` evaluated patch, not per original mammogram.
- Do not infer semantic anatomy labels automatically.
- Reject a non-empty output directory unless `--overwrite` is explicitly supplied.

---

### Task 1: Pure Stratification and Integrity Helpers

**Files:**
- Create: `dmgr_medical/evaluation/fp_stratification.py`
- Test: `tests/test_fp_stratification.py`

**Interfaces:**
- Consumes: pandas validation/result tables, one grayscale candidate crop, and seed-level candidate records.
- Produces: `load_locked_thresholds(frame, seeds, fp_target) -> dict[int, float]`, `appearance_descriptors(crop) -> dict[str, float | int]`, `normalized_threshold_margin(score, threshold) -> float`, `source_coordinates(row, box) -> tuple[int, int, int, int]`, `aggregate_consensus(frame) -> pd.DataFrame`, `check_fp_reproduction(candidates, reference, normal_images, tolerance) -> pd.DataFrame`, `rank_consensus(frame) -> pd.DataFrame`, and `render_context(image, box) -> Image.Image`.

- [ ] **Step 1: Write failing tests for threshold extraction, coordinate conversion, and FP reproduction**

Add to `tests/test_fp_stratification.py`:

```python
import numpy as np
import pandas as pd
import pytest

from dmgr_medical.evaluation.fp_stratification import (
    check_fp_reproduction,
    load_locked_thresholds,
    source_coordinates,
)


def test_load_locked_thresholds_requires_one_ascr_normal_row_per_seed() -> None:
    frame = pd.DataFrame([
        {"seed": 9201, "group": "ascr", "fp_target": 1.0, "dataset_type": "normal", "threshold": 0.1},
        {"seed": 9202, "group": "ascr", "fp_target": 1.0, "dataset_type": "normal", "threshold": 0.2},
        {"seed": 9201, "group": "real_only", "fp_target": 1.0, "dataset_type": "normal", "threshold": 0.9},
    ])
    assert load_locked_thresholds(frame, seeds=[9201, 9202], fp_target=1.0) == {9201: 0.1, 9202: 0.2}
    with pytest.raises(ValueError, match="exactly one"):
        load_locked_thresholds(pd.concat([frame, frame.iloc[[0]]]), seeds=[9201, 9202], fp_target=1.0)


def test_source_coordinates_add_patch_and_candidate_origins() -> None:
    row = pd.Series({"top": 100, "left": 200})
    assert source_coordinates(row, np.asarray([32, 64, 112, 144])) == (232, 164, 312, 244)


def test_check_fp_reproduction_rejects_drift() -> None:
    candidates = pd.DataFrame({"seed": [9201, 9201, 9202]})
    reference = pd.DataFrame({
        "seed": [9201, 9202],
        "group": ["ascr", "ascr"],
        "normal_fp_per_image": [1.0, 0.5],
    })
    checked = check_fp_reproduction(candidates, reference, normal_images=2, tolerance=1e-6)
    assert checked.set_index("seed")["reproduced_fp_per_image"].to_dict() == {9201: 1.0, 9202: 0.5}
    bad = reference.copy()
    bad.loc[bad.seed == 9202, "normal_fp_per_image"] = 0.6
    with pytest.raises(ValueError, match="FP/image reproduction failed"):
        check_fp_reproduction(candidates, bad, normal_images=2, tolerance=1e-6)
```

- [ ] **Step 2: Run the focused tests and verify they fail because the module is absent**

Run: `pytest -q tests/test_fp_stratification.py`

Expected: collection fails with `ModuleNotFoundError: No module named 'dmgr_medical.evaluation.fp_stratification'`.

- [ ] **Step 3: Implement threshold extraction, coordinates, and reproduction checks**

Create `dmgr_medical/evaluation/fp_stratification.py` with these exact public signatures and rules:

```python
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def load_locked_thresholds(frame: pd.DataFrame, *, seeds: Sequence[int], fp_target: float) -> dict[int, float]:
    selected = frame[
        (frame["group"] == "ascr")
        & (frame["dataset_type"] == "normal")
        & np.isclose(frame["fp_target"].astype(float), float(fp_target))
    ]
    result: dict[int, float] = {}
    for seed in seeds:
        rows = selected[selected["seed"].astype(int) == int(seed)]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one locked ASCR threshold for seed {seed}; found {len(rows)}")
        result[int(seed)] = float(rows.iloc[0]["threshold"])
    return result


def source_coordinates(row: pd.Series, box: np.ndarray) -> tuple[int, int, int, int]:
    left, top, right, bottom = (int(value) for value in box)
    patch_left, patch_top = int(row["left"]), int(row["top"])
    return patch_left + left, patch_top + top, patch_left + right, patch_top + bottom


def check_fp_reproduction(
    candidates: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    normal_images: int,
    tolerance: float,
) -> pd.DataFrame:
    expected = reference[reference["group"] == "ascr"][["seed", "normal_fp_per_image"]].drop_duplicates("seed")
    counts = candidates.groupby("seed").size().rename("candidate_count").reset_index()
    checked = expected.merge(counts, on="seed", how="left").fillna({"candidate_count": 0})
    checked["candidate_count"] = checked["candidate_count"].astype(int)
    checked["reproduced_fp_per_image"] = checked["candidate_count"] / int(normal_images)
    checked["absolute_error"] = (checked["reproduced_fp_per_image"] - checked["normal_fp_per_image"]).abs()
    failed = checked[checked["absolute_error"] > float(tolerance)]
    if not failed.empty:
        raise ValueError("FP/image reproduction failed: " + failed.to_dict(orient="records").__repr__())
    return checked.sort_values("seed").reset_index(drop=True)
```

- [ ] **Step 4: Run the focused tests and verify they pass**

Run: `pytest -q tests/test_fp_stratification.py`

Expected: `3 passed`.

- [ ] **Step 5: Add failing tests for appearance descriptors, consensus aggregation, ranking, and rendering**

Append:

```python
from dmgr_medical.evaluation.fp_stratification import (
    aggregate_consensus,
    appearance_descriptors,
    normalized_threshold_margin,
    rank_consensus,
    render_context,
)


def test_appearance_descriptors_are_finite_and_count_bright_components() -> None:
    crop = np.zeros((80, 80), dtype=np.uint8)
    crop[20:22, 30:32] = 255
    result = appearance_descriptors(crop)
    assert result["mean_intensity"] > 0
    assert result["bright_component_count"] == 1
    assert result["largest_bright_component_area"] == 4
    assert all(np.isfinite(float(value)) for value in result.values())


def test_consensus_aggregation_and_ranking_are_deterministic() -> None:
    frame = pd.DataFrame([
        {"seed": 9201, "image_path": "a.png", "left": 0, "top": 0, "right": 80, "bottom": 80, "score": 0.8, "threshold": 0.2, "patch_id": "a"},
        {"seed": 9202, "image_path": "a.png", "left": 0, "top": 0, "right": 80, "bottom": 80, "score": 0.7, "threshold": 0.3, "patch_id": "a"},
        {"seed": 9201, "image_path": "b.png", "left": 0, "top": 0, "right": 80, "bottom": 80, "score": 0.9, "threshold": 0.2, "patch_id": "b"},
    ])
    consensus = aggregate_consensus(frame)
    assert consensus.set_index("patch_id")["seed_consensus"].to_dict() == {"a": 2, "b": 1}
    assert rank_consensus(consensus).iloc[0]["patch_id"] == "a"
    assert normalized_threshold_margin(0.8, 0.2) == pytest.approx(0.75)


def test_render_context_draws_candidate_box_without_resizing() -> None:
    image = np.zeros((256, 256), dtype=np.uint8)
    rendered = render_context(image, np.asarray([32, 64, 112, 144]))
    assert rendered.size == (256, 256)
    assert np.asarray(rendered)[64, 32].tolist() == [255, 0, 0]
```

- [ ] **Step 6: Run only the new tests and verify they fail on missing functions**

Run: `pytest -q tests/test_fp_stratification.py -k 'appearance or consensus or render'`

Expected: import or assertion failure because the four behaviors are not implemented.

- [ ] **Step 7: Implement descriptors, consensus, ranking, and rendering**

Use an 8-bit grayscale crop; define bright pixels as values above `max(median + 3.5 * 1.4826 * MAD, percentile99)`, with a `max_value - 1e-6` fallback matching the existing light component filter. Count 8-connected components with areas 1 through 128. Compute high-frequency energy as the mean absolute difference between the crop and a Gaussian blur with sigma 1.2. Aggregate by `image_path,left,top,right,bottom`, copy stable metadata from the first row, join sorted seeds with `;`, and average `normalized_threshold_margin`. Rank by descending consensus, descending mean normalized margin, then ascending image path and coordinates. Render a one-pixel red rectangle on an RGB copy.

- [ ] **Step 8: Run all helper tests and the existing FROC tests**

Run: `pytest -q tests/test_fp_stratification.py tests/test_counterfactual_froc.py tests/test_froc_run_identity.py`

Expected: all tests pass.

- [ ] **Step 9: Commit Task 1**

```bash
git add dmgr_medical/evaluation/fp_stratification.py tests/test_fp_stratification.py
git commit -m "Add false-positive stratification helpers"
```

---

### Task 2: Fixed-Threshold Exporter and Review Artifacts

**Files:**
- Create: `dmgr_medical/evaluation/export_false_positives.py`
- Create: `scripts/export_fixed_threshold_false_positives.py`
- Test: `tests/test_export_false_positives.py`
- Modify: `scripts/README.md`

**Interfaces:**
- Consumes: the helper functions from Task 1 and existing `dmgr_medical.evaluation.froc` functions `_load_model`, `_normal_paths`, `_predict_candidates`, and `_read_gray`.
- Produces: CLI `python scripts/export_fixed_threshold_false_positives.py ...`; `false_positive_candidates.csv`, `consensus_false_positives.csv`, seed and density/view summaries, crops, contexts, contact sheets, `annotation_template.csv`, and `config.json`.

- [ ] **Step 1: Write failing tests for manifest validation, output safety, and annotation schema**

Create `tests/test_export_false_positives.py`:

```python
from pathlib import Path

import pandas as pd
import pytest

from dmgr_medical.evaluation.export_false_positives import (
    annotation_template,
    prepare_output_dir,
    validate_normal_manifest,
)


def test_validate_normal_manifest_locks_kind_split_count_and_size_columns() -> None:
    frame = pd.DataFrame({
        "kind": ["global"] * 2,
        "split": ["test"] * 2,
        "height": [256, 256],
        "width": [256, 256],
        "image_path": ["a.png", "b.png"],
    })
    validate_normal_manifest(frame, expected_images=2)
    with pytest.raises(ValueError, match="expected 3"):
        validate_normal_manifest(frame, expected_images=3)


def test_prepare_output_dir_rejects_existing_files_without_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    (output / "old.csv").write_text("old")
    with pytest.raises(FileExistsError, match="not empty"):
        prepare_output_dir(output, overwrite=False)
    prepare_output_dir(output, overwrite=True)
    assert list(output.iterdir()) == []


def test_annotation_template_has_blank_manual_review_columns() -> None:
    consensus = pd.DataFrame({"consensus_rank": [1], "patch_id": ["a"], "seed_consensus": [5]})
    result = annotation_template(consensus, review_limit=1)
    assert result.loc[0, "visual_category"] == ""
    assert result.loc[0, "review_confidence"] == ""
    assert result.loc[0, "review_notes"] == ""
```

- [ ] **Step 2: Run the focused tests and verify module import failure**

Run: `pytest -q tests/test_export_false_positives.py`

Expected: `ModuleNotFoundError` for `dmgr_medical.evaluation.export_false_positives`.

- [ ] **Step 3: Implement output safety and schema helpers**

Create `dmgr_medical/evaluation/export_false_positives.py`. Implement `validate_normal_manifest(frame, expected_images)`, `prepare_output_dir(path, overwrite)`, and `annotation_template(consensus, review_limit)` exactly as tested. Overwrite may delete files only inside the explicitly supplied output directory. Use `shutil.rmtree(path)` followed by `path.mkdir(parents=True)` when overwrite is true.

- [ ] **Step 4: Run focused tests and verify the three tests pass**

Run: `pytest -q tests/test_export_false_positives.py`

Expected: `3 passed`.

- [ ] **Step 5: Add a failing orchestration test with a synthetic scorer**

Append the following test. It supplies two synthetic manifest rows and a scorer callback returning fixed boxes and scores. It asserts that only scores meeting the seed threshold are emitted, crop paths exist, source coordinates are correct, consensus count is correct, and `config.json` records the locked settings.

```python
import json

import numpy as np
from PIL import Image

from dmgr_medical.evaluation.export_false_positives import export_false_positives


def test_export_false_positives_writes_locked_artifacts(tmp_path: Path) -> None:
    image_paths = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.png"
        Image.fromarray(np.zeros((256, 256), dtype=np.uint8)).save(path)
        image_paths.append(str(path))
    manifest = pd.DataFrame({
        "patch_id": ["a", "b"], "kind": ["global", "global"], "split": ["test", "test"],
        "height": [256, 256], "width": [256, 256], "image_path": image_paths,
        "top": [100, 200], "left": [300, 400], "patient_id": ["p1", "p2"],
        "source_image_path": ["s1.png", "s2.png"], "breast_density": [2, 3],
        "laterality": ["LEFT", "RIGHT"], "view": ["CC", "MLO"],
    })

    def scorer(seed: int, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        boxes = np.asarray([[0, 0, 80, 80], [32, 32, 112, 112]], dtype=np.float32)
        scores = np.asarray([0.8, 0.1 if seed == 9201 else 0.7], dtype=np.float64)
        return boxes, scores

    result = export_false_positives(
        manifest=manifest, thresholds={9201: 0.5, 9202: 0.5}, scorer=scorer,
        output_dir=tmp_path / "out", crop_size=80, stride=32, nms_iou=0.3,
        component_filter="light", review_limit=10,
    )
    assert len(result) == 6
    assert all(Path(path).is_file() for path in result["crop_path"])
    assert set(result["source_left"]) == {300, 332, 400, 432}
    consensus = pd.read_csv(tmp_path / "out" / "consensus_false_positives.csv")
    assert consensus["seed_consensus"].max() == 2
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert (config["crop_size"], config["stride"], config["nms_iou"], config["component_filter"]) == (80, 32, 0.3, "light")
```

The orchestration signature implemented by this test is:

```python
def export_false_positives(
    *,
    manifest: pd.DataFrame,
    thresholds: dict[int, float],
    scorer: Callable[[int, Path], tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    crop_size: int,
    stride: int,
    nms_iou: float,
    component_filter: str,
    review_limit: int,
) -> pd.DataFrame:
```

- [ ] **Step 6: Run the orchestration test and verify it fails because the function is absent**

Run: `pytest -q tests/test_export_false_positives.py -k orchestration`

Expected: import or attribute failure for `export_false_positives`.

- [ ] **Step 7: Implement orchestration, artifacts, and summaries**

For each active candidate, write a uniquely named crop under `crops/seed<seed>/`, append descriptors and metadata, and reject out-of-bounds boxes. After writing `false_positive_candidates.csv`, call `aggregate_consensus` and `rank_consensus`, save `consensus_false_positives.csv`, build summaries grouped by seed and by `breast_density,view`, and create the annotation template. Render contexts for the first `review_limit` ranked candidates and create contact sheets with 25 contexts per sheet in a 5 by 5 grid. Write `config.json` with all locked settings, `semantic_labels_are_manual: true`, and this exact vocabulary:

```python
VISUAL_CATEGORIES = [
    "overlapping parenchyma",
    "vessel-like linear structure",
    "isolated bright focus",
    "tissue or patch boundary",
    "acquisition artifact",
    "low-contrast texture",
    "other",
    "uncertain",
]
```

- [ ] **Step 8: Implement the production scorer and thin CLI wrapper**

In `dmgr_medical/evaluation/export_false_positives.py`, add CLI arguments for `--normal-manifest`, `--threshold-metrics`, `--reference-results`, repeated `--run-dir`, `--output-dir`, `--expected-images` default 1136, `--seed` repeated, `--fp-target` default 1.0, `--crop-size` default 80, `--stride` default 32, `--batch-size` default 512, `--nms-iou` default 0.3, `--component-filter` fixed choices `off,light` default `light`, `--review-limit` default 250, `--device`, and `--overwrite`. The production scorer must load `run_dir/ascr/model.pt` and call the existing `_predict_candidates` unchanged. The wrapper imports `_bootstrap` and calls `main`.

- [ ] **Step 9: Run focused and regression tests**

Run: `pytest -q tests/test_export_false_positives.py tests/test_fp_stratification.py tests/test_counterfactual_froc.py tests/test_froc_run_identity.py`

Expected: all tests pass.

- [ ] **Step 10: Document the CLI**

Add one bullet to `scripts/README.md` describing `export_fixed_threshold_false_positives.py` as the locked-threshold normal-test FP exporter. Include the warning that its FP/image unit is a `256 x 256` patch.

- [ ] **Step 11: Verify CLI help**

Run: `python scripts/export_fixed_threshold_false_positives.py --help`

Expected: exit code 0 and all locked-evaluation options are listed.

- [ ] **Step 12: Commit Task 2**

```bash
git add dmgr_medical/evaluation/export_false_positives.py scripts/export_fixed_threshold_false_positives.py tests/test_export_false_positives.py scripts/README.md
git commit -m "Add fixed-threshold false-positive exporter"
```

---

### Task 3: Frozen CBIS Run and Acceptance Audit

**Files:**
- Produce: `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal/`
- Modify only if a verified defect is found: files created in Tasks 1 and 2, with a new failing regression test before the fix.

**Interfaces:**
- Consumes: the production CLI from Task 2 and the frozen manifests, thresholds, checkpoints, and Step 2 results.
- Produces: the complete review artifact directory and a verified per-seed FP reproduction table.

- [ ] **Step 1: Confirm the output directory is absent or empty**

Run:

```bash
python - <<'PY'
from pathlib import Path
p = Path('/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal')
files = [x for x in p.rglob('*') if x.is_file()] if p.exists() else []
assert not files, f'{p} contains {len(files)} files; use --overwrite only after confirming they are disposable'
print('output directory ready')
PY
```

Expected: `output directory ready`.

- [ ] **Step 2: Run the frozen CUDA export**

Run:

```bash
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 python scripts/export_fixed_threshold_false_positives.py \
  --normal-manifest /root/autodl-tmp/dmgr-data/patches-test-v1/patch_manifest.csv \
  --threshold-metrics /root/autodl-tmp/dmgr-data/reports/froc/augmentation_baselines_v1/froc_metrics.csv \
  --reference-results /root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_per_seed.csv \
  --run-dir /root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/augmentation-baselines-seed9201-patch-classifier \
  --run-dir /root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/augmentation-baselines-seed9202-patch-classifier \
  --run-dir /root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/augmentation-baselines-seed9203-patch-classifier \
  --run-dir /root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/augmentation-baselines-seed9204-patch-classifier \
  --run-dir /root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/augmentation-baselines-seed9205-patch-classifier \
  --seed 9201 --seed 9202 --seed 9203 --seed 9204 --seed 9205 \
  --output-dir /root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal \
  --expected-images 1136 \
  --fp-target 1.0 \
  --crop-size 80 \
  --stride 32 \
  --batch-size 512 \
  --nms-iou 0.3 \
  --component-filter light \
  --review-limit 250 \
  --device cuda
```

Expected: five seeds complete, the exporter reports FP/image reproduction errors no greater than `1e-6`, and prints every output path.

- [ ] **Step 3: Audit output schemas, counts, images, and locked config**

Run:

```bash
python - <<'PY'
import json
from pathlib import Path

import pandas as pd
from PIL import Image

root = Path('/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal')
candidates = pd.read_csv(root / 'false_positive_candidates.csv')
consensus = pd.read_csv(root / 'consensus_false_positives.csv')
summary = pd.read_csv(root / 'false_positive_summary_by_seed.csv')
annotations = pd.read_csv(root / 'annotation_template.csv').fillna('')
config = json.loads((root / 'config.json').read_text())
assert set(candidates.seed) == {9201, 9202, 9203, 9204, 9205}
assert config['expected_images'] == 1136
assert len(candidates) == int(summary['candidate_count'].sum())
assert not consensus.empty and consensus.seed_consensus.between(1, 5).all()
assert len(annotations) <= 250
assert (annotations[['visual_category', 'review_confidence', 'review_notes']] == '').all().all()
assert (config['crop_size'], config['stride'], config['nms_iou'], config['component_filter']) == (80, 32, 0.3, 'light')
for pattern in ('crops/**/*.png', 'contexts/*.png', 'contact_sheets/*.png'):
    path = next(root.glob(pattern))
    with Image.open(path) as image:
        image.verify()
print(f"artifact audit ok: candidates={len(candidates)} consensus={len(consensus)} review={len(annotations)}")
PY
```

Expected: prints `artifact audit ok` with non-zero counts.

- [ ] **Step 4: Run the full regression suite**

Run: `pytest -q`

Expected: all tests pass.

- [ ] **Step 5: Record the final artifact status**

Run: `git status --short` and `git log -3 --oneline`.

Expected: no uncommitted source changes; generated experiment artifacts remain outside Git under `/root/autodl-tmp`.
