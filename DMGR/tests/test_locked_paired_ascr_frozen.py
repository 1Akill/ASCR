from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.evaluate_locked_paired_ascr_frozen import verify_selection_lock


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_selection_lock_verifies_five_models_and_inputs(tmp_path: Path) -> None:
    inputs = {}
    for key in ("grid_registry", "global_manifest", "positive_manifest", "reference_froc"):
        path = tmp_path / f"{key}.txt"
        path.write_text(key)
        inputs[key] = str(path)
        inputs[f"{key}_sha256"] = _sha(path)
    models = []
    for seed in range(9201, 9206):
        run = tmp_path / f"seed{seed}"
        model = run / "paired_ascr" / "model.pt"
        model.parent.mkdir(parents=True)
        model.write_text(str(seed))
        models.append({"seed": seed, "run_dir": str(run), "model_sha256": _sha(model)})
    lock = tmp_path / "selection_lock.json"
    lock.write_text(json.dumps({
        "selection_complete": True, "frozen_test_used": False,
        "selected": {"epsilon_over_255": 2, "pair_delta": 0.1, "pair_lambda": 0.5},
        "models": models, "inputs": inputs,
    }))
    result = verify_selection_lock(lock)
    assert len(result["models"]) == 5


def test_selection_lock_rejects_changed_checkpoint(tmp_path: Path) -> None:
    # Reuse the valid fixture construction through a compact local setup.
    inputs = {}
    for key in ("grid_registry", "global_manifest", "positive_manifest", "reference_froc"):
        path = tmp_path / key
        path.write_text(key)
        inputs[key], inputs[f"{key}_sha256"] = str(path), _sha(path)
    models = []
    for seed in range(9201, 9206):
        model = tmp_path / f"seed{seed}" / "paired_ascr" / "model.pt"
        model.parent.mkdir(parents=True)
        model.write_text("original")
        models.append({"seed": seed, "run_dir": str(model.parents[1]), "model_sha256": _sha(model)})
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"selection_complete": True, "frozen_test_used": False,
                                "selected": {"epsilon_over_255": 2, "pair_delta": 0.1, "pair_lambda": 0.5},
                                "models": models, "inputs": inputs}))
    (tmp_path / "seed9201" / "paired_ascr" / "model.pt").write_text("changed")
    try:
        verify_selection_lock(lock)
    except ValueError as error:
        assert "checkpoint hash mismatch" in str(error)
    else:
        raise AssertionError("Changed checkpoint was accepted")
