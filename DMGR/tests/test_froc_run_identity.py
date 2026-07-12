from pathlib import Path

from dmgr_medical.evaluation.froc import _run_identity


def test_run_identity_preserves_directory_name(tmp_path: Path) -> None:
    run_dir = tmp_path / "seeddiag-sampler-9103-seed9101-patch-classifier"

    identity = _run_identity(run_dir)

    assert identity == {"run_name": run_dir.name, "seed": 9101}
