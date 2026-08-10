from pathlib import Path

import pandas as pd


REPO = Path(__file__).resolve().parents[1]


def test_script_registry_covers_every_top_level_script() -> None:
    registry = pd.read_csv(REPO / "scripts" / "registry.csv")
    expected = {path.name for path in (REPO / "scripts").glob("*.py")}

    assert not registry.path.duplicated().any()
    assert set(registry.path) == expected
    assert set(registry.lifecycle) <= {
        "internal", "stable_entrypoint", "retained_reproducibility"
    }


def test_config_registry_covers_every_yaml_config() -> None:
    registry = pd.read_csv(REPO / "confs" / "registry.csv")
    expected = {
        str(path.relative_to(REPO / "confs"))
        for pattern in ("*.yml", "*.yaml")
        for path in (REPO / "confs").rglob(pattern)
    }

    assert not registry.path.duplicated().any()
    assert set(registry.path) == expected
