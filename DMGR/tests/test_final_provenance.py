from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_final_compute_and_provenance import (
    add_manifest_outputs,
    latex_escape,
    sha256_file,
)


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "value.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_manifest_rejects_duplicate_pair_ids(tmp_path: Path) -> None:
    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    image.write_bytes(b"image")
    mask.write_bytes(b"mask")
    frame = pd.DataFrame([
        {"sample_id": f"sample_{index:05d}", "pair_id": "duplicate", "image_path": image,
         "image_sha256": sha256_file(image), "mask_path": mask, "mask_sha256": sha256_file(mask)}
        for index in range(66)
    ])
    manifest = tmp_path / "manifest.csv"
    frame.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="66 unique locked pairs"):
        add_manifest_outputs([], set(), method="test", manifest=manifest, include_support=False)


def test_latex_escape() -> None:
    assert latex_escape("A_B & C") == r"A\_B \& C"
