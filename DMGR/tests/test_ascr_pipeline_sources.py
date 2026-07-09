from pathlib import Path

import numpy as np
from PIL import Image

from dmgr_medical.composition import generated_source_records


def _write_gray(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((4, 4), 128, dtype=np.uint8), mode="L").save(path)


def test_generated_source_records_use_directory_paths_and_manifest_metadata(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "generated"
    _write_gray(generated / "samples" / "sample_00000.png")
    _write_gray(generated / "samples" / "sample_00001.png")
    real_image = tmp_path / "real.png"
    _write_gray(real_image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "\n".join(
            [
                "kind,split,image_path,breast_density,laterality,view,pathology",
                f"global,val,{real_image},dense,LEFT,CC,BENIGN",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = generated_source_records(
        directory=generated,
        manifest=manifest,
        kind="global",
        split="val",
    )

    assert [record["path"].name for record in records] == [
        "sample_00000.png",
        "sample_00001.png",
    ]
    assert records[0]["metadata"]["breast_density"] == "dense"
    assert records[1]["metadata"]["laterality"] == "LEFT"


def test_generated_source_records_keep_manifest_only_sources(tmp_path: Path) -> None:
    real_image = tmp_path / "real.png"
    _write_gray(real_image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "\n".join(
            [
                "kind,split,image_path,breast_density,laterality,view,pathology",
                f"local,train,{real_image},fatty,RIGHT,MLO,MALIGNANT",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = generated_source_records(
        directory=None,
        manifest=manifest,
        kind="local",
        split="train",
    )

    assert [record["path"] for record in records] == [real_image.resolve()]
    assert records[0]["metadata"]["view"] == "MLO"
