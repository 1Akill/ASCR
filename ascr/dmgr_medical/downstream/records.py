"""Record definitions and manifest readers for downstream patch training."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch


@dataclass(frozen=True)
class Record:
    image_path: str
    label: int
    source: str
    crop_top: int
    crop_left: int
    crop_size: int
    sample_id: str
    alternate_image_path: str | None = None
    alternate_probability: float = 0.0
    strength_component: int | None = None
    calc_type: str | None = None


def _stable_int(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _resolve(path: str | Path, base: Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else base / value


def local_records(manifest: Path, split: str, *, source: str) -> list[Record]:
    frame = pd.read_csv(manifest)
    selected = frame[(frame["kind"] == "local") & (frame["split"] == split)].copy()
    if selected.empty:
        raise ValueError(f"No local records for split={split!r}: {manifest}")
    return [
        Record(
            image_path=str(_resolve(row["image_path"], manifest.parent)),
            label=1,
            source=source,
            crop_top=0,
            crop_left=0,
            crop_size=int(row.get("height", 80)),
            sample_id=str(row["patch_id"]),
        )
        for _, row in selected.iterrows()
    ]


def oversampled_positive_records(
    records: list[Record], *, limit: int, seed: int
) -> list[Record]:
    if not records:
        raise ValueError("positive records must not be empty")
    generator = torch.Generator().manual_seed(seed)
    result: list[Record] = []
    while len(result) < limit:
        for index in torch.randperm(len(records), generator=generator).tolist():
            original = records[index]
            result.append(
                Record(
                    image_path=original.image_path,
                    label=1,
                    source="real_positive_oversample",
                    crop_top=original.crop_top,
                    crop_left=original.crop_left,
                    crop_size=original.crop_size,
                    sample_id=f"oversample_{len(result):05d}_{original.sample_id}",
                )
            )
            if len(result) == limit:
                break
    return result


def global_negative_records(
    manifest: Path,
    split: str,
    *,
    image_size: int,
    seed: int,
    source: str,
) -> list[Record]:
    frame = pd.read_csv(manifest)
    selected = frame[(frame["kind"] == "global") & (frame["split"] == split)].copy()
    if selected.empty:
        raise ValueError(f"No global records for split={split!r}: {manifest}")
    records: list[Record] = []
    for _, row in selected.iterrows():
        height, width = int(row.get("height", 256)), int(row.get("width", 256))
        if height < image_size or width < image_size:
            raise ValueError(f"Global patch smaller than crop: {row['image_path']}")
        key = str(row["patch_id"])
        if split == "val":
            top, left = (height - image_size) // 2, (width - image_size) // 2
        else:
            value = _stable_int(key, seed)
            top = value % (height - image_size + 1)
            left = (value // 9973) % (width - image_size + 1)
        records.append(
            Record(
                image_path=str(_resolve(row["image_path"], manifest.parent)),
                label=0,
                source=source,
                crop_top=int(top),
                crop_left=int(left),
                crop_size=image_size,
                sample_id=key,
            )
        )
    return records


def negative_records_from_manifest(
    path: Path,
    *,
    image_size: int,
    validation_patch_ids: set[str],
    validation_patient_ids: set[str],
    source: str = "real_global_train_normal_crop_manifest",
) -> list[Record]:
    frame = pd.read_csv(path)
    required = {
        "sample_id", "source_patch_id", "patient_id", "image_path", "split",
        "crop_top", "crop_left", "crop_size", "height", "width",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"negative crop manifest missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("negative crop manifest is empty")
    if frame["sample_id"].duplicated().any():
        raise ValueError("negative crop manifest sample IDs must be unique")
    if not bool(frame["split"].eq("train").all()):
        raise ValueError("negative crop manifest rows must use split=train")
    if not bool(frame["crop_size"].astype(int).eq(image_size).all()):
        raise ValueError("negative crop manifest crop size must match image_size")
    top, left = frame["crop_top"].astype(int), frame["crop_left"].astype(int)
    size = frame["crop_size"].astype(int)
    height, width = frame["height"].astype(int), frame["width"].astype(int)
    if not bool(((top >= 0) & (left >= 0) & (top + size <= height) & (left + size <= width)).all()):
        raise ValueError("negative crop manifest contains out-of-bounds crops")
    source_ids = set(frame["source_patch_id"].astype(str))
    patient_ids = {
        value for value in frame["patient_id"].dropna().astype(str)
        if value and value != "nan"
    }
    if source_ids & validation_patch_ids or patient_ids & validation_patient_ids:
        raise ValueError("negative crop manifest overlaps validation records")
    records: list[Record] = []
    for _, row in frame.iterrows():
        image_path = Path(str(row["image_path"]))
        if not image_path.is_absolute():
            image_path = (path.parent / image_path).resolve()
        records.append(
            Record(
                image_path=str(image_path), label=0, source=source,
                crop_top=int(row["crop_top"]), crop_left=int(row["crop_left"]),
                crop_size=int(row["crop_size"]), sample_id=str(row["sample_id"]),
            )
        )
    return records


def manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synthetic_positive_records(
    manifest: Path, *, source: str, limit: int | None
) -> list[Record]:
    frame = pd.read_csv(manifest)
    if limit is not None:
        frame = frame.head(limit)
    required = {"image_path", "top", "left", "patch_size", "sample_id"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Synthetic manifest missing columns: {sorted(missing)}")
    records: list[Record] = []
    for _, row in frame.iterrows():
        alternate = row.get("alternate_image_path")
        alternate_path = (
            None
            if alternate is None or pd.isna(alternate) or not str(alternate)
            else str(_resolve(str(alternate), manifest.parent))
        )
        probability = float(row.get("alternate_probability", 0.0))
        if not 0.0 <= probability <= 1.0:
            raise ValueError("alternate_probability must be in [0, 1]")
        if alternate_path is None and probability != 0.0:
            raise ValueError(
                "alternate_probability requires alternate_image_path"
            )
        component_raw = row.get("conditional_component")
        component = (
            None
            if component_raw is None or pd.isna(component_raw)
            else int(component_raw)
        )
        calc_raw = row.get("calc_type")
        calc_type = (
            None
            if calc_raw is None or pd.isna(calc_raw) or not str(calc_raw).strip()
            else str(calc_raw)
        )
        records.append(
            Record(
                image_path=str(_resolve(row["image_path"], manifest.parent)),
                label=1,
                source=source,
                crop_top=int(row["top"]),
                crop_left=int(row["left"]),
                crop_size=int(row["patch_size"]),
                sample_id=str(row["sample_id"]),
                alternate_image_path=alternate_path,
                alternate_probability=probability,
                strength_component=component,
                calc_type=calc_type,
            )
        )
    if not records:
        raise ValueError(f"No synthetic records loaded: {manifest}")
    return records


def counterfactual_negative_records(
    manifest: Path,
    *,
    source: str,
    limit: int | None,
    expected_positive_ids: set[str],
) -> list[Record]:
    """Load lesion-null carrier twins and verify their positive counterparts."""
    frame = pd.read_csv(manifest)
    if limit is not None:
        frame = frame.head(limit)
    required = {
        "image_path",
        "top",
        "left",
        "patch_size",
        "sample_id",
        "positive_sample_id",
        "pair_id",
        "label",
        "branch",
        "outside_support_max_abs",
        "identity_tolerance",
    }
    if missing := required - set(frame.columns):
        raise ValueError(
            f"Counterfactual manifest missing columns: {sorted(missing)}"
        )
    if frame.empty:
        raise ValueError(f"No counterfactual records loaded: {manifest}")
    if frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("Counterfactual sample IDs must be unique")
    if frame["pair_id"].astype(str).duplicated().any():
        raise ValueError("Counterfactual pair IDs must be unique")
    if not bool(frame["label"].astype(int).eq(0).all()):
        raise ValueError("Counterfactual records must all have label=0")
    if not bool(frame["branch"].astype(str).eq("lesion_null").all()):
        raise ValueError("Counterfactual records must use branch=lesion_null")
    positive_ids = set(frame["positive_sample_id"].astype(str))
    if missing_positive := positive_ids - expected_positive_ids:
        raise ValueError(
            "Counterfactual manifest refers to missing positive samples: "
            f"{sorted(missing_positive)[:5]}"
        )
    differences = frame["outside_support_max_abs"].astype(float)
    tolerances = frame["identity_tolerance"].astype(float)
    if not bool((differences <= tolerances).all()):
        raise ValueError("Counterfactual manifest contains failed identity checks")
    return [
        Record(
            image_path=str(_resolve(row["image_path"], manifest.parent)),
            label=0,
            source=source,
            crop_top=int(row["top"]),
            crop_left=int(row["left"]),
            crop_size=int(row["patch_size"]),
            sample_id=str(row["sample_id"]),
        )
        for _, row in frame.iterrows()
    ]


def named_manifest(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("Expected NAME=PATH for synthetic manifest")
    name, value = spec.split("=", 1)
    if not name:
        raise ValueError("Synthetic manifest name must not be empty")
    return name, Path(value)
