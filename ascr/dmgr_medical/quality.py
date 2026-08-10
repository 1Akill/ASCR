"""Distribution-level quality metrics for generated grayscale patches."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np


_EPSILON = 1e-8
_PERCENTILES = (1, 5, 50, 95, 99)
_DC_DISK_NYQUIST_FRACTION = 0.05
_NEIGHBOR_SIZE = (32, 32)
_NEIGHBOR_QUERY_CHUNK_SIZE = 16
_NEIGHBOR_CHUNK_SIZE = 256


def _normalized_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a non-empty two-dimensional grayscale array")
    if not np.isfinite(array).all():
        raise ValueError("image values must be finite")

    if np.issubdtype(array.dtype, np.integer):
        if np.min(array) < 0:
            raise ValueError("image values must be in [0, 1] after normalization")
        maximum = np.iinfo(array.dtype).max
        normalized = array.astype(np.float64) / float(maximum)
    else:
        normalized = array.astype(np.float64)
        if np.min(normalized) < 0.0 or np.max(normalized) > 1.0:
            raise ValueError("floating-point image values must be in [0, 1]")
    return normalized


def _frequency_data(image: np.ndarray) -> tuple[float, float, np.ndarray]:
    height, width = image.shape
    power = np.abs(np.fft.fftshift(np.fft.fft2(image))) ** 2
    y, x = np.indices(image.shape)
    radius = np.hypot(y - height // 2, x - width // 2)
    nyquist = min(height, width) / 2.0

    total_power = float(power.sum())
    high_frequency_ratio = float(
        power[radius > 0.25 * nyquist].sum() / (total_power + _EPSILON)
    )

    dc_disk_radius = max(1.0, _DC_DISK_NYQUIST_FRACTION * nyquist)
    non_dc_power = power[radius > dc_disk_radius]
    if non_dc_power.size:
        periodic_peak_ratio = float(
            np.percentile(non_dc_power, 99.9, method="weibull")
            / (float(np.median(non_dc_power)) + _EPSILON)
        )
    else:
        periodic_peak_ratio = 0.0

    radius_bin = np.floor(radius).astype(np.int64)
    bin_count = int(radius_bin.max()) + 1
    radial_log_power = np.empty(bin_count, dtype=np.float64)
    log_power = np.log(power + _EPSILON)
    for index in range(bin_count):
        radial_log_power[index] = float(log_power[radius_bin == index].mean())

    return high_frequency_ratio, periodic_peak_ratio, radial_log_power


def _bright_spot_count(image: np.ndarray) -> float:
    median = float(np.median(image))
    mad = float(np.median(np.abs(image - median)))
    threshold = max(
        float(np.percentile(image, 99)),
        median + 4.0 * 1.4826 * mad,
    )
    if threshold >= float(np.max(image)):
        return 0.0

    mask = (image > threshold).astype(np.uint8)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:component_count, cv2.CC_STAT_AREA]
    return float(np.count_nonzero((areas >= 1) & (areas <= 25)))


def _metric_data(image: np.ndarray, kind: str) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    if kind not in {"global", "local"}:
        raise ValueError("kind must be 'global' or 'local'")
    normalized = _normalized_image(image)
    high_frequency_ratio, periodic_peak_ratio, radial_log_power = _frequency_data(normalized)

    metrics = {
        "intensity_mean": float(np.mean(normalized)),
        "intensity_std": float(np.std(normalized)),
        **{
            f"intensity_p{percentile:02d}": float(np.percentile(normalized, percentile))
            for percentile in _PERCENTILES
        },
        "laplacian_variance": float(cv2.Laplacian(normalized, cv2.CV_64F).var()),
        "high_frequency_ratio": high_frequency_ratio,
        "periodic_peak_ratio": periodic_peak_ratio,
    }
    if kind == "local":
        metrics["bright_spot_count"] = _bright_spot_count(normalized)
    if not np.isfinite(np.fromiter(metrics.values(), dtype=np.float64)).all():
        raise ValueError("computed metric values must be finite")
    return metrics, radial_log_power, normalized


def image_metrics(image: np.ndarray, kind: str) -> dict[str, float]:
    """Return normalized intensity, frequency, artifact, and Local spot metrics."""
    metrics, _, _ = _metric_data(image, kind)
    return metrics


def summarize_distribution(images: Sequence[np.ndarray], kind: str) -> dict[str, Any]:
    """Summarize image metrics, pooled intensity CDF, and radial log power."""
    if not images:
        raise ValueError("images must contain at least one image")

    rows: list[dict[str, float]] = []
    radial_curves: list[np.ndarray] = []
    normalized_images: list[np.ndarray] = []
    for image in images:
        metrics, radial_curve, normalized = _metric_data(image, kind)
        rows.append(metrics)
        radial_curves.append(radial_curve)
        normalized_images.append(normalized)

    radial_lengths = {curve.size for curve in radial_curves}
    if len(radial_lengths) != 1:
        raise ValueError("all images must produce radial curves with the same length")

    aggregates: dict[str, dict[str, float]] = {}
    for name in rows[0]:
        values = np.array([row[name] for row in rows], dtype=np.float64)
        aggregates[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "p05": float(np.percentile(values, 5)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
        }

    pixels = np.concatenate([image.ravel() for image in normalized_images])
    histogram, _ = np.histogram(pixels, bins=256, range=(0.0, 1.0))
    intensity_cdf = np.cumsum(histogram, dtype=np.float64) / (pixels.size + _EPSILON)
    radial_log_power_mean = np.mean(np.stack(radial_curves), axis=0)
    if not np.isfinite(intensity_cdf).all() or not np.isfinite(radial_log_power_mean).all():
        raise ValueError("computed distribution values must be finite")

    return {
        "rows": rows,
        "metrics": aggregates,
        "intensity_cdf": intensity_cdf,
        "radial_log_power_mean": radial_log_power_mean,
    }


def _finite_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} values must be finite")
    return array


def _validated_aggregates(summary: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    aggregates = summary["metrics"]
    for metric_name, statistics in aggregates.items():
        _finite_array(
            list(statistics.values()),
            f"{label} aggregate {metric_name}",
        )
    return aggregates


def compare_distributions(
    generated: Mapping[str, Any], validation: Mapping[str, Any]
) -> dict[str, float]:
    """Compare two summaries returned by :func:`summarize_distribution`.

    Raw image sequences are not accepted; callers must summarize them first.
    """
    generated_cdf = _finite_array(generated["intensity_cdf"], "intensity CDF")
    validation_cdf = _finite_array(validation["intensity_cdf"], "intensity CDF")
    generated_spectrum = _finite_array(
        generated["radial_log_power_mean"], "radial log spectrum"
    )
    validation_spectrum = _finite_array(
        validation["radial_log_power_mean"], "radial log spectrum"
    )
    if generated_cdf.shape != validation_cdf.shape:
        raise ValueError("intensity CDF shapes must match")
    if generated_spectrum.shape != validation_spectrum.shape:
        raise ValueError("radial log spectrum shapes must match")

    result = {
        "intensity_cdf_l1": float(np.sum(np.abs(generated_cdf - validation_cdf))),
        "radial_log_spectrum_mae": float(
            np.mean(np.abs(generated_spectrum - validation_spectrum))
        ),
    }

    generated_rows = generated["rows"]
    validation_rows = validation["rows"]
    generated_aggregates = _validated_aggregates(generated, "generated")
    validation_aggregates = _validated_aggregates(validation, "validation")
    if not generated_rows or not validation_rows:
        raise ValueError("summary rows must not be empty")
    if set(generated_rows[0]) != set(validation_rows[0]):
        raise ValueError("generated and validation scalar metrics must match")
    if set(generated_aggregates) != set(validation_aggregates):
        raise ValueError("generated and validation aggregate metrics must match")
    for name in validation_rows[0]:
        _finite_array([row[name] for row in generated_rows], f"generated {name}")
        validation_values = _finite_array(
            [row[name] for row in validation_rows], f"validation {name}"
        )
        validation_q25, validation_median, validation_q75 = np.percentile(
            validation_values, (25, 50, 75)
        )
        result[f"{name}_z_shift"] = float(
            (generated_aggregates[name]["p50"] - validation_median)
            / (validation_q75 - validation_q25 + _EPSILON)
        )

    if not np.isfinite(np.fromiter(result.values(), dtype=np.float64)).all():
        raise ValueError("comparison values must be finite")
    return result


def _neighbor_features(images: Sequence[np.ndarray]) -> np.ndarray:
    features = np.empty((len(images), 32 * 32), dtype=np.float32)
    for index, image in enumerate(images):
        normalized = _normalized_image(image)
        resized = cv2.resize(
            normalized,
            _NEIGHBOR_SIZE,
            interpolation=cv2.INTER_AREA,
        )
        features[index] = resized.reshape(-1)
    return features


def _nearest_feature_matches(
    queries: np.ndarray,
    references: np.ndarray,
    *,
    exclude_identity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    nearest_distances = np.full(queries.shape[0], np.inf, dtype=np.float64)
    nearest_indices = np.full(queries.shape[0], -1, dtype=np.int64)
    for query_start in range(0, queries.shape[0], _NEIGHBOR_QUERY_CHUNK_SIZE):
        query_chunk = queries[
            query_start : query_start + _NEIGHBOR_QUERY_CHUNK_SIZE
        ]
        query_stop = query_start + query_chunk.shape[0]

        for reference_start in range(
            0, references.shape[0], _NEIGHBOR_CHUNK_SIZE
        ):
            reference_chunk = references[
                reference_start : reference_start + _NEIGHBOR_CHUNK_SIZE
            ]
            squared_differences = (
                query_chunk[:, None, :] - reference_chunk[None, :, :]
            )
            np.square(squared_differences, out=squared_differences)
            distances = np.mean(squared_differences, axis=2, dtype=np.float64)

            if exclude_identity:
                overlap_start = max(query_start, reference_start)
                overlap_stop = min(
                    query_stop, reference_start + reference_chunk.shape[0]
                )
                diagonal = np.arange(overlap_start, overlap_stop)
                distances[
                    diagonal - query_start, diagonal - reference_start
                ] = np.inf

            chunk_indices = np.argmin(distances, axis=1)
            chunk_distances = distances[
                np.arange(query_chunk.shape[0]), chunk_indices
            ]
            current = nearest_distances[query_start:query_stop]
            improved = chunk_distances < current
            current[improved] = chunk_distances[improved]
            nearest_indices[query_start:query_stop][improved] = (
                reference_start + chunk_indices[improved]
            )

    return nearest_distances, nearest_indices


def _difference_hash(image: np.ndarray) -> int:
    normalized = _normalized_image(image)
    resized = cv2.resize(normalized, (9, 8), interpolation=cv2.INTER_AREA)
    comparisons = (resized[:, 1:] > resized[:, :-1]).reshape(-1)
    hash_value = 0
    for bit_index, bit in enumerate(comparisons):
        if bit:
            hash_value |= 1 << bit_index
    return hash_value


def _image_fingerprint(image: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(image))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(tuple(array.shape)).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def screen_nearest_neighbors(
    generated: Sequence[np.ndarray],
    validation: Sequence[np.ndarray],
    training: Sequence[np.ndarray],
    generated_names: Sequence[str],
    training_names: Sequence[str],
) -> dict[str, Any]:
    """Screen generated images for unusually close training-set matches."""
    for name, images in (
        ("generated", generated),
        ("validation", validation),
        ("training", training),
    ):
        if not images:
            raise ValueError(f"{name} must contain at least one image")
    if len(generated_names) != len(generated):
        raise ValueError("generated_names length must match generated length")
    if len(training_names) != len(training):
        raise ValueError("training_names length must match training length")

    generated_features = _neighbor_features(generated)
    validation_features = _neighbor_features(validation)
    training_features = _neighbor_features(training)

    validation_distances, _ = _nearest_feature_matches(
        validation_features, training_features
    )
    baseline = float(np.percentile(validation_distances, 1))
    generated_distances, training_indices = _nearest_feature_matches(
        generated_features, training_features
    )
    training_fingerprint_indices: dict[str, int] = {}
    for index, image in enumerate(training):
        training_fingerprint_indices.setdefault(_image_fingerprint(image), index)
    matches = []
    for generated_name, training_index, distance, generated_image in zip(
        generated_names,
        training_indices,
        generated_distances,
        generated,
        strict=True,
    ):
        exact_training_index = training_fingerprint_indices.get(
            _image_fingerprint(generated_image)
        )
        exact_training_match = exact_training_index is not None
        if exact_training_index is not None:
            training_index = exact_training_index
            distance = 0.0
        matches.append(
            {
                "generated_name": str(generated_name),
                "training_name": str(training_names[training_index]),
                "distance": float(distance),
                "exact_training_match": bool(exact_training_match),
                "suspicious": bool(
                    exact_training_match or distance <= baseline + _EPSILON
                ),
            }
        )

    generated_distances, generated_indices = _nearest_feature_matches(
        generated_features,
        generated_features,
        exclude_identity=True,
    )
    generated_neighbors = [
        {
            "generated_name": str(generated_names[index]),
            "neighbor_name": (
                str(generated_names[neighbor_index]) if neighbor_index >= 0 else None
            ),
            "distance": float(distance) if neighbor_index >= 0 else None,
        }
        for index, (neighbor_index, distance) in enumerate(
            zip(generated_indices, generated_distances, strict=True)
        )
    ]

    hashes = [_difference_hash(image) for image in generated]
    duplicate_pairs: list[dict[str, Any]] = []
    for first_index in range(len(generated)):
        for second_index in range(first_index + 1, len(generated)):
            hamming_distance = (hashes[first_index] ^ hashes[second_index]).bit_count()
            if hamming_distance <= 2:
                duplicate_pairs.append(
                    {
                        "first_name": str(generated_names[first_index]),
                        "second_name": str(generated_names[second_index]),
                        "hamming_distance": int(hamming_distance),
                        "exact": bool(
                            np.array_equal(
                                generated[first_index], generated[second_index]
                            )
                        ),
                    }
                )

    return {
        "baseline_percentile_01": baseline,
        "matches": matches,
        "generated_neighbors": generated_neighbors,
        "duplicate_pairs": duplicate_pairs,
    }
