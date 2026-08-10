"""Detector-free diagnostics for transporting an ASCR lesion residual."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

@dataclass(frozen=True)
class TransportThresholds:
    """Predeclared engineering gates for the residual-transport kill test."""

    pass_cosine_p05: float = 0.98
    kill_cosine_p05: float = 0.95
    pass_clipping_p95: float = 0.02
    kill_clipping_p95: float = 0.10
    pass_snr_low: float = 0.80
    pass_snr_high: float = 1.25
    kill_snr_low: float = 0.50
    kill_snr_high: float = 1.50
    pass_fraction: float = 0.80
    kill_fraction: float = 0.50
    pass_boundary_excess_p95: float = 0.10


@dataclass(frozen=True)
class HarmonicExtensionOperator:
    """Geometry-only linear map for a discrete harmonic transition ring."""

    original_indices: np.ndarray
    transition_indices: np.ndarray
    source_indices: np.ndarray
    weights: np.ndarray
    boundary_mask: np.ndarray


def _validate_images(*images: np.ndarray) -> None:
    if not images or any(image.ndim != 2 for image in images):
        raise ValueError("transport inputs must be two-dimensional grayscale images")
    shape = images[0].shape
    if any(image.shape != shape for image in images[1:]):
        raise ValueError("transport inputs must have matching shapes")


def support_ring(support_mask: np.ndarray, *, width: int = 5) -> np.ndarray:
    """Return a ring immediately outside a non-empty binary support mask."""
    if support_mask.ndim != 2 or width <= 0:
        raise ValueError("support mask must be 2D and ring width must be positive")
    support = support_mask > 0
    if not support.any():
        raise ValueError("support mask is empty")
    kernel = np.ones((2 * int(width) + 1, 2 * int(width) + 1), np.uint8)
    return (cv2.dilate(support.astype(np.uint8), kernel) > 0) & ~support


def lesion_support_envelope(
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> np.ndarray:
    """Build a parameter-free C1 envelope fixed by lesion/support geometry.

    The envelope is one on the lesion, zero outside and on the inner support
    boundary, and uses a quintic smootherstep through the transition region.
    It therefore changes the residual representation instead of adding a
    tunable boundary penalty.
    """
    _validate_images(lesion_mask, support_mask)
    lesion = lesion_mask > 0
    support = support_mask > 0
    if not lesion.any() or not support.any() or not np.all(lesion <= support):
        raise ValueError("lesion must be non-empty and contained in support")
    boundary = support & ~(
        cv2.erode(
            support.astype(np.uint8),
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    if np.any(lesion & boundary):
        raise ValueError("support must provide at least a one-pixel margin around lesion")
    distance_inside = cv2.distanceTransform(support.astype(np.uint8), cv2.DIST_L2, 5)
    distance_inside = np.maximum(distance_inside - 1.0, 0.0)
    distance_to_lesion = cv2.distanceTransform((~lesion).astype(np.uint8), cv2.DIST_L2, 5)
    denominator = distance_inside + distance_to_lesion
    coordinate = np.divide(
        distance_inside,
        denominator,
        out=np.zeros_like(distance_inside, dtype=np.float32),
        where=denominator > 1e-8,
    )
    coordinate = np.clip(coordinate, 0.0, 1.0)
    envelope = coordinate**3 * (10.0 - 15.0 * coordinate + 6.0 * coordinate**2)
    envelope[lesion] = 1.0
    envelope[~support] = 0.0
    envelope[boundary] = 0.0
    return envelope.astype(np.float32)


def apply_residual_envelope(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reparameterize a carrier residual with the geometry-fixed envelope."""
    _validate_images(image, carrier, lesion_mask, support_mask)
    envelope = lesion_support_envelope(lesion_mask, support_mask)
    residual = image.astype(np.float32) - carrier.astype(np.float32)
    values = carrier.astype(np.float32) + envelope * residual
    rendered = np.rint(np.clip(values, 0.0, 255.0)).astype(np.uint8)
    rendered[envelope == 0.0] = carrier[envelope == 0.0]
    return rendered, envelope


def apply_margin_repaired_residual_envelope(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
    *,
    required_margin: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create the minimal transition state needed by the C1 envelope.

    The support is dilated only until every lesion pixel has the requested
    discrete margin. Added pixels inherit the nearest original-support
    residual before the geometry-fixed envelope tapers it to zero.
    """
    _validate_images(image, carrier, lesion_mask, support_mask)
    lesion = lesion_mask > 0
    original_support = support_mask > 0
    repaired_support = repair_support_margin(
        lesion,
        original_support,
        required_margin=required_margin,
    )

    residual = image.astype(np.float32) - carrier.astype(np.float32)
    nearest = ndimage.distance_transform_edt(
        ~original_support,
        return_distances=False,
        return_indices=True,
    )
    extended = residual.copy()
    added = repaired_support & ~original_support
    extended[added] = residual[nearest[0][added], nearest[1][added]]
    envelope = lesion_support_envelope(lesion, repaired_support)
    values = carrier.astype(np.float32) + envelope * extended
    rendered = np.rint(np.clip(values, 0.0, 255.0)).astype(np.uint8)
    rendered[~repaired_support] = carrier[~repaired_support]
    return rendered, envelope, repaired_support


def repair_support_margin(
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
    *,
    required_margin: float = 3.0,
) -> np.ndarray:
    """Minimally expand support until the lesion has a fixed inner margin."""
    _validate_images(lesion_mask, support_mask)
    lesion = lesion_mask > 0
    support = support_mask > 0
    if not lesion.any() or not support.any() or not np.all(lesion <= support):
        raise ValueError("lesion must be non-empty and contained in support")
    if required_margin < 2.0:
        raise ValueError("required margin must provide at least two transition pixels")
    repaired = support.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(max(lesion.shape)):
        distance = cv2.distanceTransform(repaired.astype(np.uint8), cv2.DIST_L2, 5)
        if float(distance[lesion].min()) >= float(required_margin):
            return repaired
        expanded = cv2.dilate(repaired.astype(np.uint8), kernel) > 0
        if np.array_equal(expanded, repaired):
            raise ValueError("image boundary prevents the required lesion/support margin")
        repaired = expanded
    raise ValueError("failed to construct the required support margin")


def nearest_support_source_indices(support_mask: np.ndarray) -> np.ndarray:
    """Return flattened nearest-support indices for deterministic residual extension."""
    if support_mask.ndim != 2:
        raise ValueError("support mask must be two-dimensional")
    support = support_mask > 0
    if not support.any():
        raise ValueError("support mask is empty")
    nearest = ndimage.distance_transform_edt(
        ~support,
        return_distances=False,
        return_indices=True,
    )
    return np.ravel_multi_index(nearest, support.shape).astype(np.int64)


def build_harmonic_extension_operator(
    original_support_mask: np.ndarray,
    repaired_support_mask: np.ndarray,
) -> HarmonicExtensionOperator:
    """Precompute the exact 4-neighbour Dirichlet harmonic extension map."""
    _validate_images(original_support_mask, repaired_support_mask)
    original = original_support_mask > 0
    repaired = repaired_support_mask > 0
    if not original.any() or not np.all(original <= repaired):
        raise ValueError("original support must be non-empty and contained in repaired support")
    eroded = cv2.erode(
        repaired.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    boundary = repaired & ~eroded
    transition = repaired & ~original & ~boundary
    if not transition.any():
        raise ValueError("repaired support must contain a non-empty harmonic transition")

    height, width = repaired.shape
    transition_flat = np.flatnonzero(transition)
    transition_row = {int(index): row for row, index in enumerate(transition_flat)}
    source_set: set[int] = set()
    neighbours: list[list[tuple[str, int]]] = []
    for flat_index in transition_flat:
        y, x = divmod(int(flat_index), width)
        item_neighbours: list[tuple[str, int]] = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width):
                continue
            neighbour_flat = ny * width + nx
            if transition[ny, nx]:
                item_neighbours.append(("transition", neighbour_flat))
            elif original[ny, nx]:
                item_neighbours.append(("source", neighbour_flat))
                source_set.add(neighbour_flat)
        neighbours.append(item_neighbours)
    source_flat = np.asarray(sorted(source_set), dtype=np.int64)
    if source_flat.size == 0:
        raise ValueError("harmonic transition is disconnected from original support")
    source_column = {int(index): col for col, index in enumerate(source_flat)}

    a_rows: list[int] = []
    a_cols: list[int] = []
    a_values: list[float] = []
    c_rows: list[int] = []
    c_cols: list[int] = []
    c_values: list[float] = []
    for row, item_neighbours in enumerate(neighbours):
        a_rows.append(row)
        a_cols.append(row)
        a_values.append(4.0)
        for kind, flat_index in item_neighbours:
            if kind == "transition":
                a_rows.append(row)
                a_cols.append(transition_row[flat_index])
                a_values.append(-1.0)
            else:
                c_rows.append(row)
                c_cols.append(source_column[flat_index])
                c_values.append(1.0)
    size = len(transition_flat)
    system = sparse.csr_matrix((a_values, (a_rows, a_cols)), shape=(size, size))
    coupling = sparse.csr_matrix(
        (c_values, (c_rows, c_cols)), shape=(size, len(source_flat))
    )
    weights = sparse_linalg.splu(system.tocsc()).solve(coupling.toarray())
    if not np.isfinite(weights).all():
        raise ValueError("harmonic extension solve produced non-finite weights")
    return HarmonicExtensionOperator(
        original_indices=np.flatnonzero(original).astype(np.int64),
        transition_indices=transition_flat.astype(np.int64),
        source_indices=source_flat,
        weights=weights.astype(np.float32),
        boundary_mask=boundary,
    )


def taper_harmonic_extension_operator(
    operator: HarmonicExtensionOperator,
    envelope: np.ndarray,
) -> HarmonicExtensionOperator:
    """Apply a fixed scalar envelope to harmonic transition rows only."""
    if envelope.ndim != 2 or envelope.size <= int(operator.transition_indices.max()):
        raise ValueError("envelope shape does not cover harmonic transition indices")
    values = envelope.astype(np.float32, copy=False).ravel()[
        operator.transition_indices
    ]
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("harmonic taper envelope must be in [0, 1]")
    return HarmonicExtensionOperator(
        original_indices=operator.original_indices,
        transition_indices=operator.transition_indices,
        source_indices=operator.source_indices,
        weights=(operator.weights * values[:, None]).astype(np.float32),
        boundary_mask=operator.boundary_mask,
    )


def context_features(image: np.ndarray, support_mask: np.ndarray) -> np.ndarray:
    """Measure local tissue context without inspecting detector responses."""
    _validate_images(image, support_mask)
    support = support_mask > 0
    ring = support_ring(support, width=5)
    selected = ring if ring.any() else ~support
    normalized = image.astype(np.float32) / 255.0
    lowpass = cv2.GaussianBlur(normalized, (0, 0), sigmaX=1.2, sigmaY=1.2)
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    values = normalized[selected]
    return np.asarray(
        [
            float(values.mean()),
            float(values.std()),
            float(np.abs(normalized - lowpass)[selected].mean()),
            float(np.hypot(gx, gy)[selected].mean()),
        ],
        dtype=np.float64,
    )


def deterministic_pool_indices(
    source_id: str,
    target_ids: list[str],
    *,
    pool_size: int,
) -> list[int]:
    """Choose a reproducible candidate pool without consuming a random seed."""
    if pool_size <= 0 or pool_size > len(target_ids):
        raise ValueError("pool_size must be in [1, number of targets]")
    ranked = sorted(
        range(len(target_ids)),
        key=lambda index: hashlib.sha256(
            f"{source_id}\0{target_ids[index]}".encode("utf-8")
        ).digest(),
    )
    return ranked[:pool_size]


def nearest_context_indices(
    source_features: np.ndarray,
    candidate_features: np.ndarray,
    candidate_indices: list[int],
    *,
    count: int,
) -> list[int]:
    """Select nearest contexts after robust within-pool feature scaling."""
    source = np.asarray(source_features, dtype=np.float64)
    candidates = np.asarray(candidate_features, dtype=np.float64)
    if source.ndim != 1 or candidates.ndim != 2 or candidates.shape[1] != len(source):
        raise ValueError("source and candidate feature dimensions do not match")
    if len(candidates) != len(candidate_indices) or not 0 < count <= len(candidates):
        raise ValueError("candidate indices/count do not match feature rows")
    center = np.median(candidates, axis=0)
    scale = 1.4826 * np.median(np.abs(candidates - center), axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    distances = np.square((candidates - source[None, :]) / scale[None, :]).sum(axis=1)
    order = sorted(
        range(len(candidates)),
        key=lambda row: (float(distances[row]), int(candidate_indices[row])),
    )
    return [candidate_indices[row] for row in order[:count]]


def transport_residual(
    image: np.ndarray,
    carrier: np.ndarray,
    target_background: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add the source carrier residual to a target and expose clipping loss."""
    _validate_images(image, carrier, target_background, support_mask)
    support = support_mask > 0
    if not support.any():
        raise ValueError("support mask is empty")
    residual = image.astype(np.float32) - carrier.astype(np.float32)
    residual[~support] = 0.0
    unclipped = target_background.astype(np.float32) + residual
    rendered = target_background.copy()
    rendered[support] = np.rint(np.clip(unclipped[support], 0.0, 255.0)).astype(np.uint8)
    realized = rendered.astype(np.float32) - target_background.astype(np.float32)
    return rendered, residual, realized


def _gradient(image: np.ndarray) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _residual_signal_and_components(
    residual: np.ndarray,
    background: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
) -> tuple[float, int]:
    normalized = residual.astype(np.float32) / 255.0
    highpass = normalized - cv2.GaussianBlur(normalized, (0, 0), sigmaX=1.2, sigmaY=1.2)
    background_normalized = background.astype(np.float32) / 255.0
    background_highpass = background_normalized - cv2.GaussianBlur(
        background_normalized, (0, 0), sigmaX=1.2, sigmaY=1.2
    )
    ring = support_ring(support, width=5)
    reference = background_highpass[ring] if ring.any() else background_highpass[~support]
    median = float(np.median(reference)) if reference.size else 0.0
    mad = float(np.median(np.abs(reference - median))) if reference.size else 0.0
    noise = max(1.4826 * mad, 1.0 / 255.0)
    positive = np.maximum(highpass[lesion], 0.0)
    top_count = min(len(positive), max(1, min(64, max(8, round(len(positive) * 0.01)))))
    signal = float(np.partition(positive, -top_count)[-top_count:].mean())
    threshold = 4.0 * noise
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        ((highpass > threshold) & support).astype(np.uint8), connectivity=8
    )
    components = int(
        sum(1 for label in range(1, count) if 1 <= stats[label, cv2.CC_STAT_AREA] <= 256)
    )
    return signal / noise, components


def transport_metrics(
    image: np.ndarray,
    carrier: np.ndarray,
    target_background: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> dict[str, float]:
    """Quantify residual fidelity, visibility, morphology, and boundary seams."""
    _validate_images(image, carrier, target_background, lesion_mask, support_mask)
    lesion = lesion_mask > 0
    support = support_mask > 0
    if not lesion.any() or not np.all(lesion <= support):
        raise ValueError("lesion must be non-empty and contained in support")
    rendered, residual, realized = transport_residual(
        image, carrier, target_background, support
    )
    source_values = residual[support].astype(np.float64)
    realized_values = realized[support].astype(np.float64)
    denominator = float(np.linalg.norm(source_values) * np.linalg.norm(realized_values))
    cosine = (
        float(np.dot(source_values, realized_values) / denominator)
        if denominator > 1e-12
        else 1.0
    )
    clipping = ((target_background.astype(np.float32) + residual) < 0.0) | (
        (target_background.astype(np.float32) + residual) > 255.0
    )
    source_snr, source_components = _residual_signal_and_components(
        residual, carrier, lesion, support
    )
    transported_snr, transported_components = _residual_signal_and_components(
        realized, target_background, lesion, support
    )
    boundary = support & ~(cv2.erode(support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    target_boundary = float(
        np.abs(_gradient(rendered) - _gradient(target_background))[boundary].mean()
    )
    target_ring = support_ring(support, width=5)
    target_context_gradient = float(_gradient(target_background)[target_ring].mean())
    outside = ~support
    component_tolerance = max(1, int(np.ceil(0.25 * max(source_components, 1))))
    return {
        "residual_cosine": cosine,
        "residual_nrmse": float(
            np.linalg.norm(realized_values - source_values)
            / max(np.linalg.norm(source_values), 1e-12)
        ),
        "clipping_fraction": float(clipping[support].mean()),
        "lesion_snr_source": source_snr,
        "lesion_snr_transported": transported_snr,
        "lesion_snr_retention": float(transported_snr / max(source_snr, 1e-8)),
        "source_component_count": float(source_components),
        "transported_component_count": float(transported_components),
        "component_count_stable": float(
            abs(transported_components - source_components) <= component_tolerance
        ),
        "transported_boundary_gradient": target_boundary,
        "target_context_gradient": target_context_gradient,
        "boundary_gradient_excess": float(
            target_boundary / max(target_context_gradient, 1.0 / 255.0)
        ),
        "outside_support_max_abs_uint8": float(
            np.abs(rendered[outside].astype(np.int16) - target_background[outside].astype(np.int16)).max(initial=0)
        ),
    }


def decide_transport(summary: dict[str, float], thresholds: TransportThresholds) -> str:
    """Return pass, kill, or inconclusive without selecting a best setting."""
    if summary["outside_support_max_abs_uint8"] > 0:
        return "kill"
    if (
        summary["residual_cosine_p05"] < thresholds.kill_cosine_p05
        or summary["clipping_fraction_p95"] > thresholds.kill_clipping_p95
        or summary["snr_kill_range_fraction"] < thresholds.kill_fraction
        or summary["component_stable_fraction"] < thresholds.kill_fraction
    ):
        return "kill"
    if (
        summary["residual_cosine_p05"] >= thresholds.pass_cosine_p05
        and summary["clipping_fraction_p95"] <= thresholds.pass_clipping_p95
        and summary["snr_pass_range_fraction"] >= thresholds.pass_fraction
        and summary["component_stable_fraction"] >= thresholds.pass_fraction
        and summary["boundary_gradient_excess_p95"] <= thresholds.pass_boundary_excess_p95
    ):
        return "pass"
    return "inconclusive"
