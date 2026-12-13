"""Pixel uncertainty and region analysis for the segmentation runs.

Comes out of "where is the confusion?": the M4D results put look-alike at ~36 IoU
and over-predict it about two-fold, mostly out of sea, so the question is whether
that ambiguity sits in particular objects, on object boundaries, or in whole
scenes.

This module is deliberately numpy-only - no torch, no matplotlib, no rasterio, no
scipy. What it consumes is written by ``src.evaluate --save-probabilities``: one
``probs/<sample_id>.npz`` per image holding

* ``probs``  the full softmax, shape ``(C, H, W)``, float16 (or uint8 = p*255),
* ``target`` the ground-truth class map, uint8, ``(H, W)``,
* ``image``  the input band, uint8, ``(H, W)``,

cropped to the real image size. A notebook on a laptop with numpy and matplotlib
can therefore re-derive every number and figure here without a GPU, torch, the
dataset or the checkpoint.

Vocabulary:

* **entropy** - Shannon entropy of the pixel's class distribution, nats.
  ``normalized_entropy`` divides by ``log(C)``, so 1.0 is a uniform distribution.
* **margin** - ``p(1st) - p(2nd)``: small where two classes compete.
* **category** - the pixel's verdict, see :data:`CATEGORY_NAMES`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

#: Verdict of a pixel: right or wrong, and whether the model is undecided about it.
#: The index is the code :func:`categorize` writes.
CATEGORY_NAMES = ("correct_confident", "correct_ambiguous", "wrong_ambiguous", "wrong_confident")
CORRECT_CATEGORIES = (0, 1)
WRONG_CATEGORIES = (2, 3)
AMBIGUOUS_CATEGORIES = (1, 2)

#: Defaults: half the maximum (normalized) entropy, and a leading class that beats
#: the runner-up by no more than 0.2. Both are CLI flags in ``src.evaluate`` so a
#: table always states which cut produced it.
DEFAULT_ENTROPY_THRESHOLD = 0.5
DEFAULT_MARGIN_THRESHOLD = 0.2

#: Default "this is an object, not speckle" area.
DEFAULT_MIN_AREA = 50

PAYLOAD_PROBS = "probs"
PAYLOAD_TARGET = "target"
PAYLOAD_IMAGE = "image"
PAYLOAD_LAYOUTS = ("probs", "probs+target", "probs+target+image")
PROB_DTYPES = ("float16", "uint8")


# --------------------------------------------------------------------------- #
# probabilities and per-pixel uncertainty
# --------------------------------------------------------------------------- #
def check_probs(probs: np.ndarray) -> np.ndarray:
    """Validate a ``(C, H, W)`` probability array and return it as float32.

    Called at the boundaries (payload loading, sample analysis); the helpers below
    take the validated array as given.
    """
    array = np.asarray(probs, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"expected a (C, H, W) probability array, got shape {array.shape}")
    share = array.sum(axis=0)
    if not np.allclose(share, 1.0, atol=2e-2):
        raise ValueError(f"class axis does not sum to 1 (got {share.min():.4f}..{share.max():.4f})")
    return array


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    """Softmax over the class axis of a ``(C, H, W)`` logit array, float32 out."""
    array = np.asarray(logits, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"expected a (C, H, W) logit array, got shape {array.shape}")
    array = array - array.max(axis=0, keepdims=True)
    exponentiated = np.exp(array)
    return (exponentiated / exponentiated.sum(axis=0, keepdims=True)).astype(np.float32)


def predicted_class(probs: np.ndarray) -> np.ndarray:
    """Argmax class id per pixel."""
    return np.asarray(probs).argmax(axis=0).astype(np.int64)


def _entropy(array: np.ndarray) -> np.ndarray:
    return -(array * np.log(np.clip(array, 1e-12, None))).sum(axis=0)


def _margin(array: np.ndarray) -> np.ndarray:
    ordered = np.partition(array, -2, axis=0)
    return ordered[-1] - ordered[-2]


def entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy per pixel, in nats."""
    return _entropy(check_probs(probs))


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Entropy scaled to ``[0, 1]`` by ``log(C)``, 1.0 = uniform over the classes stored."""
    array = check_probs(probs)
    return _entropy(array) / np.log(float(array.shape[0]))


def margin(probs: np.ndarray) -> np.ndarray:
    """Difference between the two highest class probabilities per pixel."""
    return _margin(check_probs(probs))


def categorize(
    probs: np.ndarray,
    target: np.ndarray,
    *,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> np.ndarray:
    """Per-pixel verdict as a uint8 map, see :data:`CATEGORY_NAMES`.

    A pixel is *ambiguous* when its normalized entropy reaches ``entropy_threshold``
    or its margin falls to ``margin_threshold``; *wrong* when the argmax disagrees
    with ``target``. The two are independent, which is the point: a confidently
    wrong pixel and a coin-flip pixel call for different fixes.
    """
    array = check_probs(probs)
    target = np.asarray(target)
    if target.shape != array.shape[1:]:
        raise ValueError(f"target shape {target.shape} does not match the probabilities {array.shape[1:]}")
    wrong = predicted_class(array) != target
    ambiguous = (_entropy(array) / np.log(float(array.shape[0])) >= entropy_threshold) | (
        _margin(array) <= margin_threshold
    )
    return np.where(wrong, 2 + (~ambiguous).astype(np.uint8), ambiguous.astype(np.uint8)).astype(np.uint8)


def category_counts(categories: np.ndarray) -> dict[str, int]:
    """Pixels per category name."""
    counts = np.bincount(np.asarray(categories).ravel(), minlength=len(CATEGORY_NAMES))
    return {name: int(counts[code]) for code, name in enumerate(CATEGORY_NAMES)}


def pixel_summary(
    probs: np.ndarray,
    target: np.ndarray,
    *,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> dict[str, float]:
    """Image-level uncertainty numbers: the ones ``src.evaluate`` puts in its CSV."""
    array = check_probs(probs)
    categories = categorize(
        array, target, entropy_threshold=entropy_threshold, margin_threshold=margin_threshold
    )
    counts = category_counts(categories)
    pixels = max(int(categories.size), 1)
    local_entropy = _entropy(array)
    return {
        "pixels": pixels,
        "entropy_mean": float(local_entropy.mean()),
        "entropy_p99": float(np.percentile(local_entropy, 99)),
        "margin_mean": float(_margin(array).mean()),
        "frac_wrong": (counts["wrong_ambiguous"] + counts["wrong_confident"]) / pixels,
        "frac_ambiguous": (counts["correct_ambiguous"] + counts["wrong_ambiguous"]) / pixels,
        "frac_confident_wrong": counts["wrong_confident"] / pixels,
        **counts,
    }


def class_pixel_summary(
    probs: np.ndarray,
    target: np.ndarray,
    class_index: int,
    class_name: str,
    *,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> dict[str, float]:
    """Uncertainty of the pixels that truly belong to ``class_index``.

    Every key is present, ``nan`` when the class is absent, so a split-level average
    over a per-sample CSV cannot silently read an absent class as zero.
    """
    keys = (
        f"{class_name}_px",
        f"{class_name}_entropy_mean",
        f"{class_name}_entropy_max",
        f"{class_name}_margin_mean",
        f"{class_name}_ambiguous_px",
        f"{class_name}_wrong_px",
        f"{class_name}_confident_wrong_px",
        f"{class_name}_frac_wrong",
    )
    mask = np.asarray(target) == class_index
    if not mask.any():
        return dict.fromkeys(keys, float("nan"))
    array = check_probs(probs)
    categories = categorize(
        array, target, entropy_threshold=entropy_threshold, margin_threshold=margin_threshold
    )[mask]
    local_entropy = _entropy(array)[mask]
    local_margin = _margin(array)[mask]
    pixels = int(mask.sum())
    return {
        f"{class_name}_px": pixels,
        f"{class_name}_entropy_mean": float(local_entropy.mean()),
        f"{class_name}_entropy_max": float(local_entropy.max()),
        f"{class_name}_margin_mean": float(local_margin.mean()),
        f"{class_name}_ambiguous_px": int(np.isin(categories, AMBIGUOUS_CATEGORIES).sum()),
        f"{class_name}_wrong_px": int(np.isin(categories, WRONG_CATEGORIES).sum()),
        f"{class_name}_confident_wrong_px": int((categories == 3).sum()),
        f"{class_name}_frac_wrong": float(np.isin(categories, WRONG_CATEGORIES).mean()),
    }


# --------------------------------------------------------------------------- #
# connected components
# --------------------------------------------------------------------------- #
def label_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Label the 8- (or 4-) connected components of a boolean mask.

    Run-length scanline labelling with union-find, so the cost follows the number of
    runs, not the number of pixels. ``scipy.ndimage.label`` is not used because the
    notebook has to run where only numpy exists; ``tests/test_uncertainty.py``
    cross-checks this against scipy wherever scipy is importable.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {mask.shape}")
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32), 0

    slack = 1 if connectivity == 8 else 0  # 8-connectivity also joins diagonal runs
    parent: list[int] = [0]  # 1-based labels; slot 0 is the background
    sizes: list[int] = [0]

    def find(label: int) -> int:
        root = label
        while parent[root] != root:
            root = parent[root]
        while parent[label] != root:  # path compression
            parent[label], label = root, parent[label]
        return root

    def union(first: int, second: int) -> None:
        first, second = find(first), find(second)
        if first == second:
            return
        if sizes[first] < sizes[second]:
            first, second = second, first
        parent[second] = first
        sizes[first] += sizes[second]

    rows: list[list[tuple[int, int, int]]] = []
    previous: list[tuple[int, int, int]] = []
    for row in mask:
        padded = np.concatenate(([False], row, [False]))
        transitions = np.flatnonzero(padded[1:] != padded[:-1])
        current: list[tuple[int, int, int]] = []
        for start, end in zip(transitions[0::2].tolist(), transitions[1::2].tolist()):
            label = len(parent)
            parent.append(label)
            sizes.append(end - start)
            current.append((start, end, label))
        # Runs are sorted and disjoint, so one moving window over the previous row
        # covers every overlap - no quadratic run-by-run comparison.
        cursor = 0
        for start, end, label in current:
            while cursor < len(previous) and previous[cursor][1] - 1 + slack < start:
                cursor += 1
            other = cursor
            while other < len(previous) and previous[other][0] <= end - 1 + slack:
                union(label, previous[other][2])
                other += 1
        rows.append(current)
        previous = current

    labels = np.zeros(mask.shape, dtype=np.int32)
    relabel: dict[int, int] = {}
    for index, current in enumerate(rows):
        for start, end, label in current:
            root = find(label)
            if root not in relabel:
                relabel[root] = len(relabel) + 1
            labels[index, start:end] = relabel[root]
    return labels, len(relabel)


def dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Binary dilation with an 8-connected structuring element."""
    mask = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        padded = np.pad(mask, 1, constant_values=False)
        grown = np.zeros_like(mask)
        for offset_y in (0, 1, 2):
            for offset_x in (0, 1, 2):
                grown |= padded[offset_y : offset_y + mask.shape[0], offset_x : offset_x + mask.shape[1]]
        mask = grown
    return mask


def erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Binary erosion with an 8-connected structuring element."""
    mask = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        padded = np.pad(mask, 1, constant_values=True)
        shrunk = np.ones_like(mask)
        for offset_y in (0, 1, 2):
            for offset_x in (0, 1, 2):
                shrunk &= padded[offset_y : offset_y + mask.shape[0], offset_x : offset_x + mask.shape[1]]
        mask = mask & shrunk
        if not mask.any():
            break
    return mask


def boundary_ring(mask: np.ndarray, width: int = 1) -> np.ndarray:
    """Pixels of ``mask`` within ``width`` of its edge."""
    mask = np.asarray(mask, dtype=bool)
    return mask & ~erode(mask, width)


def depth_bands(mask: np.ndarray, max_depth: int = 4) -> list[np.ndarray]:
    """``[band_0 .. band_max_depth]``: the pixels at distance ``d`` inside ``mask``.

    ``band_0`` is the boundary itself, the last band is whatever interior is left.
    This is the "is the error on the edge or in the object" measurement.
    """
    bands: list[np.ndarray] = []
    remaining = np.asarray(mask, dtype=bool)
    for _ in range(max_depth):
        if not remaining.any():
            bands.append(np.zeros_like(remaining))
            continue
        inner = erode(remaining, 1)
        bands.append(remaining & ~inner)
        remaining = inner
    bands.append(remaining)
    return bands


# --------------------------------------------------------------------------- #
# per-object statistics
# --------------------------------------------------------------------------- #
def _aggregate(labels: np.ndarray, count: int, values: np.ndarray, how: str) -> np.ndarray:
    flat = np.asarray(values).ravel().astype(np.float64).copy()
    if how == "max":
        out = np.zeros(count + 1, dtype=np.float64)
        np.maximum.at(out, labels, flat)
        return out[1:]
    if how == "min":
        out = np.full(count + 1, np.inf)
        np.minimum.at(out, labels, flat)
        return out[1:]
    totals = np.bincount(labels, weights=flat, minlength=count + 1)[1:]
    if how == "sum":
        return totals
    if how != "mean":
        raise ValueError(f"unknown aggregation {how!r}")
    sizes = np.bincount(labels, minlength=count + 1)[1:]
    return totals / np.maximum(sizes, 1)


def object_table(
    labels: np.ndarray,
    count: int,
    *,
    fields: Mapping[str, np.ndarray],
    aggregations: Mapping[str, str] | None = None,
    min_area: int = 1,
) -> list[dict]:
    """One row per labelled component: the named aggregation of every field.

    Vectorised with ``np.bincount``/``np.maximum.at``, so it stays cheap even when
    a mask fragments into thousands of objects. Rows carry ``label`` and ``area_px``
    and are sorted by area, largest first.
    """
    labels = np.asarray(labels).ravel()
    if count <= 0:
        return []
    aggregations = dict(aggregations or {})
    sizes = np.bincount(labels, minlength=count + 1)[1:]
    values = {
        name: _aggregate(labels, count, array, aggregations.get(name, "mean"))
        for name, array in fields.items()
    }
    rows: list[dict] = []
    for position in range(count):
        area = int(sizes[position])
        if area < min_area:
            continue
        row: dict = {"label": position + 1, "area_px": area}
        row.update({name: float(column[position]) for name, column in values.items()})
        rows.append(row)
    rows.sort(key=lambda row: row["area_px"], reverse=True)
    return rows


def region_rows(
    probs: np.ndarray,
    target: np.ndarray,
    *,
    mask: np.ndarray,
    source: str,
    channel_index: int,
    class_index: int,
    class_name: str,
    image: np.ndarray | None = None,
    sample_id: str = "",
    min_area: int = DEFAULT_MIN_AREA,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> list[dict]:
    """Object rows for one class of one image.

    ``mask`` is the object mask (the truth one for ``source="truth"``, the predicted
    one for ``"pred"`` - a look-alike region that swallowed sea then shows up as one
    huge object instead of as scattered pixels). ``channel_index`` picks the class
    out of ``probs``, ``class_index`` is the dataset class id recorded in the row.
    """
    mask = np.asarray(mask, dtype=bool)
    labels, count = label_components(mask)
    if count == 0:
        return []
    array = probs if probs.dtype == np.float32 else check_probs(probs)
    categories = categorize(
        array, target, entropy_threshold=entropy_threshold, margin_threshold=margin_threshold
    )
    wrong = np.isin(categories, WRONG_CATEGORIES)
    ambiguous = np.isin(categories, AMBIGUOUS_CATEGORIES)
    local_entropy = _entropy(array)
    local_margin = _margin(array)
    ring = boundary_ring(mask, 1)
    interior = erode(mask, 1)
    fields: dict[str, np.ndarray] = {
        "entropy_mean": local_entropy,
        "entropy_max": local_entropy,
        "margin_mean": local_margin,
        "margin_min": local_margin,
        "wrong_frac": wrong.astype(np.float64),
        "ambiguous_frac": ambiguous.astype(np.float64),
        "confident_wrong_frac": (categories == 3).astype(np.float64),
        "boundary_px": ring.astype(np.float64),
        "boundary_wrong_px": (ring & wrong).astype(np.float64),
        "interior_px": interior.astype(np.float64),
        "interior_wrong_px": (interior & wrong).astype(np.float64),
        "perimeter_px": ring.astype(np.float64),
        "class_confidence": np.asarray(array[channel_index], dtype=np.float64),
    }
    aggregations = {
        "entropy_max": "max",
        "margin_min": "min",
        "boundary_px": "sum",
        "boundary_wrong_px": "sum",
        "interior_px": "sum",
        "interior_wrong_px": "sum",
        "perimeter_px": "sum",
    }
    if image is not None:
        fields["gradient_mean"] = gradient_magnitude(image)
        fields["intensity_mean"] = np.asarray(image, dtype=np.float64)
    rows = object_table(labels, count, fields=fields, aggregations=aggregations, min_area=min_area)
    for row in rows:
        area = max(row["area_px"], 1)
        perimeter = max(row["perimeter_px"], 1.0)
        # Kept in the row (they are the weights of the rates below): an object that
        # is one pixel wide has no interior, and its rate must not be counted twice.
        row["boundary_px"] = max(row["boundary_px"], 1.0)
        row["interior_px"] = max(row["interior_px"], 1.0)
        row.update(
            {
                "sample_id": sample_id,
                "source": source,
                "class_name": class_name,
                "class_index": int(class_index),
                "channel_index": int(channel_index),
                "boundary_frac": row["boundary_px"] / area,
                "boundary_wrong_rate": row["boundary_wrong_px"] / row["boundary_px"],
                "interior_wrong_rate": row["interior_wrong_px"] / row["interior_px"],
                "compactness": float(4 * np.pi * area / perimeter**2),
            }
        )
    return rows


def object_matches(
    target: np.ndarray,
    prediction: np.ndarray,
    class_index: int,
    *,
    min_iou: float = 0.1,
) -> dict[tuple[str, int], tuple[int, float]]:
    """Match truth objects to predicted objects of one class by IoU.

    ``{(source, label): (partner_label, iou)}`` for the greedily matched pairs at or
    above ``min_iou``; unmatched objects are simply absent, which is how a missed
    (truth unmatched) or invented (prediction unmatched) object is read off.
    """
    truth_labels, truth_count = label_components(np.asarray(target) == class_index)
    pred_labels, pred_count = label_components(np.asarray(prediction) == class_index)
    if truth_count == 0 or pred_count == 0:
        return {}
    pairs = truth_labels.astype(np.int64) * (pred_count + 1) + pred_labels
    intersections = np.bincount(pairs.ravel(), minlength=(truth_count + 1) * (pred_count + 1))
    truth_areas = np.bincount(truth_labels.ravel(), minlength=truth_count + 1)
    pred_areas = np.bincount(pred_labels.ravel(), minlength=pred_count + 1)
    candidates: list[tuple[float, int, int]] = []
    for truth_label in range(1, truth_count + 1):
        for pred_label in range(1, pred_count + 1):
            intersection = int(intersections[truth_label * (pred_count + 1) + pred_label])
            if intersection == 0:
                continue
            union = int(truth_areas[truth_label]) + int(pred_areas[pred_label]) - intersection
            iou = intersection / union
            if iou >= min_iou:
                candidates.append((iou, truth_label, pred_label))
    used_truth: set[int] = set()
    used_pred: set[int] = set()
    matches: dict[tuple[str, int], tuple[int, float]] = {}
    for iou, truth_label, pred_label in sorted(candidates, reverse=True):
        if truth_label in used_truth or pred_label in used_pred:
            continue
        used_truth.add(truth_label)
        used_pred.add(pred_label)
        matches[("truth", truth_label)] = (pred_label, float(iou))
        matches[("pred", pred_label)] = (truth_label, float(iou))
    return matches


# --------------------------------------------------------------------------- #
# image statistics
# --------------------------------------------------------------------------- #
def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Central-difference gradient magnitude of an image, in intensity units."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {array.shape}")
    dy = np.zeros_like(array)
    dx = np.zeros_like(array)
    dy[1:-1] = array[2:] - array[:-2]
    dx[:, 1:-1] = array[:, 2:] - array[:, :-2]
    return np.hypot(dx, dy) / 2.0


def surroundings_contrast(image: np.ndarray, mask: np.ndarray, ring: int = 4) -> dict[str, float]:
    """How the object stands out from what it sits in.

    The "environmental conditions" proxy available without wind or meteo metadata:
    the intensity step between the object and the ring around it, plus the mean
    gradient inside it.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return {"object_mean": float("nan"), "surrounding_mean": float("nan"), "contrast": float("nan"),
                "gradient_mean": float("nan")}
    array = np.asarray(image, dtype=np.float32)
    ring_mask = dilate(mask, ring) & ~mask
    inside = float(array[mask].mean())
    outside = float(array[ring_mask].mean()) if ring_mask.any() else float("nan")
    scale = max(float(array.max() - array.min()), 1.0)
    return {
        "object_mean": inside,
        "surrounding_mean": outside,
        "contrast": abs(inside - outside) / scale,
        "gradient_mean": float(gradient_magnitude(array)[mask].mean()),
    }


# --------------------------------------------------------------------------- #
# payload IO - what `src.evaluate --save-probabilities` writes
# --------------------------------------------------------------------------- #
def payload_path(probs_dir: str | Path, sample_id: str) -> Path:
    return Path(probs_dir) / f"{sample_id}.npz"


def save_payload(
    path: str | Path,
    *,
    probs: np.ndarray,
    target: np.ndarray | None = None,
    image: np.ndarray | None = None,
    prob_dtype: str = "float16",
) -> Path:
    """Write one sample: probabilities, ground-truth mask and input band.

    ``prob_dtype="uint8"`` stores ``round(p*255)``, which quarters the file and
    costs at most 0.004 in probability - two orders of magnitude below the 0.2
    margin threshold, so the categories do not move.
    """
    if prob_dtype not in PROB_DTYPES:
        raise ValueError(f"prob_dtype must be one of {PROB_DTYPES}, got {prob_dtype!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = check_probs(probs)
    stored = array.astype(np.float16) if prob_dtype == "float16" else np.rint(array * 255).astype(np.uint8)
    payload = {PAYLOAD_PROBS: stored}
    if target is not None:
        payload[PAYLOAD_TARGET] = np.asarray(target, dtype=np.uint8)
    if image is not None:
        payload[PAYLOAD_IMAGE] = np.asarray(image, dtype=np.uint8)
    with open(path, "wb") as handle:
        np.savez(handle, **payload)
    return path


def load_payload(path: str | Path, *, with_image: bool = True, with_target: bool = True) -> dict[str, np.ndarray]:
    """Read one payload; the missing arrays are simply absent from the dict.

    A uint8 payload is dequantized back to ``[0, 1]`` here, so callers never see
    which dtype was stored.
    """
    with np.load(Path(path)) as handle:
        payload = {
            name: handle[name]
            for name in handle.files
            if (name != PAYLOAD_IMAGE or with_image) and (name != PAYLOAD_TARGET or with_target)
        }
    probs = payload[PAYLOAD_PROBS]
    payload[PAYLOAD_PROBS] = (probs.astype(np.float32) / 255.0) if probs.dtype == np.uint8 else probs.astype(np.float32)
    return payload


def write_meta(probs_dir: str | Path, meta: Mapping) -> Path:
    """Describe a ``probs/`` directory: class order, thresholds, provenance."""
    path = Path(probs_dir) / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(meta), indent=2))
    return path


def read_meta(probs_dir: str | Path) -> dict:
    path = Path(probs_dir) / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; evaluate the run with --save-probabilities first")
    return json.loads(path.read_text())


def payload_ids(probs_dir: str | Path) -> list[str]:
    return sorted(path.stem for path in Path(probs_dir).glob("*.npz"))


def has_payloads(probs_dir: str | Path) -> bool:
    return len(payload_ids(probs_dir)) > 0


def truth_mask(payload: Mapping[str, np.ndarray]) -> np.ndarray:
    if PAYLOAD_TARGET not in payload:
        raise KeyError("payload has no ground-truth mask; re-run src.evaluate with --save-probabilities")
    return payload[PAYLOAD_TARGET]


# --------------------------------------------------------------------------- #
# one call for the notebook
# --------------------------------------------------------------------------- #
def analyze_sample(
    payload: Mapping[str, np.ndarray],
    *,
    class_names: Sequence[str],
    channel_class_ids: Sequence[int] | None = None,
    sample_id: str = "",
    focus_classes: Sequence[int] = (1, 2),
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    min_area: int = DEFAULT_MIN_AREA,
    keep_arrays: bool = True,
) -> dict:
    """Everything one sample offers: maps, pixel counts, per-class and object tables.

    ``keep_arrays=False`` drops the per-pixel arrays and keeps the scalars and the
    object rows: a split of 110 M4D images is 1.8 GB of float32 probabilities in
    memory, and only the sample being drawn needs them.
    """
    probs = check_probs(payload[PAYLOAD_PROBS])
    target = truth_mask(payload)
    image = payload.get(PAYLOAD_IMAGE)
    channel_class_ids = list(channel_class_ids) if channel_class_ids is not None else list(range(probs.shape[0]))
    if len(channel_class_ids) != probs.shape[0]:
        raise ValueError(f"{len(channel_class_ids)} class ids for {probs.shape[0]} probability channels")
    channel_of = {int(class_id): index for index, class_id in enumerate(channel_class_ids)}
    prediction_channel = predicted_class(probs)
    prediction_class = np.asarray(channel_class_ids, dtype=np.int64)[prediction_channel]

    objects: list[dict] = []
    for class_id in focus_classes:
        if class_id not in channel_of:
            continue
        channel = channel_of[class_id]
        matches = object_matches(target, prediction_class, int(class_id))
        for source, mask in (("truth", target == class_id), ("pred", prediction_class == class_id)):
            rows = region_rows(
                probs,
                target,
                mask=mask,
                source=source,
                channel_index=channel,
                class_index=int(class_id),
                class_name=class_names[class_id],
                image=image,
                sample_id=sample_id,
                min_area=min_area,
                entropy_threshold=entropy_threshold,
                margin_threshold=margin_threshold,
            )
            for row in rows:
                partner = matches.get((source, row["label"]))
                row["matched"] = bool(partner)
                row["matched_label"] = int(partner[0]) if partner else -1
                row["matched_iou"] = float(partner[1]) if partner else float("nan")
            objects += rows

    analysis = {
        "sample_id": sample_id,
        "pixels": pixel_summary(
            probs, target, entropy_threshold=entropy_threshold, margin_threshold=margin_threshold
        ),
        "per_class": {
            class_names[class_id]: class_pixel_summary(
                probs,
                target,
                channel,
                class_names[class_id],
                entropy_threshold=entropy_threshold,
                margin_threshold=margin_threshold,
            )
            for class_id, channel in channel_of.items()
        },
        "objects": objects,
    }
    if not keep_arrays:
        return analysis
    return {
        **analysis,
        "probs": probs,
        "target": target,
        "image": image,
        "prediction_channel": prediction_channel,
        "prediction_class": prediction_class,
        "categories": categorize(
            probs, target, entropy_threshold=entropy_threshold, margin_threshold=margin_threshold
        ),
        "entropy": _entropy(probs),
        "normalized_entropy": _entropy(probs) / np.log(float(probs.shape[0])),
        "margin": _margin(probs),
    }


#: Area bins (inclusive lower, exclusive upper) for the "does error live in small
#: objects" question. The last edge is open.
DEFAULT_AREA_BINS = (0, 50, 200, 1000, 5000, float("inf"))


def _weighted_rate(rows: Sequence[Mapping], numerator: str, weight: str = "area_px") -> float:
    total = sum(float(row[weight]) for row in rows)
    if total <= 0:
        return float("nan")
    return sum(float(row[numerator]) * float(row[weight]) for row in rows) / total


def object_summary(
    rows: Sequence[Mapping],
    *,
    area_bins: Sequence[float] = DEFAULT_AREA_BINS,
    worst_n: int = 10,
) -> dict:
    """Turn object rows into the split-level answers.

    Per class and source: how many objects there are, how many were matched to an
    object of the same class, the area they cover, the *area-weighted* fraction of
    their pixels that are misclassified, and - for truth objects - how much worse
    the boundary is than the interior. Then the same wrong fraction binned by area,
    and the largest confidently-wrong predicted objects (the blobs to go and look at).
    """
    summary: dict = {"classes": {}, "area_bins": {}, "worst_objects": []}
    names = sorted({str(row["class_name"]) for row in rows})
    for name in names:
        summary["classes"][name] = {}
        for source in ("truth", "pred"):
            group = [row for row in rows if row["class_name"] == name and row["source"] == source]
            if not group:
                continue
            boundary = [row for row in group if not np.isnan(float(row.get("boundary_wrong_rate", np.nan)))]
            interior = [row for row in group if not np.isnan(float(row.get("interior_wrong_rate", np.nan)))]
            summary["classes"][name][source] = {
                "objects": len(group),
                "area_px": int(sum(float(row["area_px"]) for row in group)),
                "matched": int(sum(bool(row.get("matched")) for row in group)),
                "unmatched": int(sum(not bool(row.get("matched")) for row in group)),
                "wrong_frac_weighted": _weighted_rate(group, "wrong_frac"),
                "ambiguous_frac_weighted": _weighted_rate(group, "ambiguous_frac"),
                "confident_wrong_frac_weighted": _weighted_rate(group, "confident_wrong_frac"),
                "median_area_px": float(np.median([float(row["area_px"]) for row in group])),
                "boundary_wrong_rate": _weighted_rate(boundary, "boundary_wrong_rate", "boundary_px")
                if boundary
                else float("nan"),
                "interior_wrong_rate": _weighted_rate(interior, "interior_wrong_rate", "interior_px")
                if interior
                else float("nan"),
                "median_entropy": float(np.median([float(row["entropy_mean"]) for row in group])),
            }
        bands = []
        group = [row for row in rows if row["class_name"] == name]
        for lower, upper in zip(area_bins[:-1], area_bins[1:]):
            inside = [row for row in group if lower <= float(row["area_px"]) < upper]
            if not inside:
                continue
            bands.append(
                {
                    "lower": float(lower),
                    "upper": float(upper) if np.isfinite(upper) else None,
                    "objects": len(inside),
                    "area_px": int(sum(float(row["area_px"]) for row in inside)),
                    "wrong_frac_weighted": _weighted_rate(inside, "wrong_frac"),
                }
            )
        summary["area_bins"][name] = bands
    predicted = [row for row in rows if row["source"] == "pred"]
    predicted.sort(key=lambda row: float(row["confident_wrong_frac"]) * float(row["area_px"]), reverse=True)
    summary["worst_objects"] = [
        {
            "sample_id": row["sample_id"],
            "class_name": row["class_name"],
            "area_px": int(row["area_px"]),
            "confident_wrong_px": int(round(float(row["confident_wrong_frac"]) * float(row["area_px"]))),
            "wrong_frac": float(row["wrong_frac"]),
            "ambiguous_frac": float(row["ambiguous_frac"]),
            "entropy_mean": float(row["entropy_mean"]),
            "matched": bool(row.get("matched")),
            "matched_iou": float(row.get("matched_iou", float("nan"))),
        }
        for row in predicted[:worst_n]
    ]
    return summary


def rows_to_csv(rows: Sequence[Mapping], path: str | Path) -> Path:
    """Write object rows to CSV, keeping the column order they were created in."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def aggregate_pixels(analyses: Sequence[dict]) -> dict[str, float]:
    """Combine per-sample pixel counts into a split-level budget.

    Fractions are recomputed from the summed counts, never averaged over images, so
    a scene that is 40% ambiguous cannot outweigh one that is 0.1%.
    """
    analyses = list(analyses)
    totals: dict[str, float] = {"samples": len(analyses)}
    for name in CATEGORY_NAMES:
        totals[name] = float(sum(analysis["pixels"][name] for analysis in analyses))
    pixels = max(totals.get("pixels", 0.0) + sum(analysis["pixels"]["pixels"] for analysis in analyses), 1.0)
    totals["pixels"] = float(sum(analysis["pixels"]["pixels"] for analysis in analyses))
    totals["frac_wrong"] = (totals["wrong_ambiguous"] + totals["wrong_confident"]) / pixels
    totals["frac_ambiguous"] = (totals["correct_ambiguous"] + totals["wrong_ambiguous"]) / pixels
    totals["frac_confident_wrong"] = totals["wrong_confident"] / pixels
    for key in ("entropy_mean", "margin_mean"):
        totals[key] = sum(analysis["pixels"][key] * analysis["pixels"]["pixels"] for analysis in analyses) / pixels
    return totals


__all__ = [
    "AMBIGUOUS_CATEGORIES",
    "CATEGORY_NAMES",
    "CORRECT_CATEGORIES",
    "DEFAULT_ENTROPY_THRESHOLD",
    "DEFAULT_MARGIN_THRESHOLD",
    "DEFAULT_MIN_AREA",
    "PAYLOAD_IMAGE",
    "PAYLOAD_LAYOUTS",
    "PAYLOAD_PROBS",
    "PAYLOAD_TARGET",
    "PROB_DTYPES",
    "WRONG_CATEGORIES",
    "DEFAULT_AREA_BINS",
    "aggregate_pixels",
    "analyze_sample",
    "boundary_ring",
    "categorize",
    "category_counts",
    "check_probs",
    "class_pixel_summary",
    "depth_bands",
    "dilate",
    "entropy",
    "erode",
    "gradient_magnitude",
    "has_payloads",
    "label_components",
    "load_payload",
    "margin",
    "normalized_entropy",
    "object_matches",
    "object_table",
    "payload_ids",
    "payload_path",
    "object_summary",
    "pixel_summary",
    "predicted_class",
    "read_meta",
    "region_rows",
    "rows_to_csv",
    "save_payload",
    "softmax_probs",
    "surroundings_contrast",
    "truth_mask",
    "write_meta",
]
