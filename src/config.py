"""Central configuration for the multiclass UNet++ baseline.

The only hard-coded locations in this repository are the dataset roots and the
output directory below. Edit them, or override them on the command line with
``--data-root`` / ``--output-dir`` / ``--dataset``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

# ---------------------------------------------------------------------------
# EDIT ME -------------------------------------------------------------------
PERU_ROOT = Path("/cluster/projects/nn8106k/svm/data/peru")
M4D_ROOT = Path("/cluster/projects/nn8106k/svm/data/M4D")
# Where runs (checkpoints, logs, evaluation outputs) are written.
OUTPUT_ROOT = Path("/cluster/projects/nn8106k/svm/segm_multiclass1/runs")
# ---------------------------------------------------------------------------

NUM_CLASSES = 5
# Identical in both datasets, and the label ids are the same in both.
CLASS_NAMES = ("sea", "oil", "lookalike", "ship", "land")
# Classes the benchmark actually cares about (rare, semantically close).
FOCUS_CLASSES = (1, 2)  # oil, lookalike

# The released patches store the same VV band in three identical channels.
# ``channels=1`` is the default: SMP maps a 3-channel ImageNet stem onto a
# single input channel by summing the three convolution kernels (see
# segmentation_models_pytorch/encoders/_utils.py::patch_first_conv); exact for
# replicated input.
DEFAULT_CHANNELS = 1

# Printed above every metric table. Lives here, not in src/metrics.py, so the
# analysis helpers (src/report.py) can be imported without torch.
METRIC_NOTE = (
    "dice/iou/precision/recall are image-wise means over the images that contain the class; "
    "keys ending in _dataset are pooled over all pixels and images"
)

# Seeds used by the training scripts (one job per seed).
DEFAULT_SEEDS = (42, 1, 2)


@dataclass(frozen=True)
class DatasetProfile:
    """Everything that differs between the datasets this repository can train on."""

    name: str
    data_root: Path
    manifest_rel: str
    norm_mean: float
    norm_std: float
    #: partition -> expected number of images. A partition that is neither in the
    #: manifest nor in this mapping (M4D ships no validation split) is not used.
    split_sizes: dict[str, int]
    #: ``(H, W)`` every image is zero-padded to, or ``None`` for "as stored".
    #: Both edges must be multiples of 32 for a depth-5 UNet++; the padded border
    #: is cropped away before the loss and the metrics (``src.metrics.valid_crop``)
    #: so it can never influence a number that is reported.
    pad_to: tuple[int, int] | None = None
    notes: str = ""


PROFILES: dict[str, DatasetProfile] = {
    "peru": DatasetProfile(
        name="peru",
        data_root=PERU_ROOT,
        manifest_rel="manifests/patch_manifest.tsv",
        norm_mean=0.4854,  # data/peru/info.md
        norm_std=0.1782,
        split_sizes={"train": 1594, "val": 81, "test": 338},
        notes="512x512 incident-separated patches; val has only 13 oil / 28 look-alike images",
    ),
    "m4d": DatasetProfile(
        name="m4d",
        data_root=M4D_ROOT,
        manifest_rel="manifests/m4d_patch_manifest.tsv",
        norm_mean=0.511109122775264,  # measured on the train split by notebooks/m4d_prepare.ipynb
        norm_std=0.2418601062398098,
        split_sizes={"train": 1002, "test": 110},
        pad_to=(672, 1280),  # 1250x650 rounded up to multiples of 32
        notes="1250x650 JPEG patches, no val split, integer label maps are the canonical targets",
    ),
}

# The same data with a val fold carved out of the train split, so that a run has
# something to select on (``val_focus_dice`` -> ``best.ckpt`` / early stopping /
# ReduceLROnPlateau, all of which need a val loop). The fold is drawn by
# ``scripts/make_m4d_val_fold.py`` (seed 0, stratified by class presence) into
# ``manifests/m4d_patch_manifest_val.tsv``; the shipped manifest stays untouched,
# so the no-val benchmark in ``scripts/m4d_multi1.sh`` remains reproducible.
# Everything except the manifest and the partition sizes is the profile above.
PROFILES["m4d-val"] = replace(
    PROFILES["m4d"],
    name="m4d-val",
    manifest_rel="manifests/m4d_patch_manifest_val.tsv",
    split_sizes={"train": 902, "val": 100, "test": 110},
    notes=(
        "m4d with a 100-image val fold taken from its train split "
        "(902/100/110); val contains 79 oil / 44 look-alike images"
    ),
)
DEFAULT_PROFILE = "peru"


def get_profile(name: str | None = None) -> DatasetProfile:
    """Look up a :class:`DatasetProfile`; ``None`` selects the default dataset."""
    key = name or DEFAULT_PROFILE
    if key not in PROFILES:
        raise KeyError(f"unknown dataset {key!r}; available: {sorted(PROFILES)}")
    return PROFILES[key]
