"""Central configuration for the multiclass UNet++ baseline.

The only hard-coded locations in this repository are the two paths below.
Edit them (or pass ``--data-root`` / ``--output-dir`` on the command line).
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# EDIT ME -------------------------------------------------------------------
# Dataset root: directory that contains ``manifests/``, ``images/``, ``labels_1d/``.
DATA_ROOT = Path("/cluster/projects/nn8106k/svm/data/peru")
# Where runs (checkpoints, logs, evaluation outputs) are written.
OUTPUT_ROOT = Path("/cluster/projects/nn8106k/svm/segm_multiclass1/runs")
# ---------------------------------------------------------------------------

MANIFEST_REL = "manifests/patch_manifest.tsv"

NUM_CLASSES = 5
CLASS_NAMES = ("sea", "oil", "lookalike", "ship", "land")
# Classes that the benchmark actually cares about (rare, semantically close).
FOCUS_CLASSES = (1, 2)  # oil, lookalike

# Predefined incident-separated partitions (data/peru/info.md, dataset.yaml).
# They are fixed by the dataset authors and must be preserved.
EXPECTED_SPLIT_SIZES = {"train": 1594, "val": 81, "test": 338}

# Normalisation documented in data/peru/info.md for the released 8-bit patches:
#     (x / 255 - NORM_MEAN) / NORM_STD
NORM_MEAN = 0.4854
NORM_STD = 0.1782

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

# Seeds used by scripts/osf_multi1.sh (one job per seed).
DEFAULT_SEEDS = (42, 1, 2)
