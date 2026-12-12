#!/bin/bash
# ---------------------------------------------------------------------------
# Fast end-to-end check (unit tests + 1 tiny epoch + evaluation) on a GPU node.
#
#     srun -A NN8106K -p accel --gpus-per-node=1 --mem-per-gpu=16G -t 00:20:00 \
#          bash scripts/smoke_test.sh
#
# Uses a 3-level resnet18 without pretrained weights and a handful of batches,
# so it finishes in a couple of minutes and never downloads anything.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_ROOT=${DATA_ROOT:-/cluster/projects/nn8106k/svm/data/peru}
VENV=${VENV:-/cluster/projects/nn8106k/svm/venv-lite}
SMOKE_DIR=${REPO_DIR}/runs/_smoke

if [[ -r /opt/cray/pe/lmod/lmod/init/bash ]]; then
    . /opt/cray/pe/lmod/lmod/init/bash
fi
module --quiet reset
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
module load PyTorch/2.10.0
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

cd "${REPO_DIR}"
echo "host=$(hostname) arch=$(uname -m)"

echo "=== unit tests ==="
python -m unittest discover -s tests -t . -v

echo "=== 1 smoke epoch ==="
rm -rf "${SMOKE_DIR}"
python -u -m src.train \
    --data-root "${DATA_ROOT}" \
    --output-dir "${REPO_DIR}/runs" \
    --run-name "_smoke" \
    --arch unetplusplus \
    --encoder resnet18 \
    --encoder-weights none \
    --encoder-depth 3 \
    --decoder-channels 32 16 8 \
    --channels 1 \
    --epochs 1 \
    --batch-size 2 \
    --num-workers 2 \
    --limit-train-batches 4 \
    --patience 0

echo "=== evaluation on val ==="
python -u -m src.evaluate \
    --checkpoint "${SMOKE_DIR}/best.ckpt" \
    --data-root "${DATA_ROOT}" \
    --split val \
    --batch-size 4 \
    --num-workers 2 \
    --save-panels 2

echo "=== seed aggregation ==="
python -m src.summarize_seeds --runs-root "${REPO_DIR}/runs" --pattern '_smoke' --split val

echo "=== notebook helpers (src.report) ==="
python - <<PY
import matplotlib
matplotlib.use("Agg")
from pathlib import Path

from src import report
from src.config import CLASS_NAMES
from src.lit_module import load_trained_module

run = Path("${SMOKE_DIR}")
summary = report.load_summary(run, "val")
print(report.summary_markdown(summary, CLASS_NAMES).splitlines()[0])

module, _ = load_trained_module(run / "best.ckpt", map_location="cpu")
result = report.predict_sample(module, Path("${DATA_ROOT}"), "val", index=0, device="cpu")
report.sample_figure(result, CLASS_NAMES).savefig(run / "check_sample_figure.png", dpi=60)
print(f"predict_sample ok {result['sample_id']} focus_dice={result['metrics']['focus_dice']:.4f}")

rows = report.load_per_sample(run, "val")
report.confusion_figure(summary, CLASS_NAMES).savefig(run / "check_confusion.png", dpi=60)
report.per_class_figure(summary, CLASS_NAMES).savefig(run / "check_per_class.png", dpi=60)
report.focus_distribution_figure(rows).savefig(run / "check_focus_hist.png", dpi=60)
print(report.per_sample_markdown(rows, CLASS_NAMES, top_n=1).splitlines()[0])
print("notebook helpers OK")
PY

M4D_ROOT=${M4D_ROOT:-/cluster/projects/nn8106k/svm/data/M4D}
SMOKE_M4D=${REPO_DIR}/runs/_smoke_m4d

if [[ -f "${M4D_ROOT}/manifests/m4d_patch_manifest.tsv" ]]; then
    echo "=== M4D: 1 smoke epoch at full resolution (padded to 672x1280) ==="
    rm -rf "${SMOKE_M4D}"
    python -u -m src.train \
        --dataset m4d \
        --data-root "${M4D_ROOT}" \
        --output-dir "${REPO_DIR}/runs" \
        --run-name "_smoke_m4d" \
        --arch unetplusplus \
        --encoder resnet18 \
        --encoder-weights none \
        --encoder-depth 3 \
        --decoder-channels 32 16 8 \
        --channels 1 \
        --epochs 1 \
        --batch-size 2 \
        --num-workers 2 \
        --limit-train-batches 4 \
        --patience 0

    echo "=== M4D: evaluation on the official test split ==="
    python -u -m src.evaluate \
        --dataset m4d \
        --data-root "${M4D_ROOT}" \
        --checkpoint "${SMOKE_M4D}/last.ckpt" \
        --split test \
        --batch-size 2 \
        --num-workers 2 \
        --max-samples 6 \
        --save-panels 2

    echo "=== M4D: padding, cropping and metric wiring ==="
    python - <<PY
import csv
import json
from pathlib import Path

import torch

from src.config import get_profile
from src.data import load_split, read_band, to_tensor
from src.lit_module import load_trained_module
from src.metrics import valid_crop

profile = get_profile("m4d")
sample = load_split(profile.data_root, "test", profile.manifest_rel)[0]
raw = read_band(sample.image_path)
assert raw.shape == (650, 1250), raw.shape
tensor = to_tensor(raw, profile, 1)
assert tuple(tensor.shape) == (1, 672, 1280), tensor.shape

module, _ = load_trained_module(Path("${SMOKE_M4D}/last.ckpt"), map_location="cpu")
with torch.no_grad():
    logits = module(tensor[None])
assert tuple(logits.shape[-2:]) == (672, 1280), logits.shape
padded_target = torch.zeros(1, 672, 1280, dtype=torch.long)
cropped, _ = valid_crop(logits, padded_target, torch.tensor([[650, 1250]]))
assert tuple(cropped.shape[-2:]) == (650, 1250), cropped.shape

out = Path("${SMOKE_M4D}/eval_test")
summary = json.loads((out / "summary_test.json").read_text())
assert "miou" in summary and 0.0 <= summary["miou"] <= 1.0, summary.get("miou")
rows = list(csv.DictReader((out / "per_sample_test.csv").open()))
assert len(rows) == 6, len(rows)
panels = sorted((out / "panels").glob("*.png"))
print(f"padding ok raw={raw.shape} padded={tuple(tensor.shape)} cropped={tuple(cropped.shape[-2:])}")
print(f"miou={summary['miou']:.4f} rows={len(rows)} panels={len(panels)} output_dir={out}")
print("m4d wiring OK")
PY
else
    echo "=== M4D not found at ${M4D_ROOT}; skipping the m4d part ==="
fi

echo "=== smoke OK ==="
