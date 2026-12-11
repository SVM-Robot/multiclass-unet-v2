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
    --output-dir "${SMOKE_DIR}" \
    --run-name smoke \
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
    --limit-val-batches 2 \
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

echo "=== smoke OK ==="
