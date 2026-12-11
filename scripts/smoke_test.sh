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

echo "=== smoke OK ==="
