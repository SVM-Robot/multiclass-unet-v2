#!/bin/bash
# ---------------------------------------------------------------------------
# Final training + evaluation job for the M4D UNet++ baseline.
#
# One Slurm array task per seed; each task trains one model (~60 min on an
# aarch64 GPU node) and evaluates it on the official 110-image M4D test split.
# M4D ships no validation split, so validation/best.ckpt/early stopping are off
# and `last.ckpt` (the final epoch) is the checkpoint that gets evaluated.
#
#   sbatch scripts/m4d_multi1.sh
#   sbatch scripts/m4d_multi1.sh --epochs 4          # extra flags go to src.train
#
# Everything below the "EDIT ME" block can also be overridden on the command line.
# ---------------------------------------------------------------------------
#SBATCH --job-name=m4d_multi1
#SBATCH --account=NN8106K
#SBATCH --partition=accel
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-gpu=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=/cluster/projects/nn8106k/svm/segm_multiclass1/runs/logs/m4d_multi1-%A_%a.out
#SBATCH --error=/cluster/projects/nn8106k/svm/segm_multiclass1/runs/logs/m4d_multi1-%A_%a.err

set -euo pipefail

# -------------------------------------------------------------------- EDIT ME
REPO_DIR=/cluster/projects/nn8106k/svm/segm_multiclass1
DATA_ROOT=/cluster/projects/nn8106k/svm/data/M4D
OUTPUT_ROOT=${REPO_DIR}/runs
VENV=/cluster/projects/nn8106k/svm/venv-lite
MODULES="NRIS/GPU Python/3.12.3-GCCcore-13.3.0 PyTorch/2.10.0"

DATASET=m4d
RUN_PREFIX=m4d_unetpp_r34
SEEDS=(42 1 2)

ARCH=unetplusplus
ENCODER=resnet34
CHANNELS=1                # the three stored channels are identical; 1 is enough
EPOCHS=60
# No val split for this dataset, so early stopping has nothing to watch.
PATIENCE=0
# 1250x650 is zero-padded to 672x1280 (both multiples of 32) and the padding is
# cropped away before the loss/metrics. Measured peak on a GH200, bf16: 13.5 GiB
# at batch 8, 6.8 GiB at batch 4. 1002 train images -> 126 steps/epoch at batch 8.
BATCH_SIZE=8
LR=1e-3
# -----------------------------------------------------------------------------

mkdir -p "${OUTPUT_ROOT}/logs"

source /opt/cray/pe/lmod/lmod/init/bash
module --quiet reset
module load ${MODULES}
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

cd "${REPO_DIR}"

SEED="${SEEDS[${SLURM_ARRAY_TASK_ID}]:-}"
if [[ -z "${SEED}" ]]; then
    echo "No seed for array index ${SLURM_ARRAY_TASK_ID} (SEEDS has ${#SEEDS[@]} entries); nothing to do."
    exit 0
fi

RUN_NAME="${RUN_PREFIX}_seed${SEED}"
RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"

echo "job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_TASK_ID:-0} seed=${SEED} run=${RUN_NAME}"
echo "dataset=${DATASET} data_root=${DATA_ROOT} epochs=${EPOCHS} batch=${BATCH_SIZE} lr=${LR}"
echo "host=$(hostname) start=$(date -Is)"

python -u -m src.train \
    --dataset "${DATASET}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUTPUT_ROOT}" \
    --run-name "${RUN_NAME}" \
    --arch "${ARCH}" \
    --encoder "${ENCODER}" \
    --channels "${CHANNELS}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --seed "${SEED}" \
    --device cuda \
    "$@"

# `last.ckpt` is the final epoch; there is no val split on this dataset. The probability
# payloads (eval_test/probs, ~1 GB) are what src.inspect and the uncertainty notebook read.
python -u -m src.evaluate \
    --dataset "${DATASET}" \
    --data-root "${DATA_ROOT}" \
    --checkpoint "${RUN_DIR}/last.ckpt" \
    --split test \
    --save-probabilities \
    --device cuda

echo "done=$(date -Is) run_dir=${RUN_DIR}"
