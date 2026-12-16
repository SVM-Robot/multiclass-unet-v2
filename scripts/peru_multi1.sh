#!/bin/bash
# ---------------------------------------------------------------------------
# Final training + evaluation job for the multiclass-unet-v2 UNet++ baseline.
#
# One Slurm array task per seed; each task trains one model and evaluates it on
# the validation and test splits.
#
#     sbatch scripts/peru_multi1.sh                 # 3 seeds (the default)
#     sbatch scripts/peru_multi1.sh --epochs 20     # extra flags go to src.train
#
# Afterwards (once every array task has finished):
#     python -m src.summarize_seeds --runs-root runs --pattern 'unetpp_r34_seed*' --split test
# ---------------------------------------------------------------------------
#SBATCH --job-name=peru_multi1
#SBATCH --account=NN8106K
#SBATCH --partition=accel
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-gpu=32G
#SBATCH --array=0-2
#SBATCH --output=/cluster/projects/nn8106k/svm/segm_multiclass1/runs/logs/%x-%A_%a.out
#SBATCH --error=/cluster/projects/nn8106k/svm/segm_multiclass1/runs/logs/%x-%A_%a.err

set -euo pipefail

# =============================== EDIT ME ===================================
REPO_DIR=/cluster/projects/nn8106k/svm/segm_multiclass1
DATA_ROOT=/cluster/projects/nn8106k/svm/data/peru
OUTPUT_ROOT=${REPO_DIR}/runs
VENV=/cluster/projects/nn8106k/svm/venv-lite

MODULES=(NRIS/GPU Python/3.12.3-GCCcore-13.3.0 PyTorch/2.10.0)

SEEDS=(42 1 2)            # must match --array=0-$(( ${#SEEDS[@]} - 1 ))

DATASET=peru
RUN_NAME=unetpp_r34
ARCH=unetplusplus
ENCODER=resnet34
ENCODER_WEIGHTS=imagenet  # 'none' trains from scratch
CHANNELS=1                # the three stored channels are identical; 1 is enough
EPOCHS=60
# Early stopping off: val_focus_dice is computed on 13 oil and 28 look-alike images, so it swings
# by +-0.5 between epochs and patience 10 picks a lucky epoch. Train all 60 epochs and let the
# best checkpoint (still selected on val_focus_dice) decide; set to e.g. 25 if you want the brake.
PATIENCE=0
BATCH_SIZE=8
LR=1e-3
SAVE_PANELS=8
# ===========================================================================

EXTRA_ARGS=("$@")

if [[ -r /opt/cray/pe/lmod/lmod/init/bash ]]; then
    . /opt/cray/pe/lmod/lmod/init/bash
fi
module --quiet reset
for module_name in "${MODULES[@]}"; do
    module load "${module_name}"
done
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

cd "${REPO_DIR}"

INDEX=${SLURM_ARRAY_TASK_ID:-0}
if (( INDEX >= ${#SEEDS[@]} )); then
    echo "array index ${INDEX} has no seed (SEEDS has ${#SEEDS[@]} entries)" >&2
    exit 0
fi
SEED=${SEEDS[$INDEX]}
RUN_DIR=${OUTPUT_ROOT}/${RUN_NAME}_seed${SEED}

mkdir -p "${RUN_DIR}" "${OUTPUT_ROOT}/logs"

echo "host=$(hostname) arch=$(uname -m) seed=${SEED} run_dir=${RUN_DIR}"
python -c "import torch, segmentation_models_pytorch as smp; print('torch', torch.__version__, 'smp', smp.__version__, 'cuda', torch.cuda.is_available())"

python -u -m src.train \
    --dataset "${DATASET}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUTPUT_ROOT}" \
    --run-name "${RUN_NAME}_seed${SEED}" \
    --arch "${ARCH}" \
    --encoder "${ENCODER}" \
    --encoder-weights "${ENCODER_WEIGHTS}" \
    --channels "${CHANNELS}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

for SPLIT in val test; do
    python -u -m src.evaluate \
        --dataset "${DATASET}" \
        --checkpoint "${RUN_DIR}/best.ckpt" \
        --data-root "${DATA_ROOT}" \
        --split "${SPLIT}" \
        --batch-size "${BATCH_SIZE}" \
        --save-panels "${SAVE_PANELS}" \
        --device cuda
done

echo "done seed=${SEED}"
