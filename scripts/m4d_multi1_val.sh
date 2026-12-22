#!/bin/bash
# ---------------------------------------------------------------------------
# M4D training + evaluation on a val fold (the run the no-val baseline lacked
# something to compare against).
#
# M4D ships train/test only, so scripts/m4d_multi1.sh has no monitored metric:
# best.ckpt and early stopping switch themselves off and the final epoch is what
# gets evaluated. Here the 100-image val fold written by
# scripts/make_m4d_val_fold.py is used through the `m4d-val` profile, so the run
# selects on val_focus_dice like every peru run does:
#
#   * 200 epochs with ReduceLROnPlateau (--lr-scheduler, factor 0.5 on plateau),
#   * EarlyStopping patience 25 on val_focus_dice,
#   * best.ckpt = the best monitored epoch; it is evaluated on val and on the
#     official test split. last.ckpt is kept for forensics, not reported.
#
# Selection happens on val, never on test, so the reported test number stays
# comparable with the papers that pick their peak epoch on the test split. The
# fold is drawn from the train split only, so the 110 test images are untouched.
#
#   sbatch scripts/m4d_multi1_val.sh
#   sbatch scripts/m4d_multi1_val.sh --epochs 4          # extra flags go to src.train
#
# Regenerate the fold (writes manifests/m4d_patch_manifest_val.tsv in DATA_ROOT;
# the shipped manifest is left alone):
#   srun -A NN8106K -p accel --gpus-per-node=1 --mem-per-gpu=8G -t 00:20:00 \
#       bash -c 'source /opt/cray/pe/lmod/lmod/init/bash; module load NRIS/GPU Python/3.12.3-GCCcore-13.3.0 PyTorch/2.10.0; \
#                source /cluster/projects/nn8106k/svm/venv-lite/bin/activate; \
#                cd /cluster/projects/nn8106k/svm/segm_multiclass1 && python scripts/make_m4d_val_fold.py'
# ---------------------------------------------------------------------------
#SBATCH --job-name=m4d_val_multi1
#SBATCH --account=NN8106K
#SBATCH --partition=accel
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-gpu=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=/cluster/projects/nn8106k/svm/segm_multiclass1/runs/logs/m4d_multi1_val-%A_%a.out
#SBATCH --error=/cluster/projects/nn8106k/svm/segm_multiclass1/runs/logs/m4d_multi1_val-%A_%a.err

set -euo pipefail

# -------------------------------------------------------------------- EDIT ME
REPO_DIR=/cluster/projects/nn8106k/svm/segm_multiclass1
DATA_ROOT=/cluster/projects/nn8106k/svm/data/M4D
OUTPUT_ROOT=${REPO_DIR}/runs
VENV=/cluster/projects/nn8106k/svm/venv-lite
MODULES="NRIS/GPU Python/3.12.3-GCCcore-13.3.0 PyTorch/2.10.0"

DATASET=m4d-val
INPUT_ADAPTER=${INPUT_ADAPTER:-none} # none | spatial_linear | spatial_nonlinear
RUN_PREFIX="m4dval_unetpp_r34_${INPUT_ADAPTER}"
SEEDS=(42 1 2)

ARCH=unetplusplus
ENCODER=resnet34
CHANNELS=1                # the three stored channels are identical; 1 is enough
# The 60-epoch fixed-lr baseline was still descending on train loss when it
# stopped (minimum at the last epoch in all three seeds), while the peru runs
# this codebase was tuned on passed their val minimum around epoch 30-50. The
# epoch budget is therefore larger and the lr schedule - not the epoch count -
# is what keeps the tail cheap: early stopping ends a seed 25 epochs after its
# best val_focus_dice.
EPOCHS=200
PATIENCE=25
# 1250x650 is zero-padded to 672x1280 (multiples of 32) and the padding is
# cropped away before the loss and the metrics. 902 train images -> 113
# steps/epoch at batch 8.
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
echo "dataset=${DATASET} data_root=${DATA_ROOT} epochs=${EPOCHS} patience=${PATIENCE} batch=${BATCH_SIZE} lr=${LR} scheduler=plateau input_adapter=${INPUT_ADAPTER}"
echo "host=$(hostname) start=$(date -Is)"

python -u -m src.train \
    --dataset "${DATASET}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUTPUT_ROOT}" \
    --run-name "${RUN_NAME}" \
    --arch "${ARCH}" \
    --encoder "${ENCODER}" \
    --input-adapter "${INPUT_ADAPTER}" \
    --channels "${CHANNELS}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --lr-scheduler \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --seed "${SEED}" \
    --device cuda \
    "$@"

# Selection is on val, so best.ckpt is the checkpoint that gets reported. The test split also
# writes the per-sample probability payloads (eval_test/probs, ~1 GB) that src.inspect and
# notebooks/uncertainty_analysis.ipynb read; add "--save-probabilities" to the val call too if
# you want the same view of the fold.
for SPLIT in val test; do
    PROBS=""
    if [ "${SPLIT}" = "test" ]; then
        PROBS="--save-probabilities"
    fi
    python -u -m src.evaluate \
        --dataset "${DATASET}" \
        --data-root "${DATA_ROOT}" \
        --checkpoint "${RUN_DIR}/best.ckpt" \
        --split "${SPLIT}" \
        --batch-size "${BATCH_SIZE}" \
        --device cuda \
        ${PROBS}
done

echo "done=$(date -Is) run_dir=${RUN_DIR}"
