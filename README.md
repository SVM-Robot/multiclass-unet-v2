# multiclass-unet-v2 — UNet++ (SMP) baseline on the Peruvian SAR oil-spill benchmark

Clean, self-contained baseline for **5-class semantic segmentation** of Sentinel-1 SAR patches
(`0 sea · 1 oil · 2 lookalike · 3 ship · 4 land`) using
[`segmentation-models-pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch) **UNet++**.

Dataset: *Peruvian Coastal Sentinel-1 SAR Oil Spill Segmentation Dataset* —
2,013 patches (512×512 uint8, 3 identical VV channels), 40 acquisitions, predefined
incident-separated partitions **train 1594 / val 81 / test 338**.

Headline metric: **focus dice** = mean of the oil and look-alike dice (the two classes the benchmark
is about; sea/land/ship are also reported).

---

## 1. What to change before running

Everything lives in two places:

| where | what |
| --- | --- |
| `src/config.py` | `DATA_ROOT` (dataset root) and `OUTPUT_ROOT` (where runs are written) |
| `scripts/osf_multi1.sh` | same paths again, plus the Slurm `#SBATCH` header, seeds, and hyperparameters |

Command-line flags override the config defaults (`--data-root`, `--output-dir`).

---

## 2. Install

```bash
git clone https://github.com/SVM-Robot/multiclass-unet-v2.git && cd multiclass-unet-v2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On the NRIS cluster the prepared environment is `/cluster/projects/nn8106k/svm/venv-lite`
(torch 2.14 + cu130, lightning 2.6.5, SMP 0.6.0). It is an **aarch64** environment, so it only runs
on the GPU partition (`accel`), not on the x86 login node.

---

## 3. The channel question (three identical channels)

Each patch is stored as `512×512×3`, but all three channels are the same VV intensity
(`info.md` §4). Feeding the redundancy to the network only triples the first convolution's cost and
makes the ImageNet stem meaningful for a channel it never saw.

**Default: `--channels 1`** — read band 1 only, `in_channels=1`.

SMP handles this correctly: when pretrained weights are requested with `in_channels=1`,
`patch_first_conv` sets the stem to `weight.sum(dim=1, keepdim=True)`
(`segmentation_models_pytorch/encoders/_utils.py`) — the sum (3× the mean) of the three RGB
kernels, which is exactly the right reduction for a replicated grayscale input; the constant factor
is absorbed by the BatchNorm after the stem. `tests/test_model.py::PretrainedStemTests` asserts this
against a 3-channel reference.

`--channels 3` (replicate band 1 three times) is available for an ablation; it is *not* a different
input, just a different stem shape.

---

## 4. Splits and seeds

* The partitions come from `manifests/patch_manifest.tsv` and are **never re-derived**. They are
  incident-separated (no acquisition crosses a split), which is the point of the benchmark —
  cross-validation would mix incidents and destroy comparability.
* `src.datamodule` asserts the expected counts (1594/81/338) and fails loudly otherwise
  (`--allow-split-mismatch` to opt out for another dataset version).
* Uncertainty is therefore measured over **seeds**, not folds: `osf_multi1.sh` runs one Slurm array
  task per seed (`SEEDS=(42 1 2)`) and `python -m src.summarize_seeds` reports mean ± std.
* Augmentation draws from the global numpy RNG, seeded per dataloader worker
  (`src/datamodule.seed_worker`), so workers and epochs see different transforms — with a fixed seed
  the whole run stays reproducible.
* Augmentation is **geometric only** (rot90, h/v flip). Photometric jitter is excluded: the 8-bit
  values are calibrated SAR intensities and brightness/contrast jitter would corrupt the radiometric
  signal that separates oil from look-alikes.

Normalisation is the one documented in `info.md`: `(x / 255 − 0.4854) / 0.1782`.

---

## 5. Model

```python
smp.UnetPlusPlus(
    encoder_name="resnet34", encoder_weights="imagenet", in_channels=1, classes=5,
    encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16),
)
```

`--arch unetplusplus|unet|manet` switches the decoder while keeping the encoder identical, so
architecture comparisons change exactly one thing. (Only the SMP decoders that share the
`encoder_depth` + sequence `decoder_channels` contract are exposed, which is what makes that
guarantee hold.) `--decoder-attention scse` adds the SMP attention module to UNet++/MAnet.
`--encoder-weights none` trains from scratch (no Hugging Face download); SMP 0.6.0 pulls weights
from `smp-hub/<encoder>.<tag>`, so on an offline machine pre-populate `$HF_HOME` or use `none`.

---

## 6. Loss

```
L = L_pixel + dice_weight · L_dice          # defaults: seg_loss="ce", dice_weight=1.0

L_pixel = CrossEntropyLoss(weight=w)                (--seg-loss ce)
        | FocalLoss(mode="multiclass", gamma=2, class_weights=w)   (--seg-loss focal)
        | SoftCrossEntropyLoss(smooth_factor)       (--seg-loss ce_smooth, unweighted)
L_dice  = DiceLoss(mode="multiclass", class_weights=w)
```

Why this shape:

* **CE** trains every pixel of every class and is stable; the class weights `w` stop it from
  collapsing onto sea (84 % of all pixels).
* **Dice** is what the benchmark reports, and its per-class normalisation is scale-invariant — a
  2 000-pixel oil patch and a 200 000-pixel look-alike region contribute comparably. Without it the
  rare classes are learned last and worst.
* `--seg-loss focal` (`γ=2`) is the cheap alternative when the easy sea pixels dominate the gradient;
  `ce_smooth` (label smoothing) cannot take class weights (SMP's `SoftCrossEntropyLoss` has no
  `weight` argument) and raises instead of silently ignoring them.

Class weights (`--class-weights`, default **invfreq**):

```
w_c = clip( sqrt(median_freq / freq_c), min_weight=0.5, max_weight=5.0 )
```

computed from the **training split pixels only** and cached under `runs/_cache/`. For this dataset
the training shares are sea 83.47 %, oil 7.10 %, look-alike 4.54 %, ship 0.138 %, land 4.75 %, giving

| sea | oil | lookalike | ship | land |
| --- | --- | --- | --- | --- |
| 0.50 | 0.82 | 1.02 | 5.00 | 1.00 |

The square root damps the ratios and the cap matters: `ship` is 0.14 % of the pixels and would
otherwise get a weight ≈ 35× sea, which destabilises training. `--class-weights uniform` disables
weighting, `--class-weights prior` uses a fixed `[0.5, 2, 2, 1, 1]` prior. The exact vector is printed
at the start of every run.

---

## 7. Training

```bash
# final job: 3 seeds as a Slurm array, then evaluation on val + test
sbatch scripts/osf_multi1.sh
sbatch scripts/osf_multi1.sh --epochs 20 --dice-weight 0.5     # extra flags reach src.train

# aggregate the seeds afterwards
python -m src.summarize_seeds --runs-root runs --pattern 'unetpp_r34_seed*' --split test
python -m src.summarize_seeds --run unetpp_r34_seed42 --run unetpp_r34_seed1 --split test   # pick runs
```

The aggregate prints two tables - pooled/image-wise Dice (the repository's own `focus_dice`) and
pooled IoU per class with `mIoU`, the convention the M4D literature quotes - and writes both into
`summary_seeds_<split>.json`. A summary written before `mIoU` existed (the peru runs) has no `miou`
key, so `compare_runs` derives it from that run's per-class IoUs and names it under
`runs_with_derived_miou`; a run with no IoU at all is reported as `n/a` and left out of the means.

```bash
# one run interactively
python -m src.train --data-root /path/to/peru --output-dir runs --run-name dev --encoder resnet18 \
    --encoder-weights none --encoder-depth 3 --decoder-channels 32 16 8 --epochs 2 \
    --limit-train-batches 4
```

| knob | default | notes |
| --- | --- | --- |
| dataset | `peru` | `--dataset m4d` switches the whole profile: data root, manifest, normalisation, padding, expected split sizes |
| epochs | 60 | `scripts/osf_multi1.sh` sets `PATIENCE=0`: with 13 oil / 28 look-alike val images `val_focus_dice` swings by ±0.5 per epoch, so patience 10 stops a seed at a noise peak; `--patience 25` re-enables the brake |
| batch size | 8 | 512² patches |
| optimiser | Adam, lr 1e-3 | `--optimizer adamw --weight-decay 1e-5` is the alternative |
| schedule | off | `--lr-scheduler` adds `ReduceLROnPlateau` on `val_focus_dice` |
| precision | auto | `bf16-mixed` on GPU, `32-true` on CPU; `--precision 32-true` forces full fp32 |
| monitor | `val_focus_dice` | pooled dice of oil + look-alike; never ship/land |

`best.ckpt` is the checkpoint of the best monitored epoch, `last.ckpt` that of the final epoch (two
callbacks; `save_last=True` alone would only have written a copy of the best, since it copies
whenever a checkpoint is saved).

Outputs per run: `best.ckpt`, `last.ckpt`, `logs/` (CSV, always on), `train_args.json`, and after
evaluation `eval_val/` + `eval_test/` with `summary_*.json`, `per_sample_*.csv`, `confusion_*.npy`,
`panels/*.png`. Add `--tensorboard` to also write `tb_logs/` (needs the optional `tensorboard`
package; the prepared venv does not ship it).

### M4D (full resolution)

```bash
sbatch scripts/m4d_multi1.sh          # 3 seeds x 60 epochs + evaluation on the official test split
sbatch scripts/m4d_multi1_val.sh      # 3 seeds x 200 epochs on a val fold, select on val_focus_dice
```

M4D patches are 1250x650, which no depth-5 UNet++ accepts, so the dataset zero-pads them to
**672x1280** and every consumer crops them back to the real size before the loss and the metrics
(`src.metrics.valid_crop`; a test asserts that a confidently wrong border cannot move any score).
The release has fewer images than peru but 3.3x more pixels per image: 1002 train images at batch 8
is 126 steps per epoch, needing 13.5 GiB of activations in bf16 (6.8 GiB at batch 4, measured).

| | peru | m4d | m4d-val |
| --- | --- | --- | --- |
| patches (train/val/test) | 1594 / 81 / 338 | 1002 / - / 110 | 902 / 100 / 110 |
| image size | 512x512 | 1250x650, padded to 672x1280 | same as m4d |
| normalisation | `(x/255 - 0.4854) / 0.1782` | `(x/255 - 0.5111) / 0.2419` (measured on its train split) | same as m4d |
| files | TIFF + PNG masks | JPEG + PNG masks (Pillow decodes the JPEG) | same as m4d |
| validation | yes | none - validation, `best.ckpt` and early stopping switch themselves off | yes, 100 images (79 oil / 44 look-alike) |

The release ships train/test only, so `m4d` has nothing to select on: each seed trains its fixed 60
epochs and `last.ckpt` (the final epoch) is what gets evaluated. `m4d-val` is the same data with a
100-image fold carved out of the train split by `scripts/make_m4d_val_fold.py` into
`manifests/m4d_patch_manifest_val.tsv` (seed 0, stratified by class presence; the shipped manifest is
left untouched, so the `m4d` baseline stays reproducible). The fold only makes the existing
machinery usable - `val_focus_dice`, `best.ckpt`, early stopping and `--lr-scheduler`, all of which
need a val loop - and `scripts/m4d_multi1_val.sh` runs it for 200 epochs with a plateau schedule and
`--patience 25`, reporting the val-selected checkpoint. Selection is on val, never on test, so the
number stays comparable with the M4D papers that pick their peak epoch on the test split.

Class names, ids and order are identical to
peru; `--class-weights invfreq` is recomputed from the M4D train split and cached under its own name
(`runs/_cache/train_class_pixels_m4d_5c.npy`; `m4d-val` uses `..._m4d-val_5c.npy` for its 902-image
split). Summaries report `miou`, the headline number of
the M4D literature. For the notebooks, pass `dataset="m4d"` to `report.predict_sample`.

Verification shortcut (unit tests + one tiny epoch + evaluation, GPU node):

```bash
srun -A NN8106K -p accel --gpus-per-node=1 --mem-per-gpu=16G -t 00:20:00 bash scripts/smoke_test.sh
```

---

## 8. Evaluation

```bash
python -m src.evaluate --checkpoint runs/unetpp_r34_seed42/best.ckpt --split test [--device cuda]
```

* per-class **dice (present)**, **dice / IoU / precision / recall (pooled)**, `images_present`, `pixels`;
* `focus_dice` (the headline), `focus_dice_present`, macro dice, micro dice/IoU, a 5×5 pixel confusion
  matrix, and the predicted vs. true pixel share (catches collapse onto sea);
* `per_sample_*.csv` with per-image dice, per-class ground-truth pixel counts and focus-dice ranking;
* `panels/*.png` for the worst focus-dice images plus a random subset.

### Metric conventions (read this before quoting a number)

| name in the JSON | meaning |
| --- | --- |
| `per_class[c]["dice"]` | image-wise: mean over the images **that contain class c** (a 2-pixel oil patch counts as much as a 20 000-pixel one) |
| `per_class[c]["dice_dataset"]` | pooled: Dice over all pixels of the split, false positives included (the standard benchmark Dice) |
| `focus_dice` | mean of the pooled dice of **oil** and **look-alike** — the headline and the selection metric |
| `focus_dice_present` | the same pair restricted to the images that contain them |
| `micro_*` | every class and pixel pooled into one number |

*An absent class is never scored.* The arithmetic `eps/eps` of an empty denominator is 1.0, which
would hand a model that predicts nothing a large score on a rare class: on the test split look-alike
is absent from 196/338 images and oil from 284/338, so an empty prediction would collect **0.580 and
0.840 "dice"** and a null model would land at `focus_dice ≈ 0.710` while segmenting nothing at all.
Per-class image-wise scores therefore average only the images where the class occurs (and `0.0` is
reported for a class with no ground-truth pixel at all); `tests/test_metrics.py` pins both behaviours,
and a training batch where a class is missing contributes no value to that class's epoch metric.

Summaries written **before** the metric fix (anything without a `focus_dice_present` key) still carry
the inflated per-image dice. The run overview marks them with `*` and `compare_runs` names them under
`stale_runs`; regenerate them with `python -m src.evaluate --checkpoint <run>/best.ckpt --split {val,test}`.

Split statistics when reading numbers: the val split has oil in 13/81 images and look-alike in 28/81,
the test split oil in 54/338, look-alike in 142/338, ships in 14/338. Rare-class numbers are noisy
there, which is why selection uses oil + look-alike and runs are repeated over seeds.

---

## 9. Notebooks

| notebook | needs | shows |
| --- | --- | --- |
| `notebooks/summarize_seeds.ipynb` | numpy + matplotlib (the light `venv-notebook`), no GPU, no torch | which runs exist, mean ± std over the runs you name (Dice and pooled IoU / mIoU), per-run bars, `summary_seeds_<split>.json` |
| `notebooks/inspect_results.ipynb` | torch + rasterio (the training env, or a local clone with the checkpoint) | per-class table, confusion matrix, per-class bars, worst/best images, saved panels, live single-sample inference |

Both are thin wrappers around `src/report.py`, and each starts with an **EDIT ME** path cell
(`REPO_ROOT`, `RUNS_ROOT`, `SPLIT`, `PATTERN`, `RUN_NAMES` / `RUN_DIR`, `DATA_ROOT`, `CHECKPOINT`).

The light one is the notebook twin of the CLI, and can also be executed headless:

```bash
source /cluster/projects/nn8106k/svm/venv-notebook/bin/activate
jupyter execute notebooks/summarize_seeds.ipynb     # runs it, prints the tables
python -m src.summarize_seeds --run unetpp_r34_seed42 --run unetpp_r34_seed1 --split test
```

---

## 10. A/B checklist

Change one thing at a time, always against the same fixed split:

1. `--arch unetplusplus` vs `unet` vs `manet` (same encoder) — the architecture effect.
2. `--encoder-weights imagenet` vs `none` — does pretraining transfer to 8-bit SAR?
3. `--channels 1` vs `3`.
4. `--seg-loss ce` vs `focal`.
5. `--class-weights invfreq` vs `uniform` vs `prior`.
6. `--encoder resnet34` vs `efficientnet-b0` / `tu-*`.
7. `--decoder-attention scse`.
8. `--dice-weight 1.0` vs `0.5` / `2.0`.

---

## 11. Layout

```
src/config.py         paths + dataset constants (EDIT ME)
src/data.py           manifest parsing, patch loading, normalisation, augmentation
src/datamodule.py     LightningDataModule, worker seeding
src/model.py          SMP model factory (arch/encoder/depth/attention)
src/losses.py         combo loss + class-weight strategies
src/metrics.py        confusion statistics -> dice/IoU/precision/recall/f1
src/lit_module.py     LightningModule + checkpoint loading
src/train.py          training entry point
src/evaluate.py       evaluation entry point (CPU-capable)
src/report.py         analysis helpers used by the notebook
src/summarize_seeds.py  mean +- std across runs
src/visualize.py      palette, error maps, panels
scripts/osf_multi1.sh   final Slurm array job (train + evaluate per seed)
scripts/smoke_test.sh   quick end-to-end check
tests/                  unittest suite (no pytest needed)
```
