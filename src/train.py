"""Train one SMP segmentation model on a benchmark split.

    python -m src.train --dataset peru --run-name unetpp_r34_seed42 --seed 42
    python -m src.train --dataset m4d  --run-name m4d_unetpp_r34_seed42 --seed 42

One process == one seed. The ``scripts/*_multi1.sh`` files fan the seeds out
over a Slurm job array and evaluate every run afterwards.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from src.config import (
    CLASS_NAMES,
    DEFAULT_CHANNELS,
    DEFAULT_PROFILE,
    NUM_CLASSES,
    OUTPUT_ROOT,
    PROFILES,
    get_profile,
)
from src.data import class_pixel_counts
from src.datamodule import SegDataModule
from src.lit_module import SegLitModule
from src.losses import (
    SEG_LOSSES,
    WEIGHT_MODES,
    class_weights_for,
    describe_class_weights,
    frequencies_to_text,
)
from src.model import ARCHITECTURES, count_parameters

MONITOR = "val_focus_dice"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument("--data-root", type=Path, default=None, help="default: the data root of --dataset")
    parser.add_argument("--output-dir", type=Path, default=None, help=f"parent directory of the run (default: {OUTPUT_ROOT})")
    parser.add_argument("--run-name", type=str, default="unetpp_r34", help="sub-directory of --output-dir that holds this run")
    parser.add_argument("--cache-dir", type=Path, default=None, help="class-frequency cache (default: <output-dir>/_cache)")

    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), default="unetplusplus")
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--encoder-weights", type=str, default="imagenet", help="'none' for random init")
    parser.add_argument(
        "--input-adapter", choices=("none", "spatial_linear", "spatial_nonlinear"), default="none",
        help="optional matched 1->8 3x3 -> 3-channel SAR adapter before the pretrained RGB stem",
    )
    parser.add_argument("--encoder-depth", type=int, default=5)
    parser.add_argument("--decoder-channels", type=int, nargs="*", default=None)
    parser.add_argument(
        "--decoder-attention", type=str, default=None, help="'scse'; UNet++/MAnet only (SMP implements no other value)"
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=DEFAULT_CHANNELS,
        help="1 = single VV band (recommended; the three stored channels are identical), 3 = replicate",
    )

    parser.add_argument("--seg-loss", choices=SEG_LOSSES, default="ce")
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--smooth-factor", type=float, default=0.05)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--class-weights", choices=WEIGHT_MODES, default="invfreq")
    parser.add_argument("--min-class-weight", type=float, default=0.5)
    parser.add_argument("--max-class-weight", type=float, default=5.0)

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=("adam", "adamw", "sgd"), default="adam")
    parser.add_argument("--lr-scheduler", action="store_true", default=False)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10, help="early-stopping patience on val_focus_dice (0 disables)")
    parser.add_argument("--grad-clip", type=float, default=0.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu", "mps"))
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=("auto", "32-true", "bf16-mixed", "16-mixed", "bf16-true"),
        help="'auto' = bf16-mixed on GPU, 32-true on CPU",
    )
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--no-validation", action="store_true", default=False, help="smoke runs: skip val entirely")

    parser.add_argument(
        "--limit-train-batches",
        type=float,
        default=None,
        help="None=all; <=1 is a fraction of the epoch, >1 a batch count (smoke runs)",
    )
    parser.add_argument("--limit-val-batches", type=float, default=None)
    parser.add_argument("--allow-split-mismatch", action="store_true", default=False)
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        default=False,
        help="also log to TensorBoard (needs the optional 'tensorboard' package); CSV logging is always on",
    )
    return parser.parse_args(argv)


class EpochPrinter(Callback):
    """One or two lines per epoch (validation first, then training), read from the metrics
    Lightning has already reduced; ``on_fit_start`` explains the ordering once.

    The internal logger connector reduces the ``on_epoch=True`` values before any
    user callback runs, so these are the current epoch's numbers.
    """

    def on_fit_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        message = (
            'two lines per epoch - the "val_*" line is printed before the "train_*" line of '
            "the same epoch number, because Lightning runs the train-epoch-end callback after "
            "validation has finished"
            if trainer.enable_validation
            else "one line per epoch (train_*): this run performs no validation"
        )
        print(f"log: {message}", flush=True)

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        if "train_loss" not in metrics:
            return
        print(
            f"epoch={trainer.current_epoch + 1:03d}/{trainer.max_epochs:03d} "
            f"train_loss={_f(metrics.get('train_loss')):.4f} "
            f"train_focus_dice={_f(metrics.get('train_focus_dice')):.4f}",
            flush=True,
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        if "val_loss" not in metrics:
            return
        print(
            f"epoch={trainer.current_epoch + 1:03d}/{trainer.max_epochs:03d} "
            f"val_loss={_f(metrics.get('val_loss')):.4f} "
            f"val_focus_dice={_f(metrics.get('val_focus_dice')):.4f} "
            f"val_focus_dice_present={_f(metrics.get('val_focus_dice_present')):.4f} "
            + " ".join(f"val_dice_{name}={_f(metrics.get(f'val_dice_{name}')):.4f}" for name in CLASS_NAMES),
            flush=True,
        )

    def on_fit_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        best = getattr(trainer.checkpoint_callback, "best_model_score", None)
        best_path = getattr(trainer.checkpoint_callback, "best_model_path", "")
        if best is not None:
            print(f"best {MONITOR}={float(best):.4f} checkpoint={best_path}", flush=True)


def build_loggers(run_dir: Path, enable_tensorboard: bool) -> list:
    """CSV logging always; TensorBoard only when requested and installed."""
    loggers = [CSVLogger(save_dir=str(run_dir), name="logs", version=0)]
    if not enable_tensorboard:
        return loggers
    try:
        import tensorboard  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "--tensorboard requires the optional 'tensorboard' package (pip install tensorboard)"
        ) from error
    loggers.append(TensorBoardLogger(save_dir=str(run_dir), name="tb_logs", version=0))
    return loggers


def resolve_precision(value: str, accelerator: str) -> str:
    """Lightning has no 'auto'; resolve it per accelerator."""
    if value == "auto":
        return "bf16-mixed" if accelerator == "gpu" else "32-true"
    return value


def resolve_limit(value):
    """Lightning wants a fraction in (0, 1] or an int batch count."""
    if value is None:
        return 1.0
    if value <= 0:
        raise ValueError("--limit-*-batches must be positive")
    return int(value) if value > 1 else float(value)


def _f(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def resolve_accelerator(device: str) -> tuple[str, int]:
    if device == "auto":
        if torch.cuda.is_available():
            return "gpu", 1
        if torch.backends.mps.is_available():
            return "mps", 1
        return "cpu", 1
    if device == "cuda":
        return "gpu", 1
    if device in ("cpu", "mps"):
        return device, 1
    raise ValueError(f"Unsupported device {device!r}")


def train_frequencies(datamodule: SegDataModule, cache_path: Path) -> np.ndarray:
    if cache_path.is_file():
        counts = np.load(cache_path)
    else:
        counts = class_pixel_counts(datamodule.samples("train"))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, counts)
    return counts


def main(argv=None) -> int:
    args = parse_args(argv)
    profile = get_profile(args.dataset)
    if args.data_root is not None:
        profile = replace(profile, data_root=Path(args.data_root))

    run_dir = Path(args.output_dir or OUTPUT_ROOT) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(args.output_dir or OUTPUT_ROOT) / "_cache"
    (run_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    L.seed_everything(args.seed, workers=True)

    datamodule = SegDataModule(
        profile=profile,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        channels=args.channels,
        augment=not args.no_augment,
        pin_memory=args.device != "cpu",
        seed=args.seed,
        allow_split_mismatch=args.allow_split_mismatch,
    )
    datamodule.setup()

    frequencies = None
    if args.class_weights == "invfreq":
        # The cache is per dataset: a peru frequency table must never weight m4d.
        cache_path = cache_dir / f"train_class_pixels_{profile.name}_{NUM_CLASSES}c.npy"
        frequencies = train_frequencies(datamodule, cache_path)
    class_weights = class_weights_for(
        args.class_weights,
        frequencies=frequencies,
        num_classes=NUM_CLASSES,
        min_weight=args.min_class_weight,
        max_weight=args.max_class_weight,
    )

    print(f"dataset={profile.name} data_root={profile.data_root} pad_to={profile.pad_to}", flush=True)
    active = {split: size for split, size in datamodule.split_sizes().items() if size}
    print("split_sizes " + " ".join(f"{split}={size}" for split, size in active.items()), flush=True)
    if frequencies is not None:
        print(frequencies_to_text(frequencies, CLASS_NAMES), flush=True)
    print(describe_class_weights(class_weights, CLASS_NAMES), flush=True)

    module = SegLitModule(
        arch=args.arch,
        encoder_name=args.encoder,
        encoder_weights=args.encoder_weights,
        in_channels=args.channels,
        num_classes=NUM_CLASSES,
        encoder_depth=args.encoder_depth,
        decoder_channels=args.decoder_channels,
        decoder_attention_type=args.decoder_attention,
        input_adapter=args.input_adapter,
        seg_loss=args.seg_loss,
        dice_weight=args.dice_weight,
        class_weights=None if class_weights is None else [float(w) for w in class_weights],
        smooth_factor=args.smooth_factor,
        focal_gamma=args.focal_gamma,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        lr_scheduler=args.lr_scheduler,
        lr_patience=args.lr_patience,
    )
    print(
        f"model arch={args.arch} encoder={args.encoder} weights={args.encoder_weights} "
        f"channels={args.channels} input_adapter={args.input_adapter} params={count_parameters(module.model):,}",
        flush=True,
    )

    # A dataset without a val split (M4D) skips validation entirely: no best.ckpt and no
    # early stopping, so the final epoch (last.ckpt) is what gets evaluated.
    validate = not args.no_validation and datamodule.has_split("val")
    if not validate and not args.no_validation:
        print(
            f"note: dataset {profile.name!r} has no val split - validation, best.ckpt "
            "and early stopping are disabled",
            flush=True,
        )
    monitor = MONITOR
    callbacks = [
        ModelCheckpoint(
            dirpath=run_dir,
            filename="best",
            monitor=None if not validate else monitor,
            mode="max",
            save_top_k=0 if not validate else 1,
            enable_version_counter=False,
        ),
        # `save_last=True` on the callback above only writes a last.ckpt *copy whenever a checkpoint
        # is saved*, i.e. whenever the monitored metric improves - so last.ckpt silently held the
        # best epoch, not the final one. This callback has no monitor, which makes Lightning keep
        # the checkpoint of the last epoch under the fixed name `last.ckpt`.
        #
        # `save_on_train_epoch_end=True` is required, not cosmetic: ModelCheckpoint's automatic
        # choice returns False whenever `check_val_every_n_epoch != 1` (which is how a run without
        # a val split is configured), and the validation-end path cannot fire without a val loop -
        # so an M4D-style run wrote no checkpoint at all.
        ModelCheckpoint(
            dirpath=run_dir,
            filename="last",
            monitor=None,
            save_top_k=1,
            save_on_train_epoch_end=True,
            enable_version_counter=False,
        ),
        EpochPrinter(),
    ]
    if args.patience > 0 and validate:
        callbacks.append(EarlyStopping(monitor=monitor, mode="max", patience=args.patience))

    loggers = build_loggers(run_dir, args.tensorboard)

    accelerator, devices = resolve_accelerator(args.device)
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator=accelerator,
        devices=devices,
        default_root_dir=str(run_dir),
        callbacks=callbacks,
        logger=loggers,
        precision=resolve_precision(args.precision, accelerator),
        gradient_clip_val=args.grad_clip,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=None if not validate else 1,
        limit_val_batches=0 if not validate else resolve_limit(args.limit_val_batches),
        limit_train_batches=resolve_limit(args.limit_train_batches),
    )
    trainer.fit(module, datamodule)

    print(f"run_dir={run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
