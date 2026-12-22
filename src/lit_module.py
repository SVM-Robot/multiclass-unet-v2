"""LightningModule wrapping an SMP model, the combo loss and the metrics."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from lightning.pytorch import LightningModule

from src.config import CLASS_NAMES, FOCUS_CLASSES, NUM_CLASSES
from src.losses import ComboLoss
from src.metrics import batch_stats, scores_from_stats, valid_crop
from src.model import build_model


def load_trained_module(checkpoint_path, map_location="cpu"):
    """Rebuild a :class:`SegLitModule` from a Lightning checkpoint.

    Done by hand instead of ``LightningModule.load_from_checkpoint`` because
    torch>=2.6 defaults ``weights_only=True``, which can reject Lightning's
    checkpoint payload. Returns ``(module, raw_checkpoint)``.
    """
    try:
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only argument
        checkpoint = torch.load(checkpoint_path, map_location=map_location)

    hparams = dict(checkpoint.get("hyper_parameters", {}))
    hparams.pop("_class_path", None)
    module = SegLitModule(**hparams)
    module.load_state_dict(checkpoint["state_dict"])
    module.eval()
    return module, checkpoint


class SegLitModule(LightningModule):
    """Training/validation loop for multi-class segmentation.

    Every epoch-level metric is produced inside the ``*_step`` hooks with
    ``self.log(..., on_step=False, on_epoch=True)``: Lightning reduces it in its
    own internal ``on_*_epoch_end`` callback, i.e. *before* user callbacks and
    before ``ModelCheckpoint``/``EarlyStopping`` run, so checkpoint selection and
    the epoch printer see the current epoch. Each logged value is the image-wise
    score of that batch; Lightning averages the batches.

    Exact, image-weighted numbers for reporting come from ``src.evaluate``,
    which walks the split itself.
    """

    def __init__(
        self,
        arch: str = "unetplusplus",
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        num_classes: int = NUM_CLASSES,
        encoder_depth: int = 5,
        decoder_channels: Optional[Sequence[int]] = None,
        decoder_attention_type: Optional[str] = None,
        input_adapter: str = "none",
        seg_loss: str = "ce",
        dice_weight: float = 1.0,
        class_weights: Optional[Sequence[float]] = None,
        smooth_factor: float = 0.05,
        focal_gamma: float = 2.0,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer: str = "adam",
        lr_scheduler: bool = False,
        lr_patience: int = 3,
        lr_factor: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = build_model(
            arch=arch,
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            encoder_depth=encoder_depth,
            decoder_channels=decoder_channels,
            decoder_attention_type=decoder_attention_type,
            input_adapter=input_adapter,
        )
        self.criterion = ComboLoss(
            seg_loss=seg_loss,
            dice_weight=dice_weight,
            class_weights=class_weights,
            num_classes=num_classes,
            smooth_factor=smooth_factor,
            focal_gamma=focal_gamma,
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)

    def _scores(self, logits: torch.Tensor, target: torch.Tensor) -> dict:
        return scores_from_stats(*batch_stats(logits, target, self.hparams.num_classes))

    def _log_scores(self, prefix: str, scores: dict, prog_bar: bool = False) -> None:
        """Log this batch's pooled scores; Lightning averages them over the epoch.

        A pooled per-class score is 1.0 by construction when the class has no
        pixel in the batch, so such batches are skipped instead of averaged in
        (Lightning reduces only the steps that logged a key). ``focus_dice`` is
        the selection metric (``MONITOR``) and averages the focus classes that
        occur in the batch, so the epoch value is a pooled mean over the batches
        that had something to find - a lower bound of the exact split-level
        number that ``src.evaluate`` reports, never an inflated one.
        """
        focus_names = [CLASS_NAMES[index] for index in FOCUS_CLASSES]
        focus_entries = [scores["per_class"][name] for name in focus_names]
        if any(entry["pixels"] > 0 for entry in focus_entries):
            self.log(
                f"{prefix}_focus_dice",
                scores["focus_dice"],
                on_step=False,
                on_epoch=True,
                prog_bar=prog_bar,
                sync_dist=True,
            )
            self.log(
                f"{prefix}_focus_dice_present",
                scores["focus_dice_present"],
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        for name, entry in scores["per_class"].items():
            if entry["pixels"] > 0:
                self.log(
                    f"{prefix}_dice_{name}", entry["dice_dataset"], on_step=False, on_epoch=True, sync_dist=True
                )

    # ------------------------------------------------------------------ steps
    def training_step(self, batch, batch_idx):
        logits = self(batch["image"])
        # The padded border is not part of the scene (src.metrics.valid_crop).
        logits, target = valid_crop(logits, batch["mask"], batch.get("valid_hw"))
        total, parts = self.criterion(logits, target)
        self.log("train_loss", total, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_seg", parts["seg"], on_step=False, on_epoch=True)
        self.log("train_dice_loss", parts["dice"], on_step=False, on_epoch=True)
        self._log_scores("train", self._scores(logits, target))
        return total

    def validation_step(self, batch, batch_idx):
        logits = self(batch["image"])
        logits, target = valid_crop(logits, batch["mask"], batch.get("valid_hw"))
        total, _ = self.criterion(logits, target)
        self.log("val_loss", total, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self._log_scores("val", self._scores(logits, target), prog_bar=True)
        return total

    def test_step(self, batch, batch_idx):
        logits = self(batch["image"])
        logits, target = valid_crop(logits, batch["mask"], batch.get("valid_hw"))
        total, _ = self.criterion(logits, target)
        self.log("test_loss", total, on_step=False, on_epoch=True, sync_dist=True)
        self._log_scores("test", self._scores(logits, target))
        return total

    # -------------------------------------------------------------- optimizer
    def configure_optimizers(self):
        if self.hparams.optimizer == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
            )
        elif self.hparams.optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
            )
        elif self.hparams.optimizer == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=self.hparams.lr,
                momentum=0.9,
                weight_decay=self.hparams.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer {self.hparams.optimizer!r}")

        if not self.hparams.lr_scheduler:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="max",
                    factor=self.hparams.lr_factor,
                    patience=self.hparams.lr_patience,
                ),
                "monitor": "val_focus_dice",
                "interval": "epoch",
            },
        }


def class_names_from_module(module: SegLitModule) -> list[str]:
    return list(CLASS_NAMES[: int(module.hparams.num_classes)])


__all__ = ["SegLitModule", "class_names_from_module", "load_trained_module"]
