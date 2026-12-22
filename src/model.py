"""Model factory: SMP architectures with a shared encoder configuration.

The released patches replicate one VV band across three identical channels.
Feeding all three to an ImageNet-pretrained encoder is redundant, so the default
is ``in_channels=1``: SMP's ``patch_first_conv`` sums the pretrained RGB kernels
into a single-channel kernel (``weight.sum(1, keepdim=True)``), i.e. three times
their mean when the input channels are identical. That factor is absorbed by the
BatchNorm that follows the stem, and the reduction is exact for replicated input.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn
import segmentation_models_pytorch as smp

from src.config import NUM_CLASSES

# Only decoders that share the ``encoder_depth`` + sequence ``decoder_channels``
# contract: with these, one encoder/decoder configuration describes every choice,
# so an architecture comparison changes exactly one thing.
ARCHITECTURES = {
    "unetplusplus": smp.UnetPlusPlus,
    "unet": smp.Unet,
    "manet": smp.MAnet,
}

# Decoder widths for encoder_depth=5 (SMP default); trimmed for shallower encoders.
DEFAULT_DECODER_CHANNELS: Sequence[int] = (256, 128, 64, 32, 16)

# Architectures that accept ``decoder_attention_type``.
ATTENTION_ARCHITECTURES = ("unetplusplus", "manet")


class SarInputAdapter(nn.Module):
    """Map one SAR band to three stem channels with matched spatial capacity."""

    def __init__(self, nonlinear: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=True)
        self.activation = nn.GELU() if nonlinear else nn.Identity()
        self.conv2 = nn.Conv2d(8, 3, kernel_size=1, bias=True)
        # Learn a correction around exact VV replication. Zeroing the last
        # layer makes both variants start as identity replication while still
        # allowing its weights to receive gradients on the first update.
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        correction = self.conv2(self.activation(self.conv1(image)))
        return image.expand(-1, 3, -1, -1) + correction


def build_model(
    arch: str = "unetplusplus",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 1,
    classes: int = NUM_CLASSES,
    encoder_depth: int = 5,
    decoder_channels: Optional[Sequence[int]] = None,
    decoder_attention_type: Optional[str] = None,
    input_adapter: str = "none",
):
    """Build an SMP segmentation model.

    ``decoder_attention_type`` is the SMP attention name (``"scse"``).

    ``encoder_weights`` accepts ``None``/``"none"`` for random initialisation or
    an SMP weight tag (``"imagenet"``, ``"ssl"``, ``"swsl"``, ...). Weights are
    fetched from the Hugging Face Hub on first use and cached under
    ``$HF_HOME`` (``~/.cache/huggingface``); on an offline machine pre-download
    them or pass ``--encoder-weights none``.
    """
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch!r}; choose from {sorted(ARCHITECTURES)}")
    if not 1 <= encoder_depth <= len(DEFAULT_DECODER_CHANNELS):
        raise ValueError(f"encoder_depth must be in [1, {len(DEFAULT_DECODER_CHANNELS)}], got {encoder_depth}")

    if decoder_channels is None:
        decoder_channels = tuple(DEFAULT_DECODER_CHANNELS)[:encoder_depth]
    decoder_channels = tuple(int(c) for c in decoder_channels)
    if len(decoder_channels) != encoder_depth:
        raise ValueError(
            f"decoder_channels has {len(decoder_channels)} entries but encoder_depth is {encoder_depth}"
        )

    if isinstance(encoder_weights, str) and encoder_weights.lower() in ("", "none", "null"):
        encoder_weights = None

    if input_adapter not in ("none", "spatial_linear", "spatial_nonlinear"):
        raise ValueError("input_adapter must be none, spatial_linear, or spatial_nonlinear")
    if input_adapter != "none" and int(in_channels) != 1:
        raise ValueError("spatial input adapters currently require one input channel")

    kwargs = dict(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3 if input_adapter != "none" else int(in_channels),
        classes=int(classes),
        encoder_depth=int(encoder_depth),
        decoder_channels=decoder_channels,
    )
    if decoder_attention_type not in (None, "", "none"):
        if arch not in ATTENTION_ARCHITECTURES:
            raise ValueError(f"{arch!r} does not support decoder_attention_type; supported: {ATTENTION_ARCHITECTURES}")
        kwargs["decoder_attention_type"] = decoder_attention_type

    try:
        model = ARCHITECTURES[arch](**kwargs)
        if input_adapter != "none":
            model = nn.Sequential(
                SarInputAdapter(nonlinear=input_adapter == "spatial_nonlinear"), model
            )
        return model
    except Exception as error:  # noqa: BLE001 - re-raised with an actionable message
        if encoder_weights is not None:
            raise RuntimeError(
                f"Could not build {arch}/{encoder_name} with encoder_weights={encoder_weights!r}: "
                f"{type(error).__name__}: {error}. "
                "If the weights could not be downloaded, pre-populate the Hugging Face cache "
                "(smp-hub/<encoder>.<tag>) or pass --encoder-weights none."
            ) from error
        raise


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["ARCHITECTURES", "ATTENTION_ARCHITECTURES", "DEFAULT_DECODER_CHANNELS", "build_model", "count_parameters"]
