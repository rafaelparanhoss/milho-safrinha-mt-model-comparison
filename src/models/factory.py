from __future__ import annotations

from typing import Any

from torch import nn

from .deeplabv3plus import DeepLabV3Plus
from .fcn_vgg import FCNVGG
from .hrnet_lite import HRNetLite
from .unet2d import UNet2D
from .unetpp import UNetPlusPlus


def build_model(config: dict[str, Any]) -> nn.Module:
    name = str(config.get("name", "")).lower()
    if name == "unet2d":
        return UNet2D(
            in_channels=int(config.get("input_channels", 25)),
            out_channels=int(config.get("output_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
        )
    if name == "deeplabv3plus":
        return DeepLabV3Plus(
            in_channels=int(config.get("input_channels", 25)),
            out_channels=int(config.get("output_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
            dropout=float(config.get("dropout", 0.1)),
            batch_norm=bool(config.get("batch_norm", True)),
            aspp_rates=list(config.get("aspp_rates", [1, 6, 12, 18])),
        )
    if name == "fcn_vgg":
        return FCNVGG(
            in_channels=int(config.get("input_channels", 25)),
            out_channels=int(config.get("output_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
            dropout=float(config.get("dropout", 0.1)),
            batch_norm=bool(config.get("batch_norm", True)),
        )
    if name == "hrnet_lite":
        return HRNetLite(
            in_channels=int(config.get("input_channels", 25)),
            out_channels=int(config.get("output_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
            dropout=float(config.get("dropout", 0.1)),
            batch_norm=bool(config.get("batch_norm", True)),
        )
    if name == "unetpp":
        return UNetPlusPlus(
            in_channels=int(config.get("input_channels", 25)),
            out_channels=int(config.get("output_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
            dropout=float(config.get("dropout", 0.0)),
            batch_norm=bool(config.get("batch_norm", True)),
            deep_supervision=bool(config.get("deep_supervision", False)),
        )
    raise ValueError(f"Unknown model.name: {name!r}")
