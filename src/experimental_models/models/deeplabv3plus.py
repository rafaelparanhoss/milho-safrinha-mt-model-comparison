from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        batch_norm: bool = True,
    ) -> None:
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=not batch_norm,
            ),
            nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
        )


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, batch_norm: bool) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(in_channels, out_channels, stride=stride, batch_norm=batch_norm),
            ConvBNReLU(out_channels, out_channels, batch_norm=batch_norm),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ASPP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rates: list[int],
        dropout: float,
        batch_norm: bool,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                ConvBNReLU(
                    in_channels,
                    out_channels,
                    kernel_size=1 if rate == 1 else 3,
                    dilation=rate,
                    batch_norm=batch_norm,
                )
                for rate in rates
            ]
        )
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            ConvBNReLU(out_channels * (len(rates) + 1), out_channels, kernel_size=1, batch_norm=batch_norm),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        pooled = F.interpolate(self.image_pool(x), size=size, mode="bilinear", align_corners=False)
        return self.project(torch.cat([branch(x) for branch in self.branches] + [pooled], dim=1))


class DeepLabV3Plus(nn.Module):
    """Compact DeepLabV3+ for multisensor binary segmentation."""

    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.1,
        batch_norm: bool = True,
        aspp_rates: list[int] | None = None,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = [base_channels * scale for scale in (1, 2, 4, 8)]
        self.stem = EncoderBlock(in_channels, c1, stride=2, batch_norm=batch_norm)
        self.low_level = EncoderBlock(c1, c2, stride=2, batch_norm=batch_norm)
        self.encoder3 = EncoderBlock(c2, c3, stride=2, batch_norm=batch_norm)
        self.encoder4 = EncoderBlock(c3, c4, stride=2, batch_norm=batch_norm)
        self.aspp = ASPP(c4, c3, aspp_rates or [1, 6, 12, 18], dropout, batch_norm)
        self.low_projection = ConvBNReLU(c2, base_channels, kernel_size=1, batch_norm=batch_norm)
        self.decoder = nn.Sequential(
            ConvBNReLU(c3 + base_channels, c2, batch_norm=batch_norm),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            ConvBNReLU(c2, c2, batch_norm=batch_norm),
            nn.Conv2d(c2, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]
        x = self.stem(x)
        low = self.low_level(x)
        x = self.encoder3(low)
        x = self.encoder4(x)
        x = F.interpolate(self.aspp(x), size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat([x, self.low_projection(low)], dim=1))
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
