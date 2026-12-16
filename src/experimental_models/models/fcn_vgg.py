from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class VGGBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        dropout: float,
        batch_norm: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_channels = in_channels
        for _ in range(depth):
            layers.append(
                nn.Conv2d(
                    current_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=not batch_norm,
                )
            )
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            current_channels = out_channels
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FCNVGG(nn.Module):
    """Light VGG-style encoder with FCN multiscale feature fusion."""

    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.1,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = [base_channels * scale for scale in (1, 2, 4, 8)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block1 = VGGBlock(in_channels, c1, 2, dropout, batch_norm)
        self.block2 = VGGBlock(c1, c2, 2, dropout, batch_norm)
        self.block3 = VGGBlock(c2, c3, 3, dropout, batch_norm)
        self.block4 = VGGBlock(c3, c4, 3, dropout, batch_norm)
        self.context = VGGBlock(c4, c4, 2, dropout, batch_norm)

        self.projections = nn.ModuleList(
            [
                nn.Conv2d(c1, base_channels, kernel_size=1),
                nn.Conv2d(c2, base_channels, kernel_size=1),
                nn.Conv2d(c3, base_channels, kernel_size=1),
                nn.Conv2d(c4, base_channels, kernel_size=1),
                nn.Conv2d(c4, base_channels, kernel_size=1),
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(base_channels * 5, base_channels, kernel_size=3, padding=1, bias=not batch_norm),
            nn.BatchNorm2d(base_channels) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]
        f1 = self.block1(x)
        f2 = self.block2(self.pool(f1))
        f3 = self.block3(self.pool(f2))
        f4 = self.block4(self.pool(f3))
        context = self.context(self.pool(f4))
        features = [f1, f2, f3, f4, context]
        projected = [
            F.interpolate(projection(feature), size=output_size, mode="bilinear", align_corners=False)
            for projection, feature in zip(self.projections, features)
        ]
        return self.fuse(torch.cat(projected, dim=1))
