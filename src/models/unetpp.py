from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for input_size in (in_channels, out_channels):
            layers.append(nn.Conv2d(input_size, out_channels, 3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetPlusPlus(nn.Module):
    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.0,
        batch_norm: bool = True,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision
        c = [base_channels * (2**i) for i in range(5)]
        self.pool = nn.MaxPool2d(2)
        block = lambda in_ch, out_ch: ConvBlock(in_ch, out_ch, dropout, batch_norm)
        self.x00 = block(in_channels, c[0])
        self.x10 = block(c[0], c[1])
        self.x20 = block(c[1], c[2])
        self.x30 = block(c[2], c[3])
        self.x40 = block(c[3], c[4])
        self.x01 = block(c[0] + c[1], c[0])
        self.x11 = block(c[1] + c[2], c[1])
        self.x21 = block(c[2] + c[3], c[2])
        self.x31 = block(c[3] + c[4], c[3])
        self.x02 = block(c[0] * 2 + c[1], c[0])
        self.x12 = block(c[1] * 2 + c[2], c[1])
        self.x22 = block(c[2] * 2 + c[3], c[2])
        self.x03 = block(c[0] * 3 + c[1], c[0])
        self.x13 = block(c[1] * 3 + c[2], c[1])
        self.x04 = block(c[0] * 4 + c[1], c[0])
        self.heads = nn.ModuleList([nn.Conv2d(c[0], out_channels, 1) for _ in range(4)])

    @staticmethod
    def up(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x00 = self.x00(x)
        x10 = self.x10(self.pool(x00))
        x20 = self.x20(self.pool(x10))
        x30 = self.x30(self.pool(x20))
        x40 = self.x40(self.pool(x30))
        x01 = self.x01(torch.cat([x00, self.up(x10, x00)], 1))
        x11 = self.x11(torch.cat([x10, self.up(x20, x10)], 1))
        x21 = self.x21(torch.cat([x20, self.up(x30, x20)], 1))
        x31 = self.x31(torch.cat([x30, self.up(x40, x30)], 1))
        x02 = self.x02(torch.cat([x00, x01, self.up(x11, x00)], 1))
        x12 = self.x12(torch.cat([x10, x11, self.up(x21, x10)], 1))
        x22 = self.x22(torch.cat([x20, x21, self.up(x31, x20)], 1))
        x03 = self.x03(torch.cat([x00, x01, x02, self.up(x12, x00)], 1))
        x13 = self.x13(torch.cat([x10, x11, x12, self.up(x22, x10)], 1))
        x04 = self.x04(torch.cat([x00, x01, x02, x03, self.up(x13, x00)], 1))
        outputs = [head(node) for head, node in zip(self.heads, [x01, x02, x03, x04])]
        return torch.stack(outputs).mean(0) if self.deep_supervision else outputs[-1]
