from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def norm(channels: int, enabled: bool) -> nn.Module:
    return nn.BatchNorm2d(channels) if enabled else nn.Identity()


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, batch_norm: bool) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=not batch_norm),
            norm(channels, batch_norm),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=not batch_norm),
            norm(channels, batch_norm),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.net(x))


class Downsample(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, batch_norm: bool) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=not batch_norm),
            norm(out_channels, batch_norm),
            nn.ReLU(inplace=True),
        )


class HRFusion(nn.Module):
    def __init__(self, channels: list[int], batch_norm: bool) -> None:
        super().__init__()
        self.channels = channels
        self.projections = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Conv2d(source, target, 1, bias=not batch_norm),
                            norm(target, batch_norm),
                        )
                        for source in channels
                    ]
                )
                for target in channels
            ]
        )
        self.refine = nn.ModuleList([ResidualBlock(channel, batch_norm) for channel in channels])

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = []
        for target_index, target in enumerate(features):
            fused = 0
            for source_index, source in enumerate(features):
                projected = self.projections[target_index][source_index](source)
                if projected.shape[-2:] != target.shape[-2:]:
                    projected = F.interpolate(projected, size=target.shape[-2:], mode="bilinear", align_corners=False)
                fused = fused + projected
            outputs.append(self.refine[target_index](F.relu(fused, inplace=True)))
        return outputs


class HRNetLite(nn.Module):
    """Compact three-resolution network preserving a full-resolution branch."""

    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.1,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, padding=1, bias=not batch_norm),
            norm(channels[0], batch_norm),
            nn.ReLU(inplace=True),
            ResidualBlock(channels[0], batch_norm),
        )
        self.down_half = Downsample(channels[0], channels[1], batch_norm)
        self.down_quarter = Downsample(channels[1], channels[2], batch_norm)
        self.branches1 = nn.ModuleList([ResidualBlock(channel, batch_norm) for channel in channels])
        self.fusion1 = HRFusion(channels, batch_norm)
        self.branches2 = nn.ModuleList([ResidualBlock(channel, batch_norm) for channel in channels])
        self.fusion2 = HRFusion(channels, batch_norm)
        self.head = nn.Sequential(
            nn.Conv2d(sum(channels), base_channels * 2, 3, padding=1, bias=not batch_norm),
            norm(base_channels * 2, batch_norm),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(base_channels * 2, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        high = self.stem(x)
        half = self.down_half(high)
        quarter = self.down_quarter(half)
        features = [branch(feature) for branch, feature in zip(self.branches1, [high, half, quarter])]
        features = self.fusion1(features)
        features = [branch(feature) for branch, feature in zip(self.branches2, features)]
        features = self.fusion2(features)
        high_size = features[0].shape[-2:]
        fused = torch.cat(
            [features[0]] + [F.interpolate(feature, size=high_size, mode="bilinear", align_corners=False) for feature in features[1:]],
            dim=1,
        )
        return self.head(fused)
