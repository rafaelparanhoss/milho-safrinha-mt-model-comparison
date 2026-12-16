from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LossConfig:
    mode: str
    bce_weight: float
    dice_weight: float
    tversky_weight: float
    tversky_alpha: float
    tversky_beta: float


def resolve_loss_config(train_config: dict[str, Any]) -> LossConfig:
    raw = train_config.get("loss", "bce_dice")
    loss = raw if isinstance(raw, dict) else {"type": raw}
    mode = str(loss.get("type", "bce_dice")).lower()
    if mode not in {"bce", "dice", "bce_dice", "bce_tversky"}:
        raise ValueError("loss type must be one of: bce, dice, bce_dice, bce_tversky")
    return LossConfig(
        mode=mode,
        bce_weight=float(loss.get("bce_weight", 1.0)),
        dice_weight=float(loss.get("dice_weight", 0.3)),
        tversky_weight=float(loss.get("tversky_weight", 0.3)),
        tversky_alpha=float(loss.get("tversky_alpha", 0.7)),
        tversky_beta=float(loss.get("tversky_beta", 0.3)),
    )


def masked_loss(logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, loss_config: LossConfig, eps: float = 1.0e-6) -> torch.Tensor:
    valid_sum = valid_mask.sum().clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid_mask).sum() / valid_sum
    probs = torch.sigmoid(logits) * valid_mask
    target_valid = target * valid_mask
    intersection = (probs * target_valid).sum(dim=(1, 2, 3))
    denominator = probs.sum(dim=(1, 2, 3)) + target_valid.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * intersection + eps) / (denominator + eps))
    dice = dice.mean()
    false_positive = (probs * (1.0 - target_valid) * valid_mask).sum(dim=(1, 2, 3))
    false_negative = ((1.0 - probs) * target_valid * valid_mask).sum(dim=(1, 2, 3))
    tversky = 1.0 - (
        (intersection + eps)
        / (
            intersection
            + loss_config.tversky_alpha * false_positive
            + loss_config.tversky_beta * false_negative
            + eps
        )
    )
    tversky = tversky.mean()
    if loss_config.mode == "bce":
        return bce
    if loss_config.mode == "dice":
        return dice
    if loss_config.mode == "bce_tversky":
        return loss_config.bce_weight * bce + loss_config.tversky_weight * tversky
    return loss_config.bce_weight * bce + loss_config.dice_weight * dice
