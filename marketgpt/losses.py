from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossBreakdown:
    total: torch.Tensor
    token: torch.Tensor
    returns: torch.Tensor
    volatility: torch.Tensor
    ic: torch.Tensor
    moe_balance: torch.Tensor


def negative_pearson_ic(
    prediction: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Differentiable training regularizer.

    Proper research evaluation should calculate cross-sectional IC separately
    at each timestamp; this batch approximation is not a substitute for that.
    """
    pred = prediction - prediction.mean(dim=0, keepdim=True)
    tgt = target - target.mean(dim=0, keepdim=True)
    num = (pred * tgt).mean(dim=0)
    den = (
        pred.pow(2).mean(dim=0).sqrt()
        * tgt.pow(2).mean(dim=0).sqrt()
    ).clamp_min(eps)
    return -(num / den).mean()


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    token_weight: float,
    return_weight: float,
    vol_weight: float,
    ic_weight: float,
    moe_balance_weight: float,
) -> LossBreakdown:
    token_loss = F.cross_entropy(
        outputs["future_token_logits"].flatten(0, 1),
        batch["future_token_ids"].flatten(),
    )
    return_loss = F.smooth_l1_loss(
        outputs["future_returns"],
        batch["future_returns"],
        beta=0.002,
    )
    vol_loss = F.smooth_l1_loss(
        outputs["future_vol"],
        batch["future_vol"],
        beta=0.002,
    )
    ic_loss = negative_pearson_ic(
        outputs["future_returns"],
        batch["future_returns"],
    )
    moe_balance = outputs["moe_balance_loss"]

    total = (
        token_weight * token_loss
        + return_weight * return_loss
        + vol_weight * vol_loss
        + ic_weight * ic_loss
        + moe_balance_weight * moe_balance
    )
    return LossBreakdown(
        total=total,
        token=token_loss.detach(),
        returns=return_loss.detach(),
        volatility=vol_loss.detach(),
        ic=ic_loss.detach(),
        moe_balance=moe_balance.detach(),
    )
