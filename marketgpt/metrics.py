from __future__ import annotations

import torch
import torch.nn.functional as F


def _rank(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(len(x), device=x.device, dtype=torch.float32)
    return ranks


def spearman_ic(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.flatten()
    target = target.flatten()
    if pred.numel() < 3:
        return float("nan")
    rp = _rank(pred)
    rt = _rank(target)
    rp = rp - rp.mean()
    rt = rt - rt.mean()
    den = torch.sqrt(rp.square().sum() * rt.square().sum()).clamp_min(1e-12)
    return float((rp * rt).sum() / den)


def directional_hit_rate(pred: torch.Tensor, target: torch.Tensor) -> float:
    valid = target.ne(0)
    if not valid.any():
        return float("nan")
    return float((pred[valid].sign() == target[valid].sign()).float().mean())


def token_perplexity(logits: torch.Tensor, targets: torch.Tensor) -> float:
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    return float(torch.exp(ce).clamp_max(1e6))


@torch.no_grad()
def evaluate_predictions(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    pred = outputs["future_returns"].float().cpu()
    target = batch["future_returns"].float().cpu()

    result = {
        "token_ppl": token_perplexity(
            outputs["future_token_logits"].float().cpu(),
            batch["future_token_ids"].cpu(),
        ),
        "hit_rate": directional_hit_rate(pred, target),
        "rank_ic": spearman_ic(pred, target),
        "return_mae_bps": float((pred - target).abs().mean() * 10_000.0),
        "vol_mae_bps": float(
            (
                outputs["future_vol"].float().cpu()
                - batch["future_vol"].float().cpu()
            ).abs().mean()
            * 10_000.0
        ),
    }
    for h in range(pred.shape[1]):
        result[f"hit_rate_h{h}"] = directional_hit_rate(pred[:, h], target[:, h])
        result[f"rank_ic_h{h}"] = spearman_ic(pred[:, h], target[:, h])
    return result
