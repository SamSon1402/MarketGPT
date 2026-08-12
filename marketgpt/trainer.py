from __future__ import annotations

import json
import math
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from .config import ResearchConfig
from .distributed import distributed_enabled, reduce_mean
from .losses import compute_loss
from .metrics import evaluate_predictions


def cosine_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return min_lr + coeff * (max_lr - min_lr)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        cfg: ResearchConfig,
        device: torch.device,
        rank: int = 0,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.rank = rank
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            betas=(0.9, 0.95),
            fused=device.type == "cuda",
        )
        self.global_step = 0

    def fit(self, train_loader: DataLoader, valid_loader: DataLoader) -> None:
        updates_per_epoch = math.ceil(
            len(train_loader) / self.cfg.train.grad_accum_steps
        )
        total_updates = updates_per_epoch * self.cfg.train.epochs

        for epoch in range(self.cfg.train.epochs):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

            self.model.train()
            running = 0.0
            log_t0 = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)

            for micro_step, batch in enumerate(train_loader):
                batch = {
                    k: v.to(self.device, non_blocking=True)
                    for k, v in batch.items()
                }

                amp = self.cfg.train.bf16 and self.device.type == "cuda"
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=amp,
                ):
                    outputs = self.model(
                        token_ids=batch["token_ids"],
                        asset_ids=batch["asset_ids"],
                        venue_ids=batch["venue_ids"],
                        channel_ids=batch["channel_ids"],
                        time_ids=batch["time_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                    breakdown = compute_loss(
                        outputs,
                        batch,
                        token_weight=self.cfg.loss.token_weight,
                        return_weight=self.cfg.loss.return_weight,
                        vol_weight=self.cfg.loss.vol_weight,
                        ic_weight=self.cfg.loss.ic_weight,
                        moe_balance_weight=self.cfg.loss.moe_balance_weight,
                    )
                    loss = breakdown.total / self.cfg.train.grad_accum_steps

                loss.backward()
                running += float(breakdown.total.detach())

                should_step = (
                    (micro_step + 1) % self.cfg.train.grad_accum_steps == 0
                    or micro_step + 1 == len(train_loader)
                )
                if not should_step:
                    continue

                lr = cosine_lr(
                    self.global_step,
                    self.cfg.train.warmup_steps,
                    total_updates,
                    self.cfg.train.lr,
                    self.cfg.train.min_lr,
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = lr

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.cfg.train.max_grad_norm,
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

                if self.rank == 0 and self.global_step % self.cfg.train.log_every == 0:
                    dt = time.perf_counter() - log_t0
                    print(json.dumps({
                        "epoch": epoch,
                        "step": self.global_step,
                        "loss": running / self.cfg.train.log_every,
                        "lr": lr,
                        "updates_per_sec": self.cfg.train.log_every / max(dt, 1e-6),
                        "expert_fraction": (
                            outputs["expert_fraction"]
                            .float()
                            .detach()
                            .cpu()
                            .round(decimals=4)
                            .tolist()
                        ),
                    }))
                    running = 0.0
                    log_t0 = time.perf_counter()

            metrics = self.evaluate(valid_loader)
            if self.rank == 0:
                print(json.dumps({"epoch": epoch, "validation": metrics}, indent=2))

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        sums: dict[str, float] = {}
        batches = 0

        for batch in loader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            outputs = self.model(
                token_ids=batch["token_ids"],
                asset_ids=batch["asset_ids"],
                venue_ids=batch["venue_ids"],
                channel_ids=batch["channel_ids"],
                time_ids=batch["time_ids"],
                attention_mask=batch["attention_mask"],
            )
            metrics = evaluate_predictions(outputs, batch)
            for key, value in metrics.items():
                if math.isnan(value):
                    continue
                sums[key] = sums.get(key, 0.0) + value
            batches += 1

        if batches == 0:
            return {}
        local = {k: v / batches for k, v in sums.items()}
        if not distributed_enabled():
            return local

        reduced = {}
        for key, value in local.items():
            reduced[key] = float(
                reduce_mean(torch.tensor(value, device=self.device)).cpu()
            )
        return reduced
