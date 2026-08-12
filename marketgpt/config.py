from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    context_length: int = 512
    horizons: list[int] = field(default_factory=lambda: [1, 4, 16, 64])
    embargo_steps: int = 64
    train_fraction: float = 0.82
    feature_names: list[str] = field(
        default_factory=lambda: ["return_1", "realized_vol", "signed_volume", "spread_bps"]
    )


@dataclass
class TokenizerConfig:
    bins_per_feature: int = 128
    clip_quantile: float = 0.002


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    n_experts: int = 4
    experts_per_token: int = 2
    d_ff: int = 1024
    dropout: float = 0.05
    max_seq_len: int = 2048
    n_assets: int = 512
    n_venues: int = 16


@dataclass
class LossConfig:
    token_weight: float = 1.0
    return_weight: float = 0.35
    vol_weight: float = 0.15
    ic_weight: float = 0.20
    moe_balance_weight: float = 0.01


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 4
    epochs: int = 4
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 200
    max_grad_norm: float = 1.0
    bf16: bool = True
    compile: bool = False
    fsdp: bool = False
    num_workers: int = 2
    log_every: int = 20


@dataclass
class ResearchConfig:
    seed: int = 17
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ResearchConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        return cls(
            seed=raw.get("seed", 17),
            data=DataConfig(**raw.get("data", {})),
            tokenizer=TokenizerConfig(**raw.get("tokenizer", {})),
            model=ModelConfig(**raw.get("model", {})),
            loss=LossConfig(**raw.get("loss", {})),
            train=TrainConfig(**raw.get("train", {})),
        )
