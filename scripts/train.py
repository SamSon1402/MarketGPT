from __future__ import annotations

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from marketgpt.config import ResearchConfig
from marketgpt.data import (
    MultiAssetSequenceDataset,
    collate_market_batch,
    purged_chronological_split,
    read_jsonl,
)
from marketgpt.distributed import init_distributed, wrap_fsdp
from marketgpt.model import MarketGPT
from marketgpt.tokenizer import PointInTimeQuantizer
from marketgpt.trainer import Trainer


def seed_everything(seed: int, rank: int) -> None:
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, cfg, shuffle: bool, world: int, rank: int):
    sampler = None
    if world > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world,
            rank=rank,
            shuffle=shuffle,
            drop_last=shuffle,
        )

    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.train.num_workers > 0,
        collate_fn=collate_market_batch,
        drop_last=shuffle,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    args = p.parse_args()

    cfg = ResearchConfig.from_yaml(args.config)
    rank, world, local_rank = init_distributed()
    seed_everything(cfg.seed, rank)

    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )

    rows = read_jsonl(args.data)
    train_rows, valid_rows = purged_chronological_split(
        rows,
        cfg.data.train_fraction,
        cfg.data.embargo_steps,
    )

    # Critical leakage control: quantizer sees train rows only.
    train_x = np.asarray([r.features for r in train_rows], dtype=np.float32)
    quantizer = PointInTimeQuantizer(
        cfg.data.feature_names,
        bins_per_feature=cfg.tokenizer.bins_per_feature,
        clip_quantile=cfg.tokenizer.clip_quantile,
    ).fit(train_x)

    train_ds = MultiAssetSequenceDataset(
        train_rows,
        quantizer,
        cfg.data.context_length,
        cfg.data.horizons,
    )
    valid_ds = MultiAssetSequenceDataset(
        valid_rows,
        quantizer,
        cfg.data.context_length,
        cfg.data.horizons,
    )

    model = MarketGPT(
        vocab_size=quantizer.vocab_size,
        n_features=len(cfg.data.feature_names),
        n_horizons=len(cfg.data.horizons),
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        n_kv_heads=cfg.model.n_kv_heads,
        d_ff=cfg.model.d_ff,
        n_experts=cfg.model.n_experts,
        experts_per_token=cfg.model.experts_per_token,
        max_seq_len=cfg.model.max_seq_len,
        n_assets=cfg.model.n_assets,
        n_venues=cfg.model.n_venues,
        dropout=cfg.model.dropout,
    ).to(device)

    if cfg.train.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    model = wrap_fsdp(model, cfg.train.fsdp)

    train_loader = make_loader(train_ds, cfg, True, world, rank)
    valid_loader = make_loader(valid_ds, cfg, False, world, rank)

    Trainer(model, cfg, device, rank=rank).fit(train_loader, valid_loader)


if __name__ == "__main__":
    main()
