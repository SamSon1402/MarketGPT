from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import PAD_TOKEN, PointInTimeQuantizer


@dataclass(frozen=True)
class MarketRow:
    timestamp_ns: int
    asset_id: int
    venue_id: int
    features: tuple[float, ...]
    future_returns: tuple[float, ...]
    future_vol: float


def read_jsonl(path: str | Path) -> list[MarketRow]:
    rows: list[MarketRow] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            rows.append(
                MarketRow(
                    timestamp_ns=int(obj["timestamp_ns"]),
                    asset_id=int(obj["asset_id"]),
                    venue_id=int(obj.get("venue_id", 0)),
                    features=tuple(float(v) for v in obj["features"]),
                    future_returns=tuple(float(v) for v in obj["future_returns"]),
                    future_vol=float(obj["future_vol"]),
                )
            )
    return rows


def purged_chronological_split(
    rows: list[MarketRow],
    train_fraction: float,
    embargo_steps: int,
) -> tuple[list[MarketRow], list[MarketRow]]:
    """
    Purge observations around the train/validation boundary.

    With overlapping forward-return horizons, an embargo reduces leakage from
    target windows that straddle the split.
    """
    ordered = sorted(rows, key=lambda r: (r.timestamp_ns, r.asset_id))
    unique_ts = sorted({r.timestamp_ns for r in ordered})
    boundary_idx = int(len(unique_ts) * train_fraction)

    if boundary_idx <= embargo_steps or boundary_idx + embargo_steps >= len(unique_ts):
        raise ValueError("not enough timestamps for requested embargo")

    train_end_ts = unique_ts[boundary_idx - embargo_steps]
    valid_start_ts = unique_ts[boundary_idx + embargo_steps]

    train = [r for r in ordered if r.timestamp_ns < train_end_ts]
    valid = [r for r in ordered if r.timestamp_ns >= valid_start_ts]
    return train, valid


class MultiAssetSequenceDataset(Dataset):
    """
    Causal sequences with explicit asset/channel/time identity.

    Each row contributes one token per feature channel. This is deliberately
    not treated as anonymous text: the model receives asset, venue, feature,
    and relative-time embeddings alongside each token.
    """

    def __init__(
        self,
        rows: list[MarketRow],
        quantizer: PointInTimeQuantizer,
        context_length: int,
        horizons: list[int],
    ) -> None:
        if not rows:
            raise ValueError("rows cannot be empty")
        self.rows = sorted(rows, key=lambda r: (r.timestamp_ns, r.asset_id))
        self.quantizer = quantizer
        self.context_length = context_length
        self.horizons = horizons
        self.n_features = len(rows[0].features)

        raw = np.asarray([r.features for r in self.rows], dtype=np.float32)
        self.tokens = quantizer.encode(raw)
        self.valid_endpoints = list(range(1, len(self.rows)))

    def __len__(self) -> int:
        return len(self.valid_endpoints)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        end = self.valid_endpoints[idx]
        rows_per_context = max(1, self.context_length // self.n_features)
        start = max(0, end - rows_per_context)
        chunk_rows = self.rows[start:end]
        chunk_tokens = self.tokens[start:end]

        token_ids: list[int] = []
        asset_ids: list[int] = []
        venue_ids: list[int] = []
        channel_ids: list[int] = []
        time_ids: list[int] = []

        for local_t, (row, token_vec) in enumerate(zip(chunk_rows, chunk_tokens)):
            for channel, token in enumerate(token_vec):
                token_ids.append(int(token))
                asset_ids.append(row.asset_id)
                venue_ids.append(row.venue_id)
                channel_ids.append(channel)
                time_ids.append(local_t)

        token_ids = token_ids[-self.context_length:]
        asset_ids = asset_ids[-self.context_length:]
        venue_ids = venue_ids[-self.context_length:]
        channel_ids = channel_ids[-self.context_length:]
        time_ids = time_ids[-self.context_length:]

        pad = self.context_length - len(token_ids)
        attention_mask = [0] * pad + [1] * len(token_ids)
        token_ids = [PAD_TOKEN] * pad + token_ids
        asset_ids = [0] * pad + asset_ids
        venue_ids = [0] * pad + venue_ids
        channel_ids = [0] * pad + channel_ids
        time_ids = [0] * pad + time_ids

        target_row = self.rows[end]
        future_token_ids = self._future_return_tokens(end)

        return {
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
            "asset_ids": torch.tensor(asset_ids, dtype=torch.long),
            "venue_ids": torch.tensor(venue_ids, dtype=torch.long),
            "channel_ids": torch.tensor(channel_ids, dtype=torch.long),
            "time_ids": torch.tensor(time_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.bool),
            "future_token_ids": torch.tensor(future_token_ids, dtype=torch.long),
            "future_returns": torch.tensor(target_row.future_returns, dtype=torch.float32),
            "future_vol": torch.tensor(target_row.future_vol, dtype=torch.float32),
            "target_asset_id": torch.tensor(target_row.asset_id, dtype=torch.long),
        }

    def _future_return_tokens(self, end: int) -> np.ndarray:
        """
        Research simplification: take feature channel 0 at future row offsets.

        A production implementation should define future indices per asset in
        event-time or wall-clock time, not raw panel-row index.
        """
        result = []
        for h in self.horizons:
            future_idx = min(end + h, len(self.rows) - 1)
            result.append(self.tokens[future_idx, 0])
        return np.asarray(result, dtype=np.int64)


def collate_market_batch(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    return {k: torch.stack([item[k] for item in batch], dim=0) for k in batch[0]}
