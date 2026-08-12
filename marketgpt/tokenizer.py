from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PAD_TOKEN = 0
MASK_TOKEN = 1
SPECIAL_TOKENS = 2


@dataclass
class QuantizerState:
    edges: np.ndarray
    feature_names: list[str]
    bins_per_feature: int

    @property
    def vocab_size(self) -> int:
        return SPECIAL_TOKENS + len(self.feature_names) * self.bins_per_feature


class PointInTimeQuantizer:
    """
    Feature-wise empirical quantizer.

    `fit` must only see the training period. Fitting on the full history would
    leak future distribution information into historical token assignments.
    """

    def __init__(
        self,
        feature_names: list[str],
        bins_per_feature: int = 128,
        clip_quantile: float = 0.002,
    ) -> None:
        self.feature_names = feature_names
        self.bins_per_feature = bins_per_feature
        self.clip_quantile = clip_quantile
        self.state: QuantizerState | None = None

    def fit(self, x: np.ndarray) -> "PointInTimeQuantizer":
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("x must have shape [n_observations, n_features]")

        q = np.linspace(
            self.clip_quantile,
            1.0 - self.clip_quantile,
            self.bins_per_feature + 1,
        )
        edges = np.stack(
            [np.quantile(x[:, j], q) for j in range(x.shape[1])],
            axis=0,
        )
        # Ensure strictly monotonic numerical boundaries for low-variance columns.
        eps = np.arange(edges.shape[1], dtype=np.float64) * 1e-12
        edges = np.maximum.accumulate(edges + eps[None, :], axis=1)

        self.state = QuantizerState(
            edges=edges,
            feature_names=list(self.feature_names),
            bins_per_feature=self.bins_per_feature,
        )
        return self

    @property
    def vocab_size(self) -> int:
        self._check_fit()
        assert self.state is not None
        return self.state.vocab_size

    def encode(self, x: np.ndarray) -> np.ndarray:
        self._check_fit()
        assert self.state is not None
        if x.shape[1] != len(self.feature_names):
            raise ValueError("feature dimension mismatch")

        out = np.empty_like(x, dtype=np.int64)
        for j in range(x.shape[1]):
            internal = self.state.edges[j, 1:-1]
            local_bin = np.searchsorted(internal, x[:, j], side="right")
            offset = SPECIAL_TOKENS + j * self.bins_per_feature
            out[:, j] = offset + local_bin
        return out

    def _check_fit(self) -> None:
        if self.state is None:
            raise RuntimeError("fit quantizer on the training period first")
