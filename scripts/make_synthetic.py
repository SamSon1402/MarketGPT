from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def generate(
    out: Path,
    assets: int,
    steps: int,
    horizons: list[int],
    seed: int,
) -> None:
    """
    Synthetic panel with weak persistent common/sector/idiosyncratic factors.

    The generator exists to validate mechanics, not to claim economic realism.
    """
    rng = np.random.default_rng(seed)
    sectors = max(4, int(np.sqrt(assets)))
    asset_sector = rng.integers(0, sectors, size=assets)
    total = steps + max(horizons) + 2

    common = np.zeros(total)
    sector_state = np.zeros((sectors, total))
    idio = np.zeros((assets, total))

    for t in range(1, total):
        common[t] = 0.985 * common[t - 1] + rng.normal(0, 0.00035)
        sector_state[:, t] = (
            0.96 * sector_state[:, t - 1]
            + 0.3 * common[t]
            + rng.normal(0, 0.00045, size=sectors)
        )
        idio[:, t] = (
            0.35 * idio[:, t - 1]
            + rng.normal(0, 0.0009, size=assets)
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    base_ts = 1_700_000_000_000_000_000
    minute_ns = 60_000_000_000

    with open(out, "w", encoding="utf-8") as f:
        for t in range(1, steps):
            for asset in range(assets):
                sec = asset_sector[asset]
                ret = 0.45 * common[t] + 0.65 * sector_state[sec, t] + idio[asset, t]
                vol = (
                    0.0015
                    + 0.6 * abs(common[t])
                    + 0.4 * abs(sector_state[sec, t])
                    + abs(rng.normal(0, 0.00025))
                )
                signed_volume = (
                    0.2 * np.sign(ret)
                    + 0.35 * np.tanh(sector_state[sec, t] * 700)
                    + rng.normal(0, 0.65)
                )
                spread_bps = max(0.15, 1.1 + 800 * vol + rng.normal(0, 0.25))

                future_returns = []
                for h in horizons:
                    j = min(t + h, total - 1)
                    future_returns.append(float(
                        0.45 * common[j]
                        + 0.65 * sector_state[sec, j]
                        + idio[asset, j]
                    ))

                f.write(json.dumps({
                    "timestamp_ns": base_ts + t * minute_ns,
                    "asset_id": asset,
                    "venue_id": asset % 4,
                    "features": [
                        float(ret),
                        float(vol),
                        float(signed_volume),
                        float(spread_bps),
                    ],
                    "future_returns": future_returns,
                    "future_vol": float(vol),
                }) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=int, default=64)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    generate(
        args.out,
        assets=args.assets,
        steps=args.steps,
        horizons=[1, 4, 16, 64],
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
