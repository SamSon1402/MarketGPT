import numpy as np
import torch

from marketgpt.model import MarketGPT, Top2MoE
from marketgpt.tokenizer import PointInTimeQuantizer, SPECIAL_TOKENS


def test_quantizer_feature_vocab_ranges():
    x = np.asarray(
        [[-0.01, 0.10], [0.00, 0.20], [0.01, 0.30], [0.02, 0.40]],
        dtype=np.float32,
    )
    q = PointInTimeQuantizer(["ret", "vol"], bins_per_feature=4).fit(x)
    ids = q.encode(x)
    assert ids.shape == x.shape
    assert ids[:, 0].min() >= SPECIAL_TOKENS
    assert ids[:, 1].min() >= SPECIAL_TOKENS + 4
    assert q.vocab_size == SPECIAL_TOKENS + 8


def test_top2_moe_shape_and_routing_fraction():
    moe = Top2MoE(d_model=32, d_ff=64, n_experts=4, experts_per_token=2)
    x = torch.randn(3, 7, 32)
    out = moe(x)
    assert out.hidden.shape == x.shape
    assert out.expert_fraction.shape == (4,)
    assert torch.isfinite(out.balance_loss)
    assert abs(float(out.expert_fraction.sum()) - 1.0) < 1e-5


def test_marketgpt_forward_shapes():
    model = MarketGPT(
        vocab_size=64,
        n_features=4,
        n_horizons=4,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_experts=4,
        experts_per_token=2,
        max_seq_len=128,
        n_assets=32,
        n_venues=4,
        dropout=0.0,
    )
    b, t = 3, 24
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, :4] = False

    out = model(
        token_ids=torch.randint(2, 64, (b, t)),
        asset_ids=torch.randint(0, 32, (b, t)),
        venue_ids=torch.randint(0, 4, (b, t)),
        channel_ids=torch.randint(0, 4, (b, t)),
        time_ids=torch.arange(t).repeat(b, 1),
        attention_mask=mask,
    )

    assert out["future_token_logits"].shape == (b, 4, 64)
    assert out["future_returns"].shape == (b, 4)
    assert out["future_vol"].shape == (b,)
    assert out["representation"].shape == (b, 64)
    assert torch.isfinite(out["moe_balance_loss"])
