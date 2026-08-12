from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return self.weight * x * torch.rsqrt(variance + self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freq = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freq.cos(), persistent=False)
        self.register_buffer("sin", freq.sin(), persistent=False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        # [batch, heads, sequence, head_dim]
        t = x.shape[-2]
        cos = self.cos[:t].to(dtype=x.dtype, device=x.device)[None, None, :, :]
        sin = self.sin[:t].to(dtype=x.dtype, device=x.device)[None, None, :, :]
        even, odd = x[..., ::2], x[..., 1::2]
        y_even = even * cos - odd * sin
        y_odd = even * sin + odd * cos
        return torch.stack((y_even, y_odd), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.groups = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)

    def _shape(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        q = self.rope.apply(self._shape(self.q_proj(x), self.n_heads))
        k = self.rope.apply(self._shape(self.k_proj(x), self.n_kv_heads))
        v = self._shape(self.v_proj(x), self.n_kv_heads)

        # Readable GQA implementation. Native/custom grouped attention kernels
        # avoid materializing repeated KV tensors at scale.
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        attn_mask = None
        if attention_mask is not None:
            invalid = ~attention_mask[:, None, None, :]
            attn_mask = torch.zeros(
                invalid.shape,
                dtype=x.dtype,
                device=x.device,
            ).masked_fill(invalid, float("-inf"))

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        b, _, t, _ = y.shape
        y = y.transpose(1, 2).contiguous().view(b, t, -1)
        return self.out_proj(y)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


@dataclass
class MoEOutput:
    hidden: torch.Tensor
    balance_loss: torch.Tensor
    expert_fraction: torch.Tensor


class Top2MoE(nn.Module):
    """
    Sparse top-k routing with exposed routing statistics.

    The expert loop prioritizes clarity. At production scale this should be
    replaced by grouped dispatch / expert parallel all-to-all.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        experts_per_token: int = 2,
    ) -> None:
        super().__init__()
        if not 1 <= experts_per_token <= n_experts:
            raise ValueError("invalid experts_per_token")
        self.n_experts = n_experts
        self.k = experts_per_token
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(d_model, d_ff) for _ in range(n_experts)]
        )

    def forward(self, x: torch.Tensor) -> MoEOutput:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs = F.softmax(self.router(flat), dim=-1)
        top_prob, top_idx = torch.topk(probs, k=self.k, dim=-1)
        top_prob = top_prob / top_prob.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        counts = torch.zeros(self.n_experts, dtype=x.dtype, device=x.device)

        for expert_id, expert in enumerate(self.experts):
            token_pos, slot = torch.where(top_idx == expert_id)
            if token_pos.numel() == 0:
                continue
            expert_out = expert(flat[token_pos])
            weight = top_prob[token_pos, slot].unsqueeze(-1)
            out.index_add_(0, token_pos, expert_out * weight)
            counts[expert_id] = token_pos.numel()

        fraction = counts / counts.sum().clamp_min(1.0)
        mean_prob = probs.mean(dim=0)
        balance = self.n_experts * torch.sum(fraction * mean_prob)

        return MoEOutput(
            hidden=out.view(shape),
            balance_loss=balance,
            expert_fraction=fraction.detach(),
        )


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        n_experts: int,
        experts_per_token: int,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.moe_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.moe = Top2MoE(
            d_model=d_model,
            d_ff=d_ff,
            n_experts=n_experts,
            experts_per_token=experts_per_token,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.dropout(self.attn(self.attn_norm(x), attention_mask))
        moe = self.moe(self.moe_norm(x))
        x = x + self.dropout(moe.hidden)
        return x, moe.balance_loss, moe.expert_fraction


class MarketGPT(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        n_features: int,
        n_horizons: int,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        d_ff: int = 1024,
        n_experts: int = 4,
        experts_per_token: int = 2,
        max_seq_len: int = 2048,
        n_assets: int = 512,
        n_venues: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.asset_embedding = nn.Embedding(n_assets, d_model)
        self.venue_embedding = nn.Embedding(n_venues, d_model)
        self.channel_embedding = nn.Embedding(n_features, d_model)
        self.time_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_ff=d_ff,
                    n_experts=n_experts,
                    experts_per_token=experts_per_token,
                    max_seq_len=max_seq_len,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)

        # Independent heads make horizon-specific conditional distributions explicit.
        self.future_token_heads = nn.ModuleList(
            [nn.Linear(d_model, vocab_size, bias=False) for _ in range(n_horizons)]
        )
        self.return_head = nn.Linear(d_model, n_horizons)
        self.vol_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
            nn.Softplus(),
        )

        # Tie nearest-horizon token decoder to input embeddings.
        self.future_token_heads[0].weight = self.token_embedding.weight

    def forward(
        self,
        token_ids: torch.Tensor,
        asset_ids: torch.Tensor,
        venue_ids: torch.Tensor,
        channel_ids: torch.Tensor,
        time_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = (
            self.token_embedding(token_ids)
            + self.asset_embedding(asset_ids)
            + self.venue_embedding(venue_ids)
            + self.channel_embedding(channel_ids)
            + self.time_embedding(
                time_ids.clamp_max(self.time_embedding.num_embeddings - 1)
            )
        )
        x = self.dropout(x)

        balance_losses = []
        routing = []
        for block in self.blocks:
            x, balance, fraction = block(x, attention_mask)
            balance_losses.append(balance)
            routing.append(fraction)

        x = self.norm(x)
        state = self._last_valid(x, attention_mask)

        token_logits = torch.stack(
            [head(state) for head in self.future_token_heads],
            dim=1,
        )

        return {
            "future_token_logits": token_logits,
            "future_returns": self.return_head(state),
            "future_vol": self.vol_head(state).squeeze(-1),
            "moe_balance_loss": torch.stack(balance_losses).mean(),
            "expert_fraction": torch.stack(routing).mean(dim=0),
            "representation": state,
        }

    @staticmethod
    def _last_valid(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        last = mask.long().sum(dim=1).sub(1).clamp_min(0)
        left_pad = (~mask).long().sum(dim=1)
        positions = (left_pad + last).clamp_max(x.shape[1] - 1)
        batch_idx = torch.arange(x.shape[0], device=x.device)
        return x[batch_idx, positions]
