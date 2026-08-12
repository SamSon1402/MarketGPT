# MarketGPT

A research-oriented PyTorch codebase for learning reusable multi-asset market representations with **multi-token prediction**, grouped-query attention, sparse Mixture-of-Experts blocks, and distributed training.

The repository implements the research-critical core. It does not pretend to contain licensed exchange feeds, production portfolio construction, internal cluster infrastructure, or live execution.

## Implemented

- Multi-asset time-series tokenization using train-period-only quantiles
- Explicit asset, venue, feature-channel, and time embeddings
- Long-context causal Transformer
- Grouped Query Attention (GQA) with RoPE
- Sparse top-2 Mixture-of-Experts
- Multi-token / multi-horizon prediction
- Continuous forward-return and volatility heads
- Multi-task objective:
  - future-token cross entropy
  - Smooth L1 return loss
  - volatility loss
  - differentiable IC regularizer
  - MoE load-balancing loss
- Quant evaluation:
  - token perplexity
  - direction hit rate
  - Spearman rank IC
  - return error in basis points
- Purged chronological train/validation split with embargo
- PyTorch Distributed / FSDP path
- BF16, fused AdamW, gradient accumulation, clipping, `torch.compile` switch
- Deterministic synthetic multi-asset generator
- Unit tests and research notes

## Research question

> Does multi-token prediction learn market state representations that transfer across instruments and regimes better than one-step forecasting?

## Layout

```text
marketgpt/
  config.py
  tokenizer.py
  data.py
  model.py
  losses.py
  metrics.py
  distributed.py
  trainer.py
scripts/
  make_synthetic.py
  train.py
configs/
  research_small.yaml
tests/
  test_core.py
docs/
  RESEARCH_NOTES.md
```

## Quick start

```bash
python -m scripts.make_synthetic --out data/synthetic.jsonl --assets 64 --steps 4000

python -m scripts.train \
  --config configs/research_small.yaml \
  --data data/synthetic.jsonl
```

Multi-GPU:

```bash
torchrun --standalone --nproc_per_node=4 \
  -m scripts.train \
  --config configs/research_small.yaml \
  --data data/synthetic.jsonl
```

## What is deliberately not included

The remaining production half depends on firm-specific data and infrastructure:

- direct exchange/vendor ingestion
- point-in-time security master and corporate actions
- production feature store
- real market calendar/session handling
- Ray/Kubernetes orchestration
- object-store checkpoint sharding
- expert-parallel all-to-all kernels
- custom CUDA kernels
- inference serving
- portfolio/risk optimization
- market impact and transaction costs
- execution
- production PnL attribution and alerting

## Architecture

```text
market events
    |
point-in-time normalizer
    |
feature quantizer
    |
token + asset + venue + channel + time embeddings
    |
causal Transformer
  GQA + RoPE
  top-2 MoE
    |
 +--+----------------------+
 |                         |
K future-token heads   alpha heads
t+1 ... t+K           returns / vol
```

The code is intentionally structured so a technical reviewer can challenge the important decisions: leakage, tokenization, multi-horizon objectives, MoE routing, rank-IC evaluation, and distributed scaling.
