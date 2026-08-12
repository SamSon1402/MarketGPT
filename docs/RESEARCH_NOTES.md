# Research Notes

## Tokenization is part of the hypothesis

Quantization can make a common cross-asset vocabulary possible, but it can also destroy economically meaningful magnitude information.

Compare at least:

1. train-period global quantiles
2. rolling point-in-time quantiles
3. asset-conditional quantiles
4. learned vector quantization
5. continuous-only baseline

Never fit token boundaries using validation or future data.

## Multi-token prediction

The implemented model predicts several future return tokens from a single context representation. A fuller study should compare:

- next-token only
- independent K-horizon heads
- sequential K-token decoder
- future latent-state prediction
- multi-token plus continuous alpha regression

The critical question is whether better token likelihood produces better out-of-sample alpha. It may not.

## Correct IC evaluation

Batch-level correlation is only a training convenience. Research evaluation should calculate cross-sectional rank IC separately at each timestamp:

```text
for timestamp in evaluation_period:
    rank assets by predicted forward return
    rank assets by realized forward return
    compute Spearman correlation

aggregate IC through time
```

Report mean IC, IC volatility, IC information ratio, hit rate, turnover, and stability by regime and asset family.

## MoE diagnostics

Monitor:

- expert routing fraction
- router entropy
- expert capacity overflow
- specialization by asset family / volatility regime
- expert gradient norms
- all-to-all communication time

The current Python expert dispatch is readable, not optimal. A scaled implementation should use grouped dispatch and expert parallelism.

## GPU scaling order

1. establish single-GPU correctness
2. BF16 + SDPA profiling
3. `torch.compile`
4. FSDP full-shard
5. activation checkpointing
6. expert/tensor parallelism
7. custom CUDA kernels only when profiler evidence justifies them

## Leakage checklist

Before trusting any alpha result:

- token bins are point-in-time
- corporate actions are point-in-time
- universe membership is point-in-time
- delisted instruments remain historically present
- normalization uses only available history
- target windows do not cross train/validation boundary
- market timestamps are aligned causally
- macro revisions use vintage data
