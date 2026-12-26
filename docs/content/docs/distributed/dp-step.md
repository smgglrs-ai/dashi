+++
title = "The DP step"
description = "combine → optimize: the smallest unit of distributed training, and the contract every rank signs."
weight = 10
template = "docs/page.html"

[extra]
toc = true
math = true
+++

Data-parallel training is deliberately the easy case of distribution: every
rank holds the *full* model (trivial at the 10⁶–10⁸ parameter scale dashi
targets), processes its own data shard, and the only cross-rank object is
the gradient. One step is:

$$\text{local forward/backward} \;\rightarrow\; \underbrace{\textstyle\sum_{r=0}^{N-1} \nabla_r}_{\text{the collective}} \;\rightarrow\; \text{optimizer step}$$

In code ([`dashi-train/src/lib.rs`](https://github.com/smgglrs-ai/dashi/blob/main/dashi-train/src/lib.rs)):

```rust
pub fn dp_step(
    params: &mut [f32],
    local_grads: &mut [f32],
    combine: &mut dyn GradientCombine,
    opt: &mut dyn Optimizer,
) -> Result<(), KernelError> {
    combine.combine(local_grads)?;  // every rank holds the same bits now
    opt.step(params, local_grads)
}
```

## The contract

`GradientCombine` is the whole distributed story behind one method:

> after `combine` returns, **every rank's `grads` holds the same
> bit-pattern** — the element-wise sum of all ranks' local gradients in the
> collective's fixed reduction order, independent of message timing.

Given that, the rest follows for free:

- **Agreement**: every rank feeds bit-identical gradients into the same
  deterministic optimizer, so every rank's parameters stay bit-identical —
  forever, not just approximately.
- **Replay**: rerun with the same seeds and shard assignment and the same
  bits come back.

Two implementations exist today. `LocalCombine` (single-node: the local
gradients *are* the global gradients) keeps the single-machine rig on the
same code path as the cluster. `RingCombine` bridges the org's `tp-ring`
driver (git dep, org #7) — see [the ring page](../ring-allreduce/).

## The in-process gate

The cluster contract is gated *without a cluster*: tp-ring's `MemWorld`
runs the real collective driver over threads and channels, so
`cargo test` proves the whole pipeline at worlds 2 and 3:

1. every rank's combined gradients are **bit-equal** to the order-faithful
   reference (`ring_reference`),
2. all ranks' parameters are **bit-identical** after the step,
3. each rank's parameters are bit-equal to a **local mirror run** — an
   AdamW fed the reference gradients directly.

That third gate is the one that catches subtle breakage: if a rank
optimized *pre-combine* gradients, or double-applied, or optimized a
partially-reduced buffer, its parameters would diverge from the mirror.

## Why not shard the model?

Tensor/model parallelism splits layers across ranks, which puts activation
collectives inside every layer — more surface, more orders to pin, and the
determinism story gets harder at exactly the place it is hardest to debug.
dashi's scale target (10M–400M parameters) makes DP the right economics
anyway: the model fits per-rank in a tiny fraction of a GB10's 122 GB
unified memory, and the cluster's value is **parallel experiment arms** —
N nodes running N *independent* deterministic rigs, one hypothesis each —
not one training run made wider.

World size *N* is part of the experiment's identity: changing it changes
the reduction order (hence the rounding), so experiments record their N and
never compare bits across world sizes. Determinism is per-identity, and
that is enough to do science with.
