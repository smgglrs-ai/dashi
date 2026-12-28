+++
title = "The ring allreduce"
description = "The org's tp-ring crate (org #7): the reduction order IS the schedule — cross-rank determinism without consensus."
weight = 20
template = "docs/page.html"

[extra]
toc = true
math = true
+++

The distributed gradient sum has a timing problem: rank 1's bytes arrive
when the network lets them. If the sum's *grouping* depended on arrival
order, the sum's *value* would differ run to run — and
[reduction order is the spec](../../foundations/reduction-order/).

The ring allreduce — inherited verbatim from the org's
[`tp-ring`](https://github.com/smgglrs-ai/collectives) crate (extracted from
tempura in [org #7](https://github.com/smgglrs-ai/org/issues/7)) —
solves this structurally: **the reduction order is the schedule**.
No consensus, no arrival-order dependence; just a fixed chunk rotation.

## The schedule identity

$N$ ranks sit on a logical ring. Each rank's gradient buffer is split into
$N$ chunks. The collective runs $2N - 2$ logical steps, and the load-bearing
identity is one formula: at global step $t$, rank $r$ sends chunk

$$\text{chunk}(r, t) = (r - t) \bmod N$$

- **Reduce-scatter** (steps $0 \dots N-2$): each rank folds the incoming
  chunk into its own buffer, so after $N-1$ steps rank $r$ owns the fully
  reduced chunk $(r+1) \bmod N$ — each rank has contributed exactly one
  add to it.
- **Allgather** (steps $N-1 \dots 2N-3$): the reduced chunks circulate
  around the ring until everyone holds everything.

## Why the sum is timing-independent

Element $e$ of chunk $c$ is summed in a fixed order — left-to-right around
the ring *starting at rank $c$*:

$$x_c[e] + x_{c+1}[e] + \cdots + x_{c+N-1}[e] \qquad (\text{indices mod } N)$$

That order is determined by the chunk index, not by the network. Timing
only decides *when* each term arrives; the driver's data-dependency gating
ensures each rank folds exactly the right arrivals before sending. The
distributed ring is gated **bit-exact** against `ring_reference`, a
simulator that mirrors the same chunk boundaries and per-element add
sequence step by step.

## The honest wrinkle: it is *not* naive summation

The ring's order differs from left-to-right summation over whole buffers —
each chunk starts its rotation at a different rank. Bit-exactness against
the *reference schedule* is the guarantee; matching naive summation is not
claimed and not wanted (the tolerance-class gap is recorded in tp-ring's
docs, not hidden). Two consequences worth internalizing:

- **World size changes the bits.** With $N = 2$, chunk 0 sums starting at
  rank 0; with $N = 3$ the chunk boundaries and starting ranks differ.
  Same inputs, different rounding. Hence the rule: an experiment records
  its world size; bit-comparisons happen only within a world size.
- **Scaling out is still honest.** Comparing a $N=2$ run against a $N=3$
  run uses measured tolerance bands, like any other numerics comparison —
  never bit-equality.

## From transport to trait

tp-ring is generic over a `RingWire` transport. The same driver logic runs
over:

| Wire | Where it runs | What it gates |
|---|---|---|
| `MemWorld` | in-process (threads + channels) | the full driver logic in `cargo test`, no NIXL install |
| NIXL/UCX | the GB10 fabric (200 Gb/s links) | real cross-node RDMA, bit-exact vs the reference |
| pure-Rust uverbs | the GB10s via `/dev/infiniband` | the tempura-proven 11.95 GB/s path, same ABI contract |

dashi's `RingCombine` wraps any `RingWire` as a
[`GradientCombine`](../dp-step/), re-chunking per call under the wire's
capacity — the same bridge pattern tempura uses to implement `AllReduce`
for inference.

## Where the proof obligation sits

The schedule itself (`send_chunk`, chunk ranges, phase boundaries) is pure
topology math — unit-testable and Kani-testable, and already covered by
tp-ring's own gates, inherited unchanged. What dashi adds is the training
side: the DP-step protocol (each gradient batch combined and applied
exactly once per step) is queued as a TLA+ model — conservation, no
double-apply, agreement — following tempura's `KvTransfer.tla` pattern.
