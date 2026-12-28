# dashi

A proven-Rust, deterministic training rig for interpretability research.

**dashi trains, [tempura](https://github.com/smgglrs-ai/tempura) inspects.**
The pair closes a loop no one has end-to-end: a trainer whose every step is
bit-reproducible feeding an inference engine whose every forward is
bit-replayable — so a finding about a trained artifact is a fact about the
artifact, not about the run.

- **Determinism first** — same seed + world size + sharding = bit-identical
  runs, replayable and diffable.
- **No autograd** — hand-written backward passes with fixed reduction
  orders, each gated against finite differences.
- **Order-faithful collectives** — data-parallel gradient sync over the
  org's [tp-ring](https://github.com/smgglrs-ai/collectives) crate (git dep,
  extracted from tempura in org #7): the reduction order is the
  schedule, bit-exact against an order-faithful reference, independent of
  message timing.
- **Verification-first** — Kani harnesses, Verus modules, TLA+ protocol
  models, and proptest gradient gates, mirroring tempura's architecture.

Status: the first end-to-end model is gated — kernel contracts, matmul/
RMSNorm/attention/linear/embedding/SiLU-GLU/softmax-CE forward+backward,
AdamW, seeded sharding, the in-process DP step bit-exact against the ring
spec, and `dashi-model`'s tiny LM trained end-to-end (smoke, bit-determinism
at every step, and an end-to-end finite-difference wiring check). See
`docs/status/current.md`.

Apache-2.0.
