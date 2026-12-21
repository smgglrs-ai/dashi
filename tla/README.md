# tla/ — TLC models of dashi's protocols

## Queued: DpStep.tla

The data-parallel training step as a state machine, modeled after
tempura's `KvTransfer.tla`:

- State: per-rank local gradient buffers, the ring collective in flight,
  the combined-gradient state, the optimizer's applied-count.
- Invariants:
  - **Conservation**: every local gradient batch is combined exactly once
    per step; every rank applies exactly one optimizer update per step.
  - **No double-apply**: an optimizer update never runs on a partially
    combined buffer (the combine barrier is a precondition of `apply`).
  - **Agreement**: all ranks' post-step parameters are equal (the
    determinism contract, abstracted to equality).
- Liveness (under weak fairness on send/deliver/apply): every step
  completes — no rank stalls forever waiting for a collective that never
  finishes.

Write it when the multi-step DP loop exists in dashi-train; single-step
dp_step is already gated bit-exact in-process.
