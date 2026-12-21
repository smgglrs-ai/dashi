+++
title = "The dashi curriculum"
description = "Foundations, optimization, distribution, verification, and the science loop — from the chain rule to a reproducible training run."
sort_by = "weight"
weight = 0
template = "docs/section.html"

[extra]
toc = false
+++

The teaching track for dashi, mirroring tempura's inference curriculum on the
training side. Each section is theory connected to the Rust source that
implements it and the gates that verify it.

- **Getting started** — the workspace, the layout, what runs where (and the
  rules of the road for the GB10 cluster).
- **Foundations** — the math a trainer stands on: shapes, adjoints,
  hand-written backprop, and why floating-point reduction order is a spec.
- **Optimization** — SGD to AdamW, and what determinism demands of an
  optimizer.
- **Distributed** — data parallelism, the ring allreduce, and why the
  reduction order is the schedule.
- **Verification** — Kani, finite differences, proptest, TLA+: what each
  tool proves about a trainer.
- **Science** — the research program the rig exists for: reproducible model
  formation, the fossil record, and the dashi-trains-tempura-inspects loop.
