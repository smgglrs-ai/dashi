+++
title = "Getting started"
description = "The dashi workspace, its layout, and the rules of the road."
sort_by = "weight"
weight = 10
template = "docs/section.html"

[extra]
toc = false
+++

dashi is a five-crate Cargo workspace. Since org #7 the ring collective
rides a git dep (`smgglrs-ai/collectives`, tag `v0.2.0`) — no sibling
checkout is needed for the battery. A tempura checkout next to this repo
remains optional, needed only by dashi-exp's opt-in `serve-oracle`
feature (it path-deps tempura-engine):

```text
~/Code/github.com/smgglrs-ai/
    tempura/     # optional: only dashi-exp --features serve-oracle needs it
    dashi/       # this repo
```

## Build and test

```sh
cargo test
```

That runs the full suite: unit tests, finite-difference proptests, and the
in-process ring gates (no NIXL install needed — the `MemWorld` transport
exercises the real driver over threads and channels).

## The crates

| Crate | Role |
|---|---|
| `dashi-kernel-api` | Traits only, zero impls: `Optimizer`, `GradientCombine`, `TrainableLayer`, `Verified*` contracts |
| `dashi-kernels` | f32 reference kernels, forward + hand-written backward, fixed loop order |
| `dashi-opt` | AdamW and schedules — bit-deterministic by construction |
| `dashi-data` | SplitMix64, seeded order-stable sharding — every data decision a pure function |
| `dashi-train` | `dp_step`: combine gradients across ranks, then apply the optimizer |

## Rules of the road

These are standing user directives, not suggestions:

- **Kani never runs on the laptop.** Local verification is `cargo test` +
  proptest only. Kani runs on fishtank or the GB10s, always under
  `systemd-run --user -p MemoryMax=32G -p MemorySwapMax=0` with a timeout.
- **The GB10s have no GitHub access** — sync via git bundles over ssh.
- **Commits run the pre-commit gate** — `git config core.hooksPath
  .githooks` once per clone (fmt under the `rust-toolchain.toml` pin +
  actionlint + the zola build for docs changes); `--no-verify` is
  forbidden for agent commits.
- **Never stage multi-GB files in `/tmp`** (tmpfs is RAM; it OOMs hosts).
- **Never run multiple instances; check available memory first.**

Read `docs/status/current.md` before planning work — it lists verified state
and open items, and things listed there as open are not done.
