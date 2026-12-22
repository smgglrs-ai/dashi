+++
title = "Verus proofs"
description = "Unbounded deductive proofs for the deterministic core — the integer tier, the mix bijection, and the drift contract."
weight = 30
template = "docs/page.html"

[extra]
toc = true
math = true
+++

Kani proves safety for the instances it can enumerate; it cannot prove a
property for *every* input. Verus closes that gap the way tempura does:
a standalone `verus-verified/` crate re-declares the deterministic core
inside `verus!{}` blocks with pre/post-conditions, and the SMT solver
proves each obligation deductively — for **all** inputs, not bounded
ones.

dashi is a natural fit: the entire value proposition is that data order,
sharding, and optimizer state are pure functions of recorded parameters.
Those properties are integer and bit arithmetic — exactly the class
tempura's tiering assigns to Verus — while the float tier (bit-determinism
of the update math, gradient correctness) stays with
[proptest](../gradient-gates/) and the [Kani](../kani-harnesses/) harnesses.

## What is proven, for all inputs

The crate lives at `verus-verified/` (standalone — its own
`rust-toolchain.toml`, not a workspace member, exactly like tempura's).
Four modules, **76 proof obligations, all verified**:

### `splitmix64.rs` — the RNG and the shard partition

The generator everything seeds from, `dashi-data/src/lib.rs`:

- **Totality and determinism**: `next_u64` is a pure function of the
  prior state — the output is `mix(state + 0x9E3779B97F4A7C15)`, and the
  state transition is that single wrapping add. Same state in, same bits
  out, on every host: the spec *is* the implementation.
- **`doc_rank` bound**: `(mix(doc ^ mix(seed)) % world) < world` for
  every `world ≥ 1` — the modulo bound, stated for all u64 doc ids and
  seeds. The world == 1 degenerate case yields rank 0.
- **The partition property**: membership in rank *r*'s shard implies
  `doc_rank(d) == r`, and every doc's rank is `< world` — so among the
  `world` shards, **exactly one** owns each document. The hash-based
  assignment is a partition by construction, now machine-checked.
- **The stretch goal, closed: `mix` is a bijection on u64.** Each stage
  — xor-right-shift, multiply-by-odd-constant — is inverted explicitly:
  the xor-shift inverses are the finite geometric series
  `y ^ (y≫s) ^ (y≫2s)`, proven by bit-vector solving; the multiply
  inverses are the precomputed modular inverses of the odd constants
  (`MUL1⁻¹ = 0x96DE1B173F119089`, `MUL2⁻¹ = 0x319642B2D24D8EC3`), with
  `c⁻¹·(c·x) ≡ x (mod 2⁶⁴)` closing under `nonlinear_arith`. The
  composed inverse round-trips `mix` in **both directions**, giving
  injectivity and surjectivity as corollaries. Why it matters: rank
  assignment can never collide-collapse — distinct doc-map inputs stay
  distinct.

### `batcher.rs` — the epoch wrap

The batcher's only OOB surface is the window slice
`flat[start..start+seq_len+1]` under the modular wrap
`window_start(i) = ((i % m) · (stride % m)) % m`:

- **`window_start(i) < m` for every u64 call index** — Kani checks
  i < 32; Verus removes the bound entirely. The modular arithmetic can
  never escape the corpus, no matter how many epochs the run replays.
- **The `wrapping_mul` provably never wraps**: given the corpus bound
  (≤ 2³² tokens), each residue is ≤ 2³²−1, so the product is < 2⁶⁴ —
  the Rust expression equals the mathematical modular expression. This
  is the classic wrap-correctness proof, done over the *exact* Rust
  expression, with the 2³² precondition stated in the invariant (the
  source's own documented bound).
- **Slice bounds + alignment**: `start + seq_len + 1 ≤ corpus_len` for
  every index, the input/target views have length `seq_len`, and the
  advertised alignment `targets[t] == input[t+1]` holds structurally.
- **Periodicity**: `window_start(i + m) == window_start(i)` — the epoch
  wrap is a true period (the proof needs the fundamental
  division/modulo identity, supplied by vstd's arithmetic lemmas).

### `adamw.rs` — the optimizer state machine

- **`well_formed` is preserved across `step`**: `m.len() == v.len() ==
  param_count` before implies the same after — by induction over the
  element loop, for **every** param_count, not a fixed 4.
- **`step_count` strictly increases by exactly 1** per accepted step,
  and composes: *n* steps advance it by exactly *n*.
- **Every loop access is in bounds** for every param_count: the loop
  bound is pinned to `m.len() == v.len() == grads.len()` by the shape
  preconditions.
- **A shape mismatch leaves the state bit-identical** — the source
  returns `Err` before touching `m`, `v`, or `step_count`.
- The float update itself is **opaque** (`arbitrary()` element writes):
  its properties — bit-determinism across runs, the bias-correction
  math — are the proptest tier's. Only integer/structural facts live
  here, and those are value-independent by construction. (One honest
  note: the source's `step_count += 1` panics at `u64::MAX` in debug
  builds; the proofs carry `step_count < MAX` as a precondition — 2⁶⁴
  steps is not a reachable training regime.)

### `param_store.rs` — the flat manifest

- **`from_specs` builds a manifest where every entry satisfies
  `offset + len ≤ total`** — the induction over the spec list, with the
  running-sum invariant the source's `offset = data.len()` accumulates.
- **The manifest length equals the spec count**, the flat vector's
  length is the sum of the spec lens, and the **last entry ends exactly
  at `data.len()`** — no dead tail.
- **Contiguity**: entry *k+1* starts exactly where entry *k* ends, for
  every spec list — the source test's
  `manifest_is_contiguous_and_ordered` property, promoted from a test
  to a theorem.
- **`view_at`/`view_mut_at` slicing is in bounds for every manifest
  index**, and on a `from_specs`-built store each view's length equals
  the spec's element count.

Two abstractions are documented rather than modeled: the manifest
`shape` (its product *is* the modeled `len`; no bounds proof reads it)
and the name-lookup path (string-indexed — Kani-only). Both are visible
in the drift contract below.

## The drift contract

Proofs about a re-declared model rot when the source evolves. tempura's
answer is drift detection in `scripts/run-verus.sh`, and dashi inherits
it: before any verification runs, the script extracts struct fields and
function names from both sides and **fails on any drift**.

The tier rule makes the field check two-directional:

- a field the Verus model **has** that the source lacks → drift (the
  model wandered off);
- a source **integer** field the model lacks → drift (an un-modeled
  structural field appeared).

Float, string, and reference fields are exempt by design — they are the
proptest/string tiers — and the exemptions that are *abstractions*
rather than tier splits are an explicit, review-visible allowlist in the
script (`ParamEntry::shape` today). Editing the allowlist is a deliberate
act; it cannot rot silently. The check fires on demand: inject a bogus
field into the model and the script exits 1 naming the struct.

Function-name drift is checked the same way: every load-bearing source
function (`next_u64`, `doc_rank`, `window_start`, `batch_at`, `well_formed`,
`step`, `from_specs`, `view_at`, …) must have a counterpart in the model
file, or the run fails before verification starts.

## Running it

```sh
./scripts/run-verus.sh            # drift check + all modules
VERUS_UNCAPPED=1 ./scripts/run-verus.sh   # fishtank / big machines
```

Unlike Kani, **Verus is allowed on the laptop** (the cbmc ban doesn't
apply) — but the box has an OOM history, so each module verifies under a
cap: `systemd-run --user -p MemoryMax=16G -p MemorySwapMax=0` with a
10-minute timeout, wrapped by the script automatically. The whole suite
runs in ~3 seconds at well under a gigabyte — the cap is guardrail, not
load-bearing. The Verus binary lives at
`~/.local/verus/verus-x86-linux/verus` (0.2026.07.12, toolchain 1.96.0,
matching tempura's).

## Where the tier boundary sits

The rule, copied from tempura: **if it's integer or bit arithmetic, it
gets an unbounded proof; if it's float, it goes to proptest; if it's a
state machine, it goes to TLA+.** dashi's mapping today:

| Property | Tool | Where |
|---|---|---|
| RNG totality, rank bound, shard partition, mix bijection | Verus | `verus-verified/src/splitmix64.rs` |
| Epoch-wrap modular arithmetic, slice bounds | Verus | `verus-verified/src/batcher.rs` |
| Optimizer shape invariants, step monotonicity | Verus | `verus-verified/src/adamw.rs` |
| Manifest bounds, contiguity, view slicing | Verus | `verus-verified/src/param_store.rs` |
| Index arithmetic at fixed shapes | Kani | `#[cfg(kani)] mod kani_proofs` |
| Float update math, gradient correctness | proptest | the [gradient gates](../gradient-gates/) |
| DP step protocol (conservation, liveness) | TLA+ | `tla/DpStep.tla` |

One gap is recorded honestly: the *shape algebra of the backward passes*
(matmul adjoint extents, the attention backward's index maps) is still
Kani-only — those proofs are queued as the next Verus round, mirroring
tempura's `matmul.rs`/`attention.rs` modules.
