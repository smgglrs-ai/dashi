+++
title = "Verus proofs"
description = "Unbounded deductive proofs for the deterministic core — the integer tier, the mix bijection, the backward-pass shape algebra, and the drift contract."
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
Six modules, **139 proof obligations, all verified** — round 1's four
modules (76 obligations) plus round 2's two (63):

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
and the name-lookup *string content* (the index arithmetic is now
modeled — see `view_by_name.rs` below; what stays abstract is the
name↔key correspondence itself). Both are visible in the drift
contract below.

## Round 2 — the backward-pass shape algebra

Round 1's recorded gap — "the shape algebra of the backward passes is
still Kani-only" — closed in `backward_shapes.rs` (50 obligations).
Kani proves the kernels panic-free at *fixed shapes* (M=3, K=4, N=2…);
Verus proves the **extent and index arithmetic for every shape at
once**, and adds three facts Kani's no-panic harnesses cannot even
state:

- **Bounds**: every index expression the forward *and* backward loops
  compute lands inside its buffer, for all m,k,n,t,d,vocab ≥ 1 —
  matmul's `d_out[i*n+j]`/`b[l*n+j]`/`d_a[i*k+l]`/`d_b[l*n+j]`,
  linear's reduction reads, embedding's scatter
  `ids[t]*d + e < vocab*d` (given `ids[t] < vocab` — the u32→usize
  cast subtlety is modeled honestly), rmsnorm/softmax/glu's
  elementwise accesses, and attention's strided-core algebra.
- **Coverage**: every element of each adjoint extent is *written* —
  the row-major map `(i,l) ↦ i*k+l` is **surjective** onto `[0, m*k)`
  (witnesses `i = idx/k`, `l = idx%k` via vstd's div/mod lemmas).
- **Injectivity**: distinct `(i,l)` pairs write distinct elements —
  no cell is accumulated twice. Together with coverage: **the write
  set is exactly the extent**, i.e. the adjoint extents are
  *determined* by the forward shapes (`d_a` takes `a`'s `[m,k]`,
  `d_b` takes `b`'s `[k,n]`, `d_x` the input width, `d_table`
  `vocab*d`, `dq/dk/dv` the `[t,d]` they overwrite).

The attention section is the meaty one: the source's generic **strided
core** (`row_stride`, `offset` — the `[t][n_heads][hd]` multi-head
layout) gets an `attention_extent` spec modeling the source's
`assert_extent` helper, and one row-bound lemma
(`i*row_stride + offset + e` stays inside the extent for `i < t`,
`e < d`) powers *every* access in the forward and backward cores: the
causal score dots at rows `j ≤ i < t`, the `probs/dp/ds` row slots
(exactly `t` needed — the causal `j ≤ i` keeps `j < t`), the dQ/dK/dV
scatter-accumulations. Two composition theorems pin the layout: the
single-head instantiation (`row_stride = d, offset = 0` ⇒ extent
*is* `t*d`, the source's `assert_eq!`) and the multi-head fit (every
head `h < n_heads`'s extent fits the flat `t·n_heads·hd` buffer, and
heads partition each row into disjoint slices).

One engineering note that cost a probe round: variable×variable
inequalities (`i*k + l < m*k`) do **not** close under Verus's default
arithmetic — each gets an explicit `by (nonlinear_arith)` assert
(real-valid for monotone products) or a vstd
`mul`/`div_mod` lemma chain; multiplication commutativity itself must
be supplied to lemmas whose precondition spells `b*c` when the goal
says `c*b`. These lessons are documented in the module header for the
next round.

## Round 2 — `view_by_name.rs`

The second recorded gap — "string-indexed lookup is Kani-only" —
closed for the part that is *index arithmetic* (13 obligations).
Names are modeled as ghost keys (`nat` per manifest entry), and the
theorems are about the scan `position()` performs, for **every**
manifest (Kani's mirror is a fixed 3-entry manifest):

- present key ⇒ `index_of` returns an **in-bounds** index whose entry
  carries that key, and it is the **first** match (`position()`
  semantics);
- under `keys_distinct` (the model of `from_specs`'s duplicate-name
  assert) the returned index is the **unique** match — the name→slot
  correspondence is injective;
- absent key ⇒ exactly −1 (the source's panic arm is never a stale
  index);
- the composition `view(name)` = `view_at(index_of(name))` is in
  bounds on every well-formed store, yields exactly the entry's
  length, and addresses the *same bytes* as the index path;
  `offset_of` lands strictly inside the flat vector (from_specs's
  `len > 0` assert is what keeps a full-vector entry's head in
  bounds).

**The honest gap**: *string content* reasoning — "these two names are
equal iff their keys are" — is the abstraction boundary and stays
outside the proof (Verus string reasoning is not integer-tier). The
from_specs guarantees (distinct names, non-empty entries) enter as
documented preconditions; their enforcement remains Kani-tested
(`duplicate_names_panic`, `view_by_name_never_oob`).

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

Round 2 widened the contract to the kernels: the `Linear` layer's
integer shape fields (`m`, `k`) are checked against the model's
re-declaration, and `NamedStore` (the `view_by_name` face of
`ParamStore`) pairs with the source struct by its structural fields
(`data`, `manifest`). The check is two-directional and demonstrated:
an injected model field *and* an injected source integer field each
fail the run with exit 1 before verification starts.

Function-name drift is checked the same way: every load-bearing source
function (`next_u64`, `doc_rank`, `window_start`, `batch_at`, `well_formed`,
`step`, `from_specs`, `view_at`, …) must have a counterpart in the model
file, or the run fails before verification starts. Round 2 adds every
modeled kernel (`matmul_f32`, `matmul_backward_f32`, `linear_forward`,
`linear_backward`, `embedding_forward`, `embedding_backward`,
`rmsnorm_forward_f32`, `rmsnorm_backward_f32`, `softmax_ce_forward`,
`softmax_ce_backward`, `silu_glu_forward`, `silu_glu_backward`,
`attention_head_forward`…`attention_core_backward`, `causal_row_probs`,
`assert_extent`) plus the lookup path (`index_of`, `view_by_name`,
`offset_of`, `keys_distinct`) — proof functions are *named after* their
source functions, so a renamed kernel breaks the run until the model
follows. The Kani-harness INFO scan now covers `dashi-kernels` too: a
new `#[kani::proof]` without a named Verus/Kani-mirror mention is
reported (informational — float-tier harnesses stay proptest-gated).

## Running it

```sh
./scripts/run-verus.sh            # drift check + all modules
VERUS_UNCAPPED=1 ./scripts/run-verus.sh   # fishtank / big machines
```

Unlike Kani, **Verus is allowed on the laptop** (the cbmc ban doesn't
apply) — but the box has an OOM history, so each module verifies under a
cap: `systemd-run --user -p MemoryMax=16G -p MemorySwapMax=0` with a
10-minute timeout, wrapped by the script automatically. The whole suite
runs in ~9 seconds at well under a gigabyte — the cap is guardrail, not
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
| Backward extents, index bounds, coverage/injectivity, attention strided-core algebra | Verus | `verus-verified/src/backward_shapes.rs` |
| Name-lookup scan bounds, first-match, uniqueness | Verus | `verus-verified/src/view_by_name.rs` |
| Index arithmetic at fixed shapes (NaN/panic edges) | Kani | `#[cfg(kani)] mod kani_proofs` |
| Float update math, gradient correctness | proptest | the [gradient gates](../gradient-gates/) |
| DP step protocol (conservation, liveness) | TLA+ | `tla/DpStep.tla` |

Round 1's honest gaps are closed; what remains honestly outside this
crate: **string content** reasoning (names are ghost keys — the
name↔key correspondence is the documented abstraction boundary,
Kani-tested where it bites), the **float values** of every kernel
(finite-difference proptest gates), and **multi-head bit-consistency**
(the strided-core layout theorem proves extents fit; the *bit-equality*
of strided vs gathered execution is proptest-pinned
(`multi_head_matches_per_head_bits`)).
