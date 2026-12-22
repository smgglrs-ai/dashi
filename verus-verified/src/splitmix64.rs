//! Verus-verified SplitMix64 + doc sharding -- unbounded proofs
//!
//! Mirrors dashi-data/src/lib.rs: the generator (`next_u64` = golden-gamma
//! add + mix), `doc_rank` (hash % world), and the shard partition. Proves
//! for ALL inputs:
//! - `next_u64` is total and deterministic (the output is a pure function
//!   of the prior state; the state transition is a single wrapping add)
//! - `doc_rank` returns a value < world for every world >= 1, and the
//!   world == 1 degenerate case yields rank 0
//! - every doc has exactly ONE owning rank (the partition property):
//!   membership in rank r's shard implies doc_rank(d) == r, and
//!   doc_rank(d) < world always -- so the shards partition the corpus
//! - STRETCH, CLOSED: `mix` is a BIJECTION on u64 -- each stage
//!   (xor-right-shift, multiply-by-odd) is inverted explicitly; the
//!   composed inverse round-trips in both directions.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

pub const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
pub const MUL1_INV: u64 = 0x96DE_1B17_3F11_9089;
pub const MUL2: u64 = 0x94D0_49BB_1331_11EB;
pub const MUL2_INV: u64 = 0x3196_42B2_D24D_8EC3;

#[derive(PartialEq, Eq)]
pub struct SplitMix64 {
    pub state: u64,
}

// The mix stages, mirroring the private `mix` free function exactly.
pub open spec fn xs30(z: u64) -> u64 {
    z ^ (z >> 30u64)
}

pub open spec fn xs27(z: u64) -> u64 {
    z ^ (z >> 27u64)
}

pub open spec fn xs31(z: u64) -> u64 {
    z ^ (z >> 31u64)
}

pub open spec fn mul_c1(z: u64) -> u64 {
    z.wrapping_mul(MUL1)
}

pub open spec fn mul_c2(z: u64) -> u64 {
    z.wrapping_mul(MUL2)
}

pub open spec fn mix(z: u64) -> u64 {
    xs31(mul_c2(xs27(mul_c1(xs30(z)))))
}

// The explicit inverse of each stage (xor-shift inverses are the finite
// geometric x ^ x>>s ^ x>>2s...; multiply inverses are the modular
// inverses of the odd constants, precomputed).
pub open spec fn xs30_inv(y: u64) -> u64 {
    y ^ (y >> 30u64) ^ (y >> 60u64)
}

pub open spec fn xs27_inv(y: u64) -> u64 {
    y ^ (y >> 27u64) ^ (y >> 54u64)
}

pub open spec fn xs31_inv(y: u64) -> u64 {
    y ^ (y >> 31u64) ^ (y >> 62u64)
}

pub open spec fn mix_inv(y: u64) -> u64 {
    xs30_inv(mul_c1_inv(xs27_inv(mul_c2_inv(xs31_inv(y)))))
}

pub open spec fn mul_c1_inv(y: u64) -> u64 {
    y.wrapping_mul(MUL1_INV)
}

pub open spec fn mul_c2_inv(y: u64) -> u64 {
    y.wrapping_mul(MUL2_INV)
}

// `next_u64` as a pure function of the prior state.
pub open spec fn next_u64_spec(state: u64) -> u64 {
    mix(state.wrapping_add(GOLDEN_GAMMA))
}

// `doc_rank` (world modeled as u64; the source casts u32 -> u64 before
// the modulo -- the cast is total, so the u64 model is faithful). The
// spec is TOTAL: the world == 0 arm is unreachable (every proof fn
// carries the source's `world >= 1` assert as a precondition).
pub open spec fn doc_rank_spec(doc_id: u64, seed: u64, world: u64) -> u64 {
    if world >= 1 {
        (mix(doc_id ^ mix(seed))) % world
    } else {
        0
    }
}

// ============================================================================
// Generator totality + determinism
// ============================================================================

proof fn next_u64_total_and_deterministic(state: u64)
    ensures ({
        let s2 = state.wrapping_add(GOLDEN_GAMMA);
        let out = next_u64_spec(state);
        let out2 = next_u64_spec(state);
        &&& out == out2
        &&& s2 == state.wrapping_add(GOLDEN_GAMMA)
        &&& out == mix(s2)
    }),
{
}

proof fn next_u64_advances_state(state: u64)
    ensures ({
        let next = SplitMix64 { state: state.wrapping_add(GOLDEN_GAMMA) };
        next.state == state.wrapping_add(GOLDEN_GAMMA)
    }),
{
}

// ============================================================================
// doc_rank: bound, degenerate case, determinism
// ============================================================================

proof fn doc_rank_lt_world(doc_id: u64, seed: u64, world: u64)
    requires world >= 1,
    ensures doc_rank_spec(doc_id, seed, world) < world,
{
}

proof fn doc_rank_world_one_is_zero(doc_id: u64, seed: u64)
    ensures doc_rank_spec(doc_id, seed, 1) == 0,
{
}

proof fn doc_rank_deterministic(doc_id: u64, seed: u64, world: u64)
    requires world >= 1,
    ensures ({
        let a = doc_rank_spec(doc_id, seed, world);
        let b = doc_rank_spec(doc_id, seed, world);
        a == b
    }),
{
}

// ============================================================================
// The shard partition: every doc has exactly one owning rank
// ============================================================================

// Membership in rank's shard, as the recursive scan the filter performs:
// position i owns d iff docs[i] == d and doc_rank(docs[i]) == rank.
pub open spec fn mem_at(docs: Seq<u64>, d: u64, seed: u64, world: u64, rank: u64, i: nat) -> bool
    decreases docs.len() - i,
{
    if i >= docs.len() {
        false
    } else {
        (docs[i as int] == d && doc_rank_spec(docs[i as int], seed, world) == rank)
            || mem_at(docs, d, seed, world, rank, (i + 1) as nat)
    }
}

pub open spec fn shard_member(docs: Seq<u64>, d: u64, seed: u64, world: u64, rank: u64) -> bool {
    mem_at(docs, d, seed, world, rank, 0)
}

// The scan agrees with "d occurs in docs AND doc_rank(d) == rank".
proof fn mem_at_agrees(docs: Seq<u64>, d: u64, seed: u64, world: u64, rank: u64, i: nat)
    requires
        world >= 1,
        i <= docs.len(),
    ensures mem_at(docs, d, seed, world, rank, i)
        <==> (exists |k: int| i <= k < docs.len() && docs[k] == d
              && doc_rank_spec(d, seed, world) == rank),
    decreases docs.len() - i,
{
    if i >= docs.len() {
    } else {
        mem_at_agrees(docs, d, seed, world, rank, (i + 1) as nat);
    }
}

// THE PARTITION PROPERTY: a doc that is a member of rank r's shard has
// doc_rank(d) == r, and its rank is < world -- so among 0..world exactly
// one shard owns it (the rank function is total, so its own value always
// claims it: uniqueness is the statement below plus doc_rank_lt_world).
proof fn shard_membership_pins_the_rank(
    docs: Seq<u64>,
    d: u64,
    seed: u64,
    world: u64,
    rank: u64,
)
    requires
        world >= 1,
        rank < world,
        shard_member(docs, d, seed, world, rank),
    ensures
        doc_rank_spec(d, seed, world) == rank,
        doc_rank_spec(d, seed, world) < world,
{
    mem_at_agrees(docs, d, seed, world, rank, 0);
}

// The shard a doc's own rank claims it (existence of the owner side).
proof fn own_rank_shard_contains(
    docs: Seq<u64>,
    d: u64,
    seed: u64,
    world: u64,
    i: nat,
)
    requires
        world >= 1,
        i < docs.len(),
        docs[i as int] == d,
    ensures shard_member(docs, d, seed, world, doc_rank_spec(d, seed, world)),
{
    mem_at_agrees(docs, d, seed, world, doc_rank_spec(d, seed, world), 0);
}

// The shard filter never invents docs: the shard is a subsequence-length
// of the corpus (the recursive build mirrors shard_doc_ids's filter).
// The spec is TOTAL; the world == 0 / rank >= world arms are unreachable
// (proof callers carry the source's asserts as preconditions).
pub open spec fn shard(docs: Seq<u64>, seed: u64, world: u64, rank: u64) -> Seq<u64>
    decreases docs.len(),
{
    if docs.len() == 0 || world == 0 || rank >= world {
        Seq::empty()
    } else {
        let rest = shard(docs.subrange(1, docs.len() as int), seed, world, rank);
        if doc_rank_spec(docs[0], seed, world) == rank {
            Seq::empty().push(docs[0]).add(rest)
        } else {
            rest
        }
    }
}

proof fn shard_len_le_corpus(docs: Seq<u64>, seed: u64, world: u64, rank: u64)
    requires
        world >= 1,
        rank < world,
    ensures shard(docs, seed, world, rank).len() <= docs.len(),
    decreases docs.len(),
{
    if docs.len() == 0 {
    } else {
        shard_len_le_corpus(docs.subrange(1, docs.len() as int), seed, world, rank);
    }
}

// ============================================================================
// STRETCH: mix is a bijection on u64
// ============================================================================

proof fn xs30_roundtrip(z: u64)
    ensures xs30_inv(xs30(z)) == z,
{
    assert(xs30(z) ^ (xs30(z) >> 30u64) ^ (xs30(z) >> 60u64) == z) by (bit_vector);
}

proof fn xs27_roundtrip(z: u64)
    ensures xs27_inv(xs27(z)) == z,
{
    assert(xs27(z) ^ (xs27(z) >> 27u64) ^ (xs27(z) >> 54u64) == z) by (bit_vector);
}

proof fn xs31_roundtrip(z: u64)
    ensures xs31_inv(xs31(z)) == z,
{
    assert(xs31(z) ^ (xs31(z) >> 31u64) ^ (xs31(z) >> 62u64) == z) by (bit_vector);
}

proof fn mul_c1_roundtrip(u: u64)
    ensures mul_c1_inv(mul_c1(u)) == u,
{
    assert(u.wrapping_mul(MUL1).wrapping_mul(MUL1_INV) == u) by (bit_vector);
}

proof fn mul_c2_roundtrip(u: u64)
    ensures mul_c2_inv(mul_c2(u)) == u,
{
    assert(u.wrapping_mul(MUL2).wrapping_mul(MUL2_INV) == u) by (bit_vector);
}

proof fn xs30_roundtrip_rev(y: u64)
    ensures xs30(xs30_inv(y)) == y,
{
    assert(xs30_inv(y) ^ (xs30_inv(y) >> 30u64) == y) by (bit_vector);
}

proof fn xs27_roundtrip_rev(y: u64)
    ensures xs27(xs27_inv(y)) == y,
{
    assert(xs27_inv(y) ^ (xs27_inv(y) >> 27u64) == y) by (bit_vector);
}

proof fn xs31_roundtrip_rev(y: u64)
    ensures xs31(xs31_inv(y)) == y,
{
    assert(xs31_inv(y) ^ (xs31_inv(y) >> 31u64) == y) by (bit_vector);
}

proof fn mul_c1_roundtrip_rev(y: u64)
    ensures mul_c1(mul_c1_inv(y)) == y,
{
    assert(y.wrapping_mul(MUL1_INV).wrapping_mul(MUL1) == y) by (bit_vector);
}

proof fn mul_c2_roundtrip_rev(y: u64)
    ensures mul_c2(mul_c2_inv(y)) == y,
{
    assert(y.wrapping_mul(MUL2_INV).wrapping_mul(MUL2) == y) by (bit_vector);
}

proof fn mix_roundtrip(z: u64)
    ensures mix_inv(mix(z)) == z,
{
    let a = mul_c1(xs30(z));
    let b = mul_c2(xs27(a));
    xs31_roundtrip(b);
    mul_c2_roundtrip(xs27(a));
    xs27_roundtrip(a);
    mul_c1_roundtrip(xs30(z));
    xs30_roundtrip(z);
}

proof fn mix_roundtrip_reverse(y: u64)
    ensures mix(mix_inv(y)) == y,
{
    let c = xs31_inv(y);
    let d = mul_c2_inv(c);
    let e = xs27_inv(d);
    let f = mul_c1_inv(e);
    let g = xs30_inv(f);
    xs30_roundtrip_rev(f);
    mul_c1_roundtrip_rev(e);
    xs27_roundtrip_rev(d);
    mul_c2_roundtrip_rev(c);
    xs31_roundtrip_rev(y);
    let a = mul_c1(xs30(g));
    let b = mul_c2(xs27(a));
}

proof fn mix_injective(a: u64, b: u64)
    requires mix(a) == mix(b),
    ensures a == b,
{
    mix_roundtrip(a);
    mix_roundtrip(b);
}

proof fn mix_surjective(y: u64)
    ensures ({
        let x = mix_inv(y);
        mix(x) == y
    }),
{
    mix_roundtrip_reverse(y);
}

fn main() {}

} // verus!
