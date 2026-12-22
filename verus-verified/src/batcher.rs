//! Verus-verified corpus batcher -- unbounded proofs over the epoch wrap
//!
//! Mirrors dashi-data/src/corpus.rs `CorpusBatcher`: batch i is the pure
//! function window_start(i) -> a slice of the flat corpus. Proves for ALL
//! inputs (every u64 call index, every stride):
//! - `window_start(i) < num_windows` -- the modular wrap never escapes the
//!   corpus, for ANY call index (the unbounded property Kani could only
//!   check for i < 32)
//! - the intermediate `wrapping_mul` in the wrap expression provably does
//!   NOT wrap given the 2^32-token corpus bound -- so the Rust expression
//!   equals the mathematical `((i % m) * (stride % m)) % m`
//! - `batch_at` slicing is in bounds for every index: start + seq_len + 1
//!   <= corpus_len, and the input/target alignment (targets[t] ==
//!   input[t+1]) holds structurally
//! - the schedule is periodic in the call index with period num_windows
//!   (the epoch wrap), and `next()` strictly advances the index
//!
//! Kani mirror: batcher_index_arithmetic_never_oob (bounded i < 32); the
//! window_start_lt_m / batch_at_shapes_and_alignment lemmas here cover ALL
//! u64 call indices.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

#[derive(PartialEq, Eq)]
pub struct CorpusBatcher {
    pub seq_len: u64,
    pub stride: u64,
    pub num_windows: u64,
    pub index: u64,
}

// Mirrors with_stride's validation + the source's 2^32-token overflow note
// ("no intermediate can overflow before the corpus exceeds 2^32 tokens"):
// num_windows <= corpus_len <= 2^32 bounds each modulus residue by 2^32-1,
// so the residue product is < 2^64. The corpus itself is BORROWED by the
// source struct (`corpus: &'a TokenCorpus`), so the model takes its length
// as the invariant's parameter rather than a field.
pub open spec fn batcher_inv(b: &CorpusBatcher, corpus_len: u64) -> bool {
    &&& corpus_len >= 1
    &&& b.seq_len >= 1
    &&& b.stride >= 1
    &&& b.seq_len < corpus_len
    &&& b.num_windows == corpus_len - b.seq_len
    &&& corpus_len <= 0x1_0000_0000
}

// The wrap expression EXACTLY as the Rust source writes it, including the
// wrapping_mul (which window_start_mul_does_not_wrap proves equals the
// mathematical product under the 2^32 corpus bound). The m == 0 arm is
// unreachable (batcher_inv implies num_windows >= 1).
pub open spec fn window_start(i: u64, stride: u64, m: u64) -> u64 {
    if m >= 1 {
        ((i % m).wrapping_mul(stride % m)) % m
    } else {
        0
    }
}

pub struct Batch {
    pub input: Seq<u32>,
    pub targets: Seq<u32>,
}

// batch_at as the two subrange slices the source takes.
pub open spec fn batch_input(corpus: Seq<u32>, b: &CorpusBatcher, i: u64) -> Seq<u32> {
    let start = window_start(i, b.stride, b.num_windows);
    corpus.subrange(start as int, start as int + b.seq_len as int)
}

pub open spec fn batch_targets(corpus: Seq<u32>, b: &CorpusBatcher, i: u64) -> Seq<u32> {
    let start = window_start(i, b.stride, b.num_windows);
    corpus.subrange(start as int + 1, start as int + 1 + b.seq_len as int)
}

// ============================================================================
// The wrap never escapes the corpus, for ANY call index
// ============================================================================

proof fn window_start_lt_m(i: u64, stride: u64, m: u64)
    requires m >= 1,
    ensures window_start(i, stride, m) < m,
{
}

// The wrap only depends on i % m -- callers past many epochs get the same
// schedule as the first epoch (restated as periodicity below).
proof fn window_start_depends_on_residue(i: u64, stride: u64, m: u64)
    requires m >= 1,
    ensures window_start(i, stride, m) == window_start(i % m, stride % m, m),
{
    vstd::arithmetic::div_mod::lemma_small_mod((i % m) as nat, m as nat);
    vstd::arithmetic::div_mod::lemma_small_mod((stride % m) as nat, m as nat);
}

// ============================================================================
// The wrapping_mul provably does not wrap (the 2^32 corpus bound)
// ============================================================================

proof fn window_start_mul_does_not_wrap(i: u64, stride: u64, m: u64)
    requires
        1 <= m <= 0x1_0000_0000,
    ensures ({
        let a = i % m;
        let b = stride % m;
        let prod = a.wrapping_mul(b);
        &&& a as int <= 0xFFFF_FFFFint
        &&& b as int <= 0xFFFF_FFFFint
        &&& prod as int == a as int * b as int
    }),
{
    let a = i % m;
    let b = stride % m;
    let prod = a.wrapping_mul(b);
    assert(a < m);
    assert(b < m);
    assert(a as int <= 0xFFFF_FFFFint);
    assert(b as int <= 0xFFFF_FFFFint);
    assert(a as int * b as int <= 0xFFFF_FFFFint * 0xFFFF_FFFFint) by (nonlinear_arith)
        requires a as int <= 0xFFFF_FFFFint, b as int <= 0xFFFF_FFFFint;
    vstd::arithmetic::div_mod::lemma_small_mod(
        (a as int * b as int) as nat,
        18446744073709551616nat,
    );
}

// ============================================================================
// batch_at slicing bounds + input/target alignment, for every index
// ============================================================================

proof fn window_fits_corpus(b: &CorpusBatcher, corpus_len: u64, i: u64)
    requires batcher_inv(b, corpus_len),
    ensures
        window_start(i, b.stride, b.num_windows) + b.seq_len + 1 <= corpus_len,
{
    window_start_lt_m(i, b.stride, b.num_windows);
}

proof fn batch_at_shapes_and_alignment(corpus: Seq<u32>, b: &CorpusBatcher, corpus_len: u64, i: u64)
    requires
        batcher_inv(b, corpus_len),
        corpus.len() as u64 == corpus_len,
    ensures
        batch_input(corpus, b, i).len() == b.seq_len,
        batch_targets(corpus, b, i).len() == b.seq_len,
        forall |t: int| 0 <= t < b.seq_len as int - 1
            ==> batch_targets(corpus, b, i)[t] == batch_input(corpus, b, i)[t + 1],
        forall |t: int| 0 <= t < b.seq_len as int
            ==> batch_input(corpus, b, i)[t]
                == corpus[window_start(i, b.stride, b.num_windows) as int + t],
{
    window_fits_corpus(b, corpus_len, i);
    let start = window_start(i, b.stride, b.num_windows);
    assert(0 <= start as int);
    assert(start as int + b.seq_len as int <= corpus.len());
    assert(start as int + 1 + b.seq_len as int <= corpus.len());
    assert(batch_input(corpus, b, i).len() == b.seq_len as int);
    assert(batch_targets(corpus, b, i).len() == b.seq_len as int);
}

// ============================================================================
// Epoch periodicity + index advance
// ============================================================================

proof fn window_start_periodic(b: &CorpusBatcher, i: u64)
    requires
        b.num_windows >= 1,
        i <= 0xFFFF_FFFF_FFFF_FFFF - b.num_windows,
    ensures window_start(i.wrapping_add(b.num_windows), b.stride, b.num_windows)
        == window_start(i, b.stride, b.num_windows),
{
    let m: int = b.num_windows as int;
    let ii: int = i as int;
    assert(ii + m <= 18446744073709551615int);
    vstd::arithmetic::div_mod::lemma_small_mod((ii + m) as nat, 18446744073709551616nat);
    assert(i.wrapping_add(b.num_windows) as int == ii + m);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(ii, m);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(ii + m, m);
    assert((ii + m) % m == ii % m) by (nonlinear_arith)
        requires 0 < m, ii == m * (ii / m) + ii % m,
        (ii + m) == m * ((ii + m) / m) + (ii + m) % m, ii % m < m,
        (ii + m) % m < m, 0 <= ii % m, 0 <= (ii + m) % m;
}

proof fn next_advances_index(b: CorpusBatcher, corpus_len: u64)
    requires
        batcher_inv(&b, corpus_len),
        b.index < 0xFFFF_FFFF_FFFF_FFFF,
    ensures ({
        let next = CorpusBatcher { index: b.index.wrapping_add(1), ..b };
        &&& next.index == b.index + 1
        &&& next.index > b.index
        &&& batcher_inv(&next, corpus_len)
    }),
{
}

fn main() {}

} // verus!
