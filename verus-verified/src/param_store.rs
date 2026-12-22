//! Verus-verified ParamStore manifest bounds -- unbounded proofs
//!
//! Mirrors dashi-model/src/param_store.rs `ParamStore`: one flat data
//! vector + an ordered manifest of (offset, len) entries built by
//! `from_specs`. Proves for ALL inputs (any spec list, any entry index):
//! - `from_specs` builds a manifest where EVERY entry satisfies
//!   offset + len <= total -- by induction over the spec list, with the
//!   running-sum invariant the source's `offset = data.len()` accumulates
//! - the manifest length equals the spec count, and the flat vector's
//!   length is the sum of the spec lens (the layout the optimizer sees)
//! - the LAST entry ends exactly at data.len() (no dead tail)
//! - entries are CONTIGUOUS and ORDERED: entry k+1 starts exactly where
//!   entry k ends (the source test's `manifest_is_contiguous_and_ordered`
//!   property, for every spec list)
//! - `view_at`/`view_mut_at` slicing is in bounds for every manifest
//!   index, given the built invariant
//!
//! Kani mirrors: view_at_view_mut_at_never_oob_symbolic_manifest (bounded
//! 3-entry manifest); entry_at_in_bounds / view_at_in_bounds here cover
//! manifests of every length. view_by_name_never_oob (the name-lookup
//! scan) is NOT modeled -- string-indexed lookup is outside the integer
//! tier and stays Kani-only.
//!
//! Abstraction: specs are the per-parameter element counts (the shape
//! product); names/strings and the SplitMix64 init draws are string/float
//! machinery outside the integer tier. The data vector is modeled at the
//! bit-pattern level (Seq<u32> standing in for f32 storage) -- element
//! values are the proptest tier's.
//!
//! Model note: the manifest is Seq::new over a recursive `entry_at`
//! accessor (entry j = the j-th spec's (running offset, len)) rather than
//! a push/add construction -- same function, fewer sequence axioms to
//! chain.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

#[derive(PartialEq, Eq)]
pub struct ParamEntry {
    pub offset: nat,
    pub len: nat,
}

pub struct ParamStoreState {
    pub data: Seq<u32>,
    pub manifest: Seq<ParamEntry>,
}

pub open spec fn entry_end(s: &ParamStoreState, i: int) -> nat {
    (s.manifest[i].offset + s.manifest[i].len) as nat
}

// The invariant from_specs builds and every consumer relies on: each
// entry's [offset, offset+len) window lies inside the flat vector.
pub open spec fn well_formed(s: &ParamStoreState) -> bool {
    forall |i: int| 0 <= i < s.manifest.len() ==> entry_end(s, i) <= s.data.len()
}

// The per-spec element counts (the shape product the source computes),
// as a running total from position i.
pub open spec fn sum_from(lens: Seq<nat>, i: nat) -> nat
    decreases lens.len() - i,
{
    if i >= lens.len() {
        0
    } else {
        lens[i as int] + sum_from(lens, (i + 1) as nat)
    }
}

// The manifest entry for spec position i+j, when the running offset at
// spec position i is `offset` -- exactly the entry from_specs pushes.
pub open spec fn entry_at(lens: Seq<nat>, i: nat, offset: nat, j: nat) -> ParamEntry
    decreases lens.len() - i,
{
    if i >= lens.len() {
        ParamEntry { offset, len: 0 }
    } else if j == 0 {
        ParamEntry { offset, len: lens[i as int] }
    } else {
        entry_at(lens, (i + 1) as nat, offset + lens[i as int], (j - 1) as nat)
    }
}

// from_specs: data of total length sum(lens), manifest = the entries in
// spec order. The init VALUES are the float tier (SplitMix64 draws); only
// the LAYOUT is asserted here.
pub open spec fn from_specs_state(lens: Seq<nat>) -> ParamStoreState {
    ParamStoreState {
        data: Seq::new(sum_from(lens, 0), |k: int| arbitrary()),
        manifest: Seq::new(lens.len(), |k: int| entry_at(lens, 0, 0, k as nat)),
    }
}

// ============================================================================
// sum_from: the running total splits at every position
// ============================================================================

proof fn sum_from_split(lens: Seq<nat>, i: nat)
    requires i < lens.len(),
    ensures sum_from(lens, i) == lens[i as int] + sum_from(lens, (i + 1) as nat),
{
}

proof fn sum_from_nonneg(lens: Seq<nat>, i: nat)
    ensures sum_from(lens, i) >= 0,
{
}

// ============================================================================
// entry_at: bounds (THE induction over the spec list)
// ============================================================================

proof fn entry_at_in_bounds(lens: Seq<nat>, i: nat, offset: nat, j: nat)
    requires i <= lens.len(),
    ensures forall |k: nat| k < (lens.len() - i) as nat
        ==> (entry_at(lens, i, offset, k).offset + entry_at(lens, i, offset, k).len)
            <= (offset + sum_from(lens, i)) as int,
    decreases lens.len() - i,
{
    if i >= lens.len() {
    } else {
        entry_at_in_bounds(lens, (i + 1) as nat, offset + lens[i as int], 0);
        sum_from_split(lens, i);
        sum_from_nonneg(lens, (i + 1) as nat);
        let head = entry_at(lens, i, offset, 0);
        assert(head.offset + head.len <= (offset + sum_from(lens, i)) as int);
        assert(forall |k: nat| 1 <= k < (lens.len() - i) as nat
            ==> entry_at(lens, i, offset, k)
                == entry_at(lens, (i + 1) as nat, offset + lens[i as int], (k - 1) as nat));
    }
}

// ============================================================================
// from_specs: the built store satisfies the invariant
// ============================================================================

proof fn from_specs_is_well_formed(lens: Seq<nat>)
    ensures
        well_formed(&from_specs_state(lens)),
        from_specs_state(lens).manifest.len() == lens.len(),
        from_specs_state(lens).data.len() == sum_from(lens, 0) as int,
{
    entry_at_in_bounds(lens, 0, 0, 0);
    sum_from_nonneg(lens, 0);
}

// The last entry ends exactly at data.len() -- the manifest covers the
// flat vector with no dead tail.
proof fn entry_at_last_ends_at_sum(lens: Seq<nat>, i: nat, offset: nat)
    requires i < lens.len(),
    ensures (entry_at(lens, i, offset, (lens.len() - i - 1) as nat).offset
        + entry_at(lens, i, offset, (lens.len() - i - 1) as nat).len)
        == (offset + sum_from(lens, i)) as int,
    decreases lens.len() - i,
{
    sum_from_split(lens, i);
    if lens.len() - i == 1 {
    } else {
        entry_at_last_ends_at_sum(lens, (i + 1) as nat, offset + lens[i as int]);
    }
}

proof fn from_specs_last_entry_ends_at_total(lens: Seq<nat>)
    requires lens.len() >= 1,
    ensures from_specs_state(lens).manifest[lens.len() as int - 1].offset
        + from_specs_state(lens).manifest[lens.len() as int - 1].len
        == from_specs_state(lens).data.len(),
{
    entry_at_last_ends_at_sum(lens, 0, 0);
}

// ============================================================================
// Contiguity: entry k+1 starts exactly where entry k ends
// ============================================================================

proof fn entry_at_contiguous(lens: Seq<nat>, i: nat, offset: nat, k: nat)
    requires i <= lens.len(),
    ensures forall |q: nat| q + 1 < (lens.len() - i) as nat
        ==> entry_at(lens, i, offset, (q + 1) as nat).offset
            == (entry_at(lens, i, offset, q).offset + entry_at(lens, i, offset, q).len) as int,
    decreases lens.len() - i,
{
    if i >= lens.len() {
    } else {
        entry_at_contiguous(lens, (i + 1) as nat, offset + lens[i as int], 0);
        let head = entry_at(lens, i, offset, 0);
        let next = entry_at(lens, i, offset, 1);
        assert(next == entry_at(lens, (i + 1) as nat, offset + lens[i as int], 0));
        assert(next.offset == (head.offset + head.len) as int);
        assert(forall |q: nat| 1 <= q + 1 < (lens.len() - i) as nat
            ==> #[trigger] entry_at(lens, i, offset, (q + 1) as nat)
                == entry_at(
                    lens,
                    (i + 1) as nat,
                    offset + lens[i as int],
                    (q - 1 + 1) as nat,
                ));
    }
}

proof fn from_specs_manifest_is_contiguous(lens: Seq<nat>)
    requires lens.len() >= 1,
    ensures forall |k: int| 0 <= k < lens.len() - 1
        ==> from_specs_state(lens).manifest[(k + 1) as int].offset
            == (from_specs_state(lens).manifest[k].offset
                + from_specs_state(lens).manifest[k].len) as int,
{
    from_specs_is_well_formed(lens);
    entry_at_contiguous(lens, 0, 0, 0);
}

// ============================================================================
// view_at / view_mut_at: slicing bounds for every manifest index
// ============================================================================

pub open spec fn view_at(s: &ParamStoreState, i: int) -> Seq<u32> {
    s.data.subrange(
        s.manifest[i].offset as int,
        (s.manifest[i].offset + s.manifest[i].len) as int,
    )
}

proof fn view_at_in_bounds(s: &ParamStoreState, i: int)
    requires
        well_formed(s),
        0 <= i < s.manifest.len(),
    ensures
        view_at(s, i).len() == s.manifest[i].len as int,
        0 <= s.manifest[i].offset as int,
        (s.manifest[i].offset + s.manifest[i].len) as int <= s.data.len(),
        forall |j: int| 0 <= j < view_at(s, i).len()
            ==> #[trigger] view_at(s, i)[j] == s.data[s.manifest[i].offset as int + j],
{
    assert(entry_end(s, i) <= s.data.len());
    let off = s.manifest[i].offset;
    let len = s.manifest[i].len;
    assert(off as int <= (off + len) as int);
    assert((off + len) as int <= s.data.len());
}

// The partial running total: lens[i] + ... + lens[i+j-1].
pub open spec fn partial_sum(lens: Seq<nat>, i: nat, j: nat) -> nat
    decreases j,
{
    if j == 0 {
        0
    } else if i >= lens.len() {
        0
    } else {
        lens[i as int] + partial_sum(lens, (i + 1) as nat, (j - 1) as nat)
    }
}

// j unfoldings of entry_at land at spec position i+j with the advanced
// offset -- this is what lets the Seq::new manifest index (which calls
// entry_at at j=k) be reasoned about at the spec position itself.
proof fn entry_at_unfold(lens: Seq<nat>, i: nat, offset: nat, j: nat)
    requires i + j <= lens.len(),
    ensures j >= 1 ==> entry_at(lens, i, offset, j)
        == entry_at(
            lens,
            (i + j) as nat,
            (offset + partial_sum(lens, i, j)) as nat,
            0,
        ),
    decreases j,
{
    if j >= 1 {
        assert(i < lens.len());
        entry_at_unfold(lens, (i + 1) as nat, offset + lens[i as int], (j - 1) as nat);
        assert(partial_sum(lens, i, j) == lens[i as int] + partial_sum(lens, (i + 1) as nat, (j - 1) as nat));
    }
}

// The composition that matters at the call sites: a store built by
// from_specs serves view_at for every manifest index.
proof fn from_specs_view_at_safe(lens: Seq<nat>, i: int)
    requires 0 <= i < lens.len(),
    ensures
        view_at(&from_specs_state(lens), i).len() == lens[i],
        view_at(&from_specs_state(lens), i).len()
            == from_specs_state(lens).manifest[i].len as int,
{
    from_specs_is_well_formed(lens);
    if i >= 1 {
        entry_at_unfold(lens, 0, 0, i as nat);
    }
    assert(from_specs_state(lens).manifest[i].len == lens[i]);
    view_at_in_bounds(&from_specs_state(lens), i);
}

fn main() {}

} // verus!
