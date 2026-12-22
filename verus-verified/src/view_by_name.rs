//! Verus-verified view_by_name (index_of + view composition) -- unbounded
//! proofs
//!
//! Round 2: the second recorded round-1 gap ("view_by_name (string-indexed
//! lookup) is still Kani-only") closes here -- the INDEX ARITHMETIC of the
//! name->entry->slice path, for ALL manifests (the Kani mirror
//! view_by_name_never_oob is bounded to a fixed 3-entry manifest).
//!
//! Mirrors dashi-model/src/param_store.rs's name-lookup face:
//! - `index_of`: the linear scan `position()` performs (first match wins,
//!   -1 = absent -- the source PANICS on absent; callers carry present)
//! - `view`/`view_mut`/`offset_of`: the composition of the scan with the
//!   manifest-bounded slicing param_store.rs already proves for
//!   view_at/view_mut_at
//!
//! What is proven, for ALL manifests (every length, every key):
//! - present key ==> index_of returns an index IN BOUNDS whose entry
//!   carries that key, and it is the FIRST such index (position()
//!   semantics)
//! - keys_distinct (the model of from_specs's duplicate-name assert)
//!   ==> index_of returns THE unique matching index -- the name->slot
//!   correspondence is injective
//! - absent key ==> index_of is exactly -1 (the panic arm is never a
//!   stale index)
//! - given the manifest well-formedness from_specs builds (offset +
//!   len <= data.len() for every entry, len >= 1 -- the source's own
//!   asserts), the composed view_by_name slicing is in bounds, yields
//!   exactly the entry's len elements, and equals view_at at the
//!   scanned index -- the name path and the index path address the
//!   SAME bytes, and neither escapes the flat vector
//!
//! STRING ABSTRACTION (the honest gap): Verus string reasoning is
//! outside the integer tier, so names are modeled as ghost KEYS --
//! `key: nat` per manifest entry, the lookup takes a key. The
//! theorems are about the INDEX ARITHMETIC (scan position, bounds,
//! first-match, uniqueness under distinctness); "two names are equal
//! iff their keys are equal" is the abstraction boundary -- exactly
//! the tier split the drift contract documents (string fields are
//! exempt by tier). from_specs's sorted-duplicate assert guarantees
//! keys_distinct on every real store, and its `len > 0` assert
//! guarantees entries_nonempty; those string/float-adjacent bridges
//! stay Kani-tested (duplicate_names_panic, view_by_name_never_oob).
//!
//! Model note (round-1 param_store.rs lesson): the manifest is
//! indexed directly (no Seq::new/push construction -- the sequence
//! axioms fight back), and the scan is a recursive spec fn over the
//! entry index, the same shape as splitmix64.rs's mem_at.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

// The manifest entry with its ghost key: (offset, len) are the
// integer-tier fields of the source's ParamEntry; `key` is the
// abstracted `name: String` (see the module header).
pub struct NamedEntry {
    pub key: nat,
    pub offset: nat,
    pub len: nat,
}

// The ParamStore face: one flat vector + the ordered manifest. Field
// names mirror the source struct (`data`, `manifest`) for the drift
// contract; the data vector is the Seq<u32> bit-pattern stand-in.
pub struct NamedStore {
    pub data: Seq<u32>,
    pub manifest: Seq<NamedEntry>,
}

pub open spec fn entry_end(s: &NamedStore, i: int) -> nat {
    (s.manifest[i].offset + s.manifest[i].len) as nat
}

// The invariant from_specs builds (param_store.rs's well_formed):
// every entry's [offset, offset+len) window lies inside the flat
// vector.
pub open spec fn named_well_formed(s: &NamedStore) -> bool {
    forall |i: int| 0 <= i < s.manifest.len() ==> entry_end(s, i) <= s.data.len()
}

// from_specs's `assert!(len > 0, "param has zero elements")`: no
// zero-length entries ever get built.
pub open spec fn entries_nonempty(s: &NamedStore) -> bool {
    forall |i: int| 0 <= i < s.manifest.len() ==> #[trigger] s.manifest[i].len >= 1
}

// The model of from_specs's duplicate-name assert: distinct entries
// carry distinct keys.
pub open spec fn keys_distinct(s: &NamedStore) -> bool {
    forall |i: int, j: int|
        #![trigger s.manifest[i].key, s.manifest[j].key]
        0 <= i < j < s.manifest.len() ==> s.manifest[i].key != s.manifest[j].key
}

// Membership: key occurs at some entry from position i on (the
// recursive-scan idiom of splitmix64.rs's mem_at).
pub open spec fn has_key_at(s: &NamedStore, key: nat, i: nat) -> bool
    decreases (s.manifest.len() - i),
{
    if i >= s.manifest.len() {
        false
    } else {
        s.manifest[i as int].key == key || has_key_at(s, key, (i + 1) as nat)
    }
}

// index_of: the FIRST-match linear scan `position()` performs. -1 is
// the absent arm (the source panics there; every view/offset_of
// caller carries present as a precondition here).
pub open spec fn index_of(s: &NamedStore, key: nat, i: nat) -> int
    decreases (s.manifest.len() - i),
{
    if i >= s.manifest.len() {
        -1
    } else if s.manifest[i as int].key == key {
        i as int
    } else {
        index_of(s, key, (i + 1) as nat)
    }
}

// ============================================================================
// The scan's facts: in bounds, finds the key, FIRST match
// ============================================================================

// An entry at j carrying the key makes the membership scan true from
// every earlier start (the scan reaches j).
proof fn has_key_at_from_match(s: &NamedStore, key: nat, i: nat, j: nat)
    requires
        i <= j < s.manifest.len(),
        s.manifest[j as int].key == key,
    ensures has_key_at(s, key, i),
    decreases (j - i),
{
    if i == j {
    } else {
        has_key_at_from_match(s, key, (i + 1) as nat, j);
    }
}

// The load-bearing scan lemma (round-1 mem_at_agrees pattern): a
// present key makes index_of return an in-bounds index that carries
// the key, with NO earlier match between the scan start and it.
proof fn index_of_scan_facts(s: &NamedStore, key: nat, i: nat)
    requires i <= s.manifest.len(),
    ensures
        has_key_at(s, key, i) ==> ({
            let idx = index_of(s, key, i);
            &&& i <= idx < s.manifest.len()
            &&& s.manifest[idx].key == key
            &&& (forall |j: int| i <= j < idx ==> #[trigger] s.manifest[j].key != key)
        }),
    decreases (s.manifest.len() - i),
{
    if i >= s.manifest.len() {
    } else if s.manifest[i as int].key == key {
    } else {
        index_of_scan_facts(s, key, (i + 1) as nat);
    }
}

// Present ==> the returned index is in bounds (for EVERY manifest
// length -- Kani's mirror is a fixed 3-entry manifest).
proof fn index_of_in_bounds_when_present(s: &NamedStore, key: nat)
    ensures
        has_key_at(s, key, 0) ==> ({
            let idx = index_of(s, key, 0);
            &&& 0 <= idx < s.manifest.len()
            &&& s.manifest[idx].key == key
        }),
{
    index_of_scan_facts(s, key, 0);
}

// position() semantics: an entry at j carrying the key implies the
// scan finds an index <= j -- an earlier matching entry would have
// been returned instead (index_of is the FIRST match).
proof fn index_of_is_first_match(s: &NamedStore, key: nat, j: nat)
    requires
        j < s.manifest.len(),
        s.manifest[j as int].key == key,
    ensures
        has_key_at(s, key, 0),
        index_of(s, key, 0) <= (j as int),
{
    has_key_at_from_match(s, key, 0, j);
    index_of_scan_facts(s, key, 0);
}

// keys_distinct (from_specs's duplicate assert) ==> index_of returns
// THE unique matching index: no other entry carries the key.
proof fn index_of_unique_manifest_pins_index(s: &NamedStore, key: nat)
    requires keys_distinct(s),
    ensures
        has_key_at(s, key, 0) ==> (forall |j: int|
            #![auto]
            0 <= j < s.manifest.len() ==> (s.manifest[j].key == key <==> j == index_of(s, key, 0))),
{
    index_of_scan_facts(s, key, 0);
}

// Absent ==> exactly -1 (the panic arm; never a stale index).
proof fn index_of_absent_is_minus_one(s: &NamedStore, key: nat)
    requires !has_key_at(s, key, 0),
    ensures index_of(s, key, 0) == -1,
{
    index_of_absent_scan(s, key, 0);
}

proof fn index_of_absent_scan(s: &NamedStore, key: nat, i: nat)
    requires
        i <= s.manifest.len(),
        !has_key_at(s, key, i),
    ensures index_of(s, key, i) == -1,
    decreases (s.manifest.len() - i),
{
    if i >= s.manifest.len() {
    } else {
        index_of_absent_scan(s, key, (i + 1) as nat);
    }
}

// ============================================================================
// The composition: lookup + slicing stays in bounds
// ============================================================================

// view_at over the named model: the entry's window as a subrange.
pub open spec fn view_at_index(s: &NamedStore, i: int) -> Seq<u32> {
    s.data.subrange(
        s.manifest[i].offset as int,
        (s.manifest[i].offset + s.manifest[i].len) as int,
    )
}

// view_by_name: index_of then the window -- EXACTLY the source's
// `view`/`view_mut` composition (absent maps to empty here; the
// source panics, and present is the callers' precondition).
pub open spec fn view_by_name(s: &NamedStore, key: nat) -> Seq<u32> {
    let idx = index_of(s, key, 0);
    if 0 <= idx < s.manifest.len() {
        view_at_index(s, idx)
    } else {
        Seq::empty()
    }
}

pub open spec fn offset_of(s: &NamedStore, key: nat) -> int {
    let idx = index_of(s, key, 0);
    if 0 <= idx < s.manifest.len() {
        s.manifest[idx].offset as int
    } else {
        0
    }
}

// The composition is SAFE for every well-formed store + present key:
// the slice yields exactly the entry's len elements, and every
// element lands inside the flat vector.
proof fn view_by_name_in_bounds(s: &NamedStore, key: nat)
    requires
        named_well_formed(s),
        has_key_at(s, key, 0),
    ensures
        ({
            let idx = index_of(s, key, 0);
            let e = s.manifest[idx];
            &&& view_by_name(s, key).len() == e.len as int
            &&& 0 <= (e.offset as int)
            &&& (e.offset as int) + (e.len as int) <= s.data.len()
            &&& forall |j: int| 0 <= j < view_by_name(s, key).len()
                ==> #[trigger] view_by_name(s, key)[j] == s.data[(e.offset as int) + j]
        }),
{
    index_of_scan_facts(s, key, 0);
    let idx = index_of(s, key, 0);
    assert(entry_end(s, idx) <= s.data.len());
    let off = s.manifest[idx].offset;
    let len = s.manifest[idx].len;
    assert((off as int) <= ((off + len) as int));
    assert(((off + len) as int) <= s.data.len());
}

// view_by_name IS view_at at the scanned index -- the name path and
// the index path address the SAME bytes.
proof fn view_by_name_equals_view_at(s: &NamedStore, key: nat)
    requires
        named_well_formed(s),
        has_key_at(s, key, 0),
    ensures view_by_name(s, key) =~= view_at_index(s, index_of(s, key, 0)),
{
    index_of_scan_facts(s, key, 0);
}

// offset_of lands strictly inside the flat vector (the source's
// offset_of is view's head; from_specs's len > 0 assert is what
// keeps the head in bounds even for a full-vector entry).
proof fn offset_of_in_bounds(s: &NamedStore, key: nat)
    requires
        named_well_formed(s),
        entries_nonempty(s),
        has_key_at(s, key, 0),
    ensures
        0 <= offset_of(s, key) < s.data.len(),
        offset_of(s, key) == (s.manifest[index_of(s, key, 0)].offset as int),
{
    index_of_scan_facts(s, key, 0);
    let idx = index_of(s, key, 0);
    assert(0 <= s.manifest[idx].offset as int);
    assert(1 <= s.manifest[idx].len);
    assert(entry_end(s, idx) <= s.data.len());
    assert((s.manifest[idx].offset as int) < (s.data.len() as int));
}

fn main() {}

} // verus!
