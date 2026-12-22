//! Verus-verified AdamW state invariants -- unbounded proofs
//!
//! Mirrors dashi-opt/src/lib.rs `AdamW`: the m/v moment buffers, the
//! step counter, and `step`. Proves for ALL inputs (any param_count, any
//! number of steps):
//! - `new` establishes well_formed (m.len() == v.len() == param_count)
//! - `step` PRESERVES well_formed: the element loop mutates in place, so
//!   the shape contract holds after exactly as before (induction over the
//!   loop) -- for every param_count, not a bounded instance
//! - step_count strictly increases, by exactly 1 per successful step, and
//!   composes: n steps advance it by exactly n
//! - every element-loop access (m[i], v[i], grads[i]) is in bounds for
//!   every param_count: the loop bound is params.len(), which the shape
//!   preconditions pin to m.len() == v.len() == grads.len()
//! - a shape mismatch leaves the state BIT-IDENTICAL (the source returns
//!   Err before touching m, v or step_count)
//!
//! Kani mirror: adamw_step_bounded_no_panic (param_count = 4, bounded
//! float draws); the lemmas here cover every param_count with the float
//! update opaque.
//!
//! Tier split: the buffers are modeled at the BIT-PATTERN level (Seq<u32>
//! standing in for the f32 element storage -- Verus's float sort carries
//! no Eq, and the float VALUES are the proptest tier's: bit-determinism
//! across runs, finite-difference gates). The element writes are
//! arbitrary(): only integer/structural facts live here, and those are
//! value-independent by construction.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

pub struct AdamWState {
    pub step_count: u64,
    pub m: Seq<u32>,
    pub v: Seq<u32>,
}

pub open spec fn well_formed(s: &AdamWState, param_count: nat) -> bool {
    s.m.len() == param_count && s.v.len() == param_count
}

// `AdamW::new`: zeroed moment buffers of param_count, step_count 0.
pub open spec fn new_state(param_count: nat) -> AdamWState {
    AdamWState {
        step_count: 0,
        m: Seq::new(param_count, |i: int| 0u32),
        v: Seq::new(param_count, |i: int| 0u32),
    }
}

// The source's two shape checks in `step` (params vs m, grads vs params).
pub open spec fn step_pre(s: &AdamWState, params: &Seq<u32>, grads: &Seq<u32>) -> bool {
    params.len() == s.m.len() && grads.len() == params.len()
}

// The element loop, modeled recursively over [k, n) where n ==
// params.len(): each iteration writes m[k] and v[k] (the source also
// writes params[k] and reads grads[k] -- value-opaque here). The WRITTEN
// VALUES are arbitrary(): the float math is the proptest tier's; the
// structural facts (which cells are touched, lengths preserved) are
// value-independent, which is exactly what this model asserts.
pub open spec fn step_loop(s: AdamWState, grads: Seq<u32>, n: nat, k: int) -> AdamWState
    decreases n - k,
{
    if k >= n {
        s
    } else {
        step_loop(
            AdamWState {
                step_count: s.step_count,
                m: s.m.update(k, arbitrary()),
                v: s.v.update(k, arbitrary()),
            },
            grads,
            n,
            k + 1,
        )
    }
}

// The full `step`. The guard is the source's control flow: shape checks
// first (the Err arm returns without touching any state -- here the
// identity branch), the well_formed invariant the source asserts before
// the loop, then step_count += 1 (the source's `+=` panics at u64::MAX in
// debug / wraps in release -- callers carry step_count < MAX; 2^64 steps
// is not a reachable training regime), then the loop.
pub open spec fn step_state(s: AdamWState, params: Seq<u32>, grads: Seq<u32>) -> AdamWState {
    if step_pre(&s, &params, &grads)
        && well_formed(&s, params.len())
        && s.step_count < 0xFFFF_FFFF_FFFF_FFFF
    {
        AdamWState {
            step_count: s.step_count.wrapping_add(1u64),
            ..step_loop(s, grads, params.len(), 0)
        }
    } else {
        s
    }
}

// n consecutive steps, recursively applied.
pub open spec fn apply_n(s: AdamWState, params: Seq<u32>, grads: Seq<u32>, n: nat) -> AdamWState
    decreases n,
{
    if n == 0 {
        s
    } else {
        apply_n(step_state(s, params, grads), params, grads, (n - 1) as nat)
    }
}

// ============================================================================
// new: well_formed by construction
// ============================================================================

proof fn new_state_is_well_formed(param_count: nat)
    ensures
        well_formed(&new_state(param_count), param_count),
        new_state(param_count).step_count == 0,
{
}

// ============================================================================
// step: shape preservation (induction over the element loop)
// ============================================================================

proof fn step_loop_preserves_shapes(s: AdamWState, grads: Seq<u32>, n: nat, k: int)
    requires
        well_formed(&s, n),
        grads.len() == n,
        0 <= k <= n,
    ensures
        ({
            let s2 = step_loop(s, grads, n, k);
            &&& well_formed(&s2, n)
            &&& s2.step_count == s.step_count
        }),
    decreases n - k,
{
    if k >= n {
    } else {
        assert(0 <= k < s.m.len());
        assert(0 <= k < s.v.len());
        assert(s.m.update(k, arbitrary()).len() == s.m.len());
        assert(s.v.update(k, arbitrary()).len() == s.v.len());
        step_loop_preserves_shapes(
            AdamWState {
                step_count: s.step_count,
                m: s.m.update(k, arbitrary()),
                v: s.v.update(k, arbitrary()),
            },
            grads,
            n,
            k + 1,
        );
    }
}

proof fn step_preserves_well_formed(s: AdamWState, params: Seq<u32>, grads: Seq<u32>)
    requires
        step_pre(&s, &params, &grads),
        well_formed(&s, params.len()),
        s.step_count < 0xFFFF_FFFF_FFFF_FFFF,
    ensures
        well_formed(&step_state(s, params, grads), params.len()),
        step_state(s, params, grads).m.len() == s.m.len(),
        step_state(s, params, grads).v.len() == s.v.len(),
{
    step_loop_preserves_shapes(s, grads, params.len(), 0);
}

// ============================================================================
// step_count strict monotonicity
// ============================================================================

proof fn step_increments_step_count(s: AdamWState, params: Seq<u32>, grads: Seq<u32>)
    requires
        step_pre(&s, &params, &grads),
        well_formed(&s, params.len()),
        s.step_count < 0xFFFF_FFFF_FFFF_FFFF,
    ensures
        step_state(s, params, grads).step_count == s.step_count + 1,
        step_state(s, params, grads).step_count > s.step_count,
{
    step_loop_preserves_shapes(s, grads, params.len(), 0);
}

// Monotonicity composes: n steps advance the counter by exactly n, for
// every n that fits the counter.
proof fn n_steps_advance_by_n(s: AdamWState, params: Seq<u32>, grads: Seq<u32>, n: nat)
    requires
        step_pre(&s, &params, &grads),
        well_formed(&s, params.len()),
        s.step_count as int + n as int <= 0xFFFF_FFFF_FFFF_FFFF,
    ensures
        apply_n(s, params, grads, n).step_count as int == s.step_count as int + n as int,
    decreases n,
{
    if n == 0 {
    } else {
        assert(s.step_count < 0xFFFF_FFFF_FFFF_FFFF);
        step_preserves_well_formed(s, params, grads);
        step_increments_step_count(s, params, grads);
        n_steps_advance_by_n(step_state(s, params, grads), params, grads, (n - 1) as nat);
    }
}

// ============================================================================
// Element-loop bounds, for every param_count
// ============================================================================

proof fn step_loop_indices_in_bounds(s: AdamWState, grads: Seq<u32>, n: nat, k: int)
    requires
        well_formed(&s, n),
        grads.len() == n,
        0 <= k <= n,
    ensures forall |i: int| k <= i < n
        ==> #[trigger] s.m[i] == s.m[i]
            && 0 <= i < s.m.len()
            && 0 <= i < s.v.len()
            && 0 <= i < grads.len(),
{
}

// ============================================================================
// Shape mismatch is a rejection, not a mutation
// ============================================================================

proof fn mismatch_leaves_state_unchanged(s: AdamWState, params: Seq<u32>, grads: Seq<u32>)
    requires !step_pre(&s, &params, &grads),
    ensures
        step_state(s, params, grads).step_count == s.step_count,
        step_state(s, params, grads).m =~= s.m,
        step_state(s, params, grads).v =~= s.v,
{
}

fn main() {}

} // verus!
