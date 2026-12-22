//! Verus-verified LR-schedule structure -- unbounded proofs
//!
//! Mirrors dashi-opt/src/schedule.rs `LrSchedule`: the step-count
//! DISPATCH of the three schedule arms and the integer arithmetic under
//! them, proved for ALL applied-step counts t (Kani's staged mirrors stop
//! at bounded t; here t ranges over every u64).
//!
//! Tier split (the crate rule): the float payloads (Constant's lr,
//! Cosine's lr0/lr_min, Halving's lr0/lr_min) are DROPPED -- they are the
//! proptest + pinned-unit tier's. What lives here is the structure the
//! determinism contract actually leans on:
//! - CLAMP: for every t >= total_steps the cosine arm returns the lr_min
//!   FIELD (the branch returns it unmodified -- bit-pinned,
//!   host-independent); for every t < warmup_steps the warmup branch runs
//! - BOUNDARY: at t == warmup_steps the decay branch runs with numerator
//!   exactly 0 (the first full-lr0 step)
//! - PROGRESS: for warmup <= t < total_steps the rational progress
//!   (t - warmup) / (total - warmup) is in [0, 1) and is MONOTONE
//!   NON-DECREASING in t (cross-multiplied, denominator structurally > 0)
//! - HALVING k: k = t / halve_every satisfies k*he <= t < (k+1)*he, is
//!   monotone non-decreasing in t, and the exact-factor bit identity
//!   factor_bits(k) == (127 - k) << 23 for k < 127, hard 0 for k >= 127
//!   (the source's `halving_factor` -- pure integer/bit arithmetic, the
//!   reason the arm is libm-free)
//!
//! HONEST GAPS (the float tier, pinned by dashi-opt's unit tests):
//! - monotonicity of the DECAY VALUE (lr non-increasing for t past warmup)
//!   needs cos monotone on [0, pi] plus IEEE rounding reasoning; the
//!   structural half (progress monotone) is proved here, the float half is
//!   unit-pinned (`cosine_decay_midpoint_is_halfway_and_endpoint_clamps_exactly`
//!   walks the whole curve)
//! - never-NaN: with floats opaque, NaN-freedom is a property of the
//!   config values; the Kani mirrors assert is_finite on the computed lr
//!   under bounded draws, and every unit test asserts finiteness
//! - the correspondence factor_bits(k) <--> IEEE 2^-k is exact-by-encoding
//!   (the spec IS the bit pattern the source constructs via from_bits)
//!
//! Kani mirrors: cosine_lr_at_symbolic_step_is_finite,
//! halving_lr_at_symbolic_step_is_finite_and_floored, halving_factor_is_exact_bits,
//! enum_dispatch_all_variants_no_panic.

use vstd::prelude::*;

verus! {

// The source enum with the float payloads dropped (the tier rule). The
// discriminants match one-to-one; Constant carries nothing structural.
pub enum LrSchedule {
    Constant,
    Cosine {
        warmup_steps: u64,
        total_steps: u64,
    },
    Halving {
        halve_every: u64,
    },
}

/// Which source branch computes lr(t) -- the dispatch is the load-bearing
/// structure: which branch runs is a pure integer fact of (t, fields),
/// and the CLAMP and FULL branches return a config FIELD unmodified.
pub enum Branch {
    ConstantB,
    Clamp,
    Warmup,
    Decay,
    Full,
    Halve,
}

pub open spec fn which_branch(s: &LrSchedule, t: u64) -> Branch {
    match s {
        LrSchedule::Constant => Branch::ConstantB,
        LrSchedule::Cosine { warmup_steps, total_steps } => {
            if t >= *total_steps {
                Branch::Clamp
            } else if *warmup_steps > 0 && t < *warmup_steps {
                Branch::Warmup
            } else {
                Branch::Decay
            }
        }
        LrSchedule::Halving { halve_every } => {
            if *halve_every == 0 || t < *halve_every {
                Branch::Full
            } else {
                Branch::Halve
            }
        }
    }
}

/// The decay branch's rational progress as an integer pair (numerator,
/// denominator); the float division happens on exactly these values.
pub open spec fn cosine_progress_nums(
    warmup_steps: u64,
    total_steps: u64,
    t: u64,
) -> (int, int) {
    ((t - warmup_steps) as int, (total_steps - warmup_steps) as int)
}

/// The halving exponent: the source computes k = t / halve_every (u64
/// division) and the exact factor 2^-k from it.
pub open spec fn halving_k(t: u64, halve_every: u64) -> u64 {
    t / halve_every
}

/// The source's `halving_factor` at the bit level: the IEEE-754
/// single-precision encoding of the normal power of two 2^-k is exponent
/// (127 - k) with zero mantissa -- i.e. the u32 bit pattern
/// `(127 - k) << 23`, modeled here as `(127 - k) * 2^23` (int arithmetic;
/// vstd's spec tier has no `<<`); k >= 127 is hard 0.0 (the subnormal tail
/// is deliberately skipped -- see the source doc).
pub open spec fn halving_factor_bits(k: u64) -> int {
    if k >= 127 {
        0int
    } else {
        (127int - k as int) * 8388608int
    }
}

// ============================================================================
// Cosine: clamp, warmup boundary, and dispatch (for every t)
// ============================================================================

proof fn cosine_clamp_for_every_step_past_total(
    warmup_steps: u64,
    total_steps: u64,
    t: u64,
)
    requires
        t >= total_steps,
    ensures
        which_branch(
            &LrSchedule::Cosine { warmup_steps, total_steps },
            t,
        ) == Branch::Clamp,
{
}

proof fn cosine_warmup_dispatch_for_every_step_before_warmup(
    warmup_steps: u64,
    total_steps: u64,
    t: u64,
)
    requires
        warmup_steps > 0,
        t < warmup_steps,
        t < total_steps,
    ensures
        which_branch(
            &LrSchedule::Cosine { warmup_steps, total_steps },
            t,
        ) == Branch::Warmup,
{
}

/// The boundary: t == warmup_steps is the FIRST decay-branch step (the
/// warmup ramp covers t < warmup_steps only), with numerator exactly 0.
proof fn cosine_boundary_step_is_decay_with_zero_numerator(
    warmup_steps: u64,
    total_steps: u64,
)
    requires
        warmup_steps < total_steps,
    ensures
        which_branch(
            &LrSchedule::Cosine { warmup_steps, total_steps },
            warmup_steps,
        ) == Branch::Decay,
        cosine_progress_nums(warmup_steps, total_steps, warmup_steps).0 == 0,
        cosine_progress_nums(warmup_steps, total_steps, warmup_steps).1
            == (total_steps - warmup_steps) as int,
        cosine_progress_nums(warmup_steps, total_steps, warmup_steps).1 > 0,
{
}

/// Progress is a fraction in [0, 1) for every decay-branch step: the
/// numerator is below the denominator (the clamp branch owns t >= total).
proof fn cosine_progress_in_unit_interval(
    warmup_steps: u64,
    total_steps: u64,
    t: u64,
)
    requires
        warmup_steps <= t,
        t < total_steps,
    ensures
        ({
            let (n, d) = cosine_progress_nums(warmup_steps, total_steps, t);
            &&& d > 0
            &&& 0 <= n < d
        }),
{
    let n = (t - warmup_steps) as int;
    let d = (total_steps - warmup_steps) as int;
    assert(t < total_steps);
    assert(warmup_steps <= t);
    assert(n >= 0);
    assert(n < d);
}

/// Progress is MONOTONE NON-DECREASING in t, for every pair of
/// decay-branch steps (cross-multiplied: the denominator is shared and
/// structurally positive). This is the structural half of "the cosine
/// never rises after warmup"; the float half (cos monotone on [0, pi] +
/// rounding) is the recorded gap, unit-pinned in dashi-opt.
proof fn cosine_progress_is_monotone_nondecreasing(
    warmup_steps: u64,
    total_steps: u64,
    t1: u64,
    t2: u64,
)
    requires
        warmup_steps <= t1,
        t1 <= t2,
        t2 < total_steps,
    ensures
        ({
            let (n1, d1) = cosine_progress_nums(warmup_steps, total_steps, t1);
            let (n2, d2) = cosine_progress_nums(warmup_steps, total_steps, t2);
            &&& d1 == d2
            &&& d1 > 0
            &&& n1 * d2 <= n2 * d1
        }),
{
    let (n1, d1) = cosine_progress_nums(warmup_steps, total_steps, t1);
    let (n2, d2) = cosine_progress_nums(warmup_steps, total_steps, t2);
    assert(d1 == d2);
    assert(n1 <= n2);
    assert(n1 * d1 <= n2 * d1) by (nonlinear_arith)
        requires n1 <= n2, d1 >= 0;
    assert(n1 * d2 <= n2 * d1);
}

// ============================================================================
// Halving: exponent bounds, monotonicity, and the exact bit factor
// ============================================================================

/// The halving exponent k satisfies the division bounds for every t
/// (u64 division semantics: k*he <= t < (k+1)*he when he > 0).
proof fn halving_k_bounds(t: u64, halve_every: u64)
    requires
        halve_every > 0,
    ensures
        ({
            let k = halving_k(t, halve_every);
            let ki = k as int;
            let hei = halve_every as int;
            let ti = t as int;
            &&& ki * hei <= ti
            &&& ti < (ki + 1) * hei
        }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t as int, halve_every as int);
    let ki = halving_k(t, halve_every) as int;
    let hei = halve_every as int;
    let ri = (t % halve_every) as int;
    let ti = t as int;
    let ki1 = ki + 1;
    assert(ki == ti / hei);
    assert(ri == ti % hei);
    assert(ti == hei * (ti / hei) + (ti % hei));
    assert(ki * hei == hei * (ti / hei)) by (nonlinear_arith)
        requires ki == ti / hei;
    assert(ti == ki * hei + ri) by (nonlinear_arith)
        requires
            ki == ti / hei,
            ri == ti % hei,
            ti == hei * (ti / hei) + (ti % hei);
    assert(0 <= ri < hei);
    assert(ki * hei <= ti) by (nonlinear_arith)
        requires ki * hei + ri == ti, ri >= 0;
    assert(ti < ki1 * hei) by (nonlinear_arith)
        requires
            ki * hei + ri == ti,
            ri < hei,
            ki1 == ki + 1,
            0 < hei;
}

/// The exponent is monotone non-decreasing in t (the structural half of
/// "the halving lr never rises"; combined with the factor monotonicity
/// below this pins the schedule's shape at the integer tier).
proof fn halving_k_is_monotone(t1: u64, t2: u64, halve_every: u64)
    requires
        halve_every > 0,
        t1 <= t2,
    ensures
        halving_k(t1, halve_every) <= halving_k(t2, halve_every),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t1 as int, halve_every as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t2 as int, halve_every as int);
    let q1 = halving_k(t1, halve_every) as int;
    let q2 = halving_k(t2, halve_every) as int;
    let r1 = (t1 % halve_every) as int;
    let r2 = (t2 % halve_every) as int;
    let hei = halve_every as int;
    let t1i = t1 as int;
    let t2i = t2 as int;
    assert(q1 == t1i / hei);
    assert(q2 == t2i / hei);
    assert(r1 == t1i % hei);
    assert(r2 == t2i % hei);
    assert(t1i == hei * (t1i / hei) + (t1i % hei));
    assert(t2i == hei * (t2i / hei) + (t2i % hei));
    assert(q1 * hei == hei * (t1i / hei)) by (nonlinear_arith)
        requires q1 == t1i / hei;
    assert(q2 * hei == hei * (t2i / hei)) by (nonlinear_arith)
        requires q2 == t2i / hei;
    assert(t1i == q1 * hei + r1) by (nonlinear_arith)
        requires
            q1 == t1i / hei,
            r1 == t1i % hei,
            t1i == hei * (t1i / hei) + (t1i % hei);
    assert(t2i == q2 * hei + r2) by (nonlinear_arith)
        requires
            q2 == t2i / hei,
            r2 == t2i % hei,
            t2i == hei * (t2i / hei) + (t2i % hei);
    assert(0 <= r1 < hei);
    assert(0 <= r2 < hei);
    assert(q1 <= q2) by (nonlinear_arith)
        requires
            t1i == q1 * hei + r1,
            t2i == q2 * hei + r2,
            0 <= r1,
            r2 < hei,
            t1i <= t2i,
            0 < hei;
}

/// The exact-factor bit identity the source constructs: (127 - k) << 23
/// for k < 127, hard 0 beyond. Monotone strictly decreasing in k, so the
/// deeper the halving the smaller the factor -- for every k.
proof fn halving_factor_bits_are_exact_and_decreasing(k1: u64, k2: u64)
    requires
        k1 <= k2,
    ensures
        halving_factor_bits(k2) <= halving_factor_bits(k1),
{
    if k1 >= 127 {
        assert(halving_factor_bits(k1) == 0);
        assert(halving_factor_bits(k2) == 0);
    } else if k2 >= 127 {
        assert(halving_factor_bits(k1) >= 1);
        assert(halving_factor_bits(k2) == 0);
    } else {
        let a1 = 127int - k1 as int;
        let a2 = 127int - k2 as int;
        assert(a2 <= a1);
        assert(a1 >= 1);
        assert(a2 >= 1);
        assert(halving_factor_bits(k1) == a1 * 8388608int);
        assert(halving_factor_bits(k2) == a2 * 8388608int);
        assert(a2 * 8388608int <= a1 * 8388608int) by (nonlinear_arith)
            requires a2 <= a1, 8388608int >= 0;
    }
}

/// The pre-halving region returns lr0 unmodified for every t < he (and
/// he == 0 never halves: the identity config, never a division).
proof fn halving_pre_region_dispatch(t: u64, halve_every: u64)
    ensures
        ({
            let s = LrSchedule::Halving { halve_every };
            if halve_every == 0 || t < halve_every {
                &&& which_branch(&s, t) == Branch::Full
            } else {
                &&& which_branch(&s, t) == Branch::Halve
                &&& halving_k(t, halve_every) >= 1
            }
        }),
{
    if halve_every == 0 || t < halve_every {
    } else {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t as int, halve_every as int);
        assert(t % halve_every < halve_every);
        assert(t / halve_every >= 1);
    }
}

// ============================================================================
// Constant: the identity arm (every t takes the same branch)
// ============================================================================

proof fn constant_dispatch_for_every_step(t: u64)
    ensures which_branch(&LrSchedule::Constant, t) == Branch::ConstantB,
{
}

fn main() {}

} // verus!
