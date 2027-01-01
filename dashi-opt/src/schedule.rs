//! # Learning-rate schedules
//!
//! A schedule is a PURE function of the applied-step count: `lr(t)` where
//! `t` is the number of optimizer steps applied INCLUDING the one being
//! computed (the same post-increment counter AdamW's bias correction
//! reads). Same schedule + same t => same lr bits, run after run, host
//! after host on the same host class — so resume is correct by
//! construction: `from_state` restores `step_count`, and the next step
//! recomputes the same schedule point the uninterrupted run would have.
//!
//! The default is `Constant` — EXACTLY the previous fixed-`lr` semantics:
//! `lr(t)` returns the stored f32 unmodified (no arithmetic op between the
//! config value and the update), so every recorded constant-lr trajectory
//! replays byte-identically (pinned by bit-level gates in dashi-model and
//! dashi-exp).
//!
//! Op-sequence discipline (the same reduction-order rule as the kernels):
//! each arm below is written once, with its op order pinned in the source
//! and mirrored in the doc comment. The transcendental tier (`cos`) is the
//! same class as AdamW's existing `powf` bias correction — pinned to
//! `f32::cos`, caught by the host-class fingerprint canary if a host libm
//! ever diverges. The halving arm deliberately avoids libm entirely (the
//! factor is exact exponent arithmetic on the f32 bit pattern).

/// A learning-rate schedule: `lr(t)` for `t` = applied step count (1-based
/// — the first update is `t = 1`).
///
/// The schedule is a HYPERPARAMETER, not optimizer state: it belongs to the
/// experiment's config (the run manifest records it) and is passed back at
/// resume via `AdamW::with_schedule`/`from_state_with_schedule`; the state
/// carries only `step_count`, which fully determines the schedule point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LrSchedule {
    /// The previous semantics, verbatim: `lr(t) == lr` with no arithmetic.
    Constant(f32),
    /// Linear warmup from 0 to `lr0` over `warmup_steps` (t = 1..warmup_steps,
    /// `lr = lr0 * (t / warmup_steps)` — warmup_steps itself is the first
    /// full-`lr0` step), then cosine decay to `lr_min` at `total_steps`;
    /// `t >= total_steps` clamps to `lr_min` EXACTLY (the branch returns the
    /// field, so the endpoint is bit-pinned host-independently rather than
    /// relying on `cos(PI_f32)` rounding to -1.0).
    Cosine {
        lr0: f32,
        lr_min: f32,
        warmup_steps: u64,
        total_steps: u64,
    },
    /// `lr0 * 2^-(t / halve_every)`, floored at `lr_min`. The factor is
    /// computed as the EXACT power of two via exponent arithmetic on the f32
    /// bit pattern (`from_bits((127 - k) << 23)` = 2^-k for k < 127; k >= 127
    /// is hard 0.0) — no libm, bit-portable across hosts. The subnormal tail
    /// (2^-127..2^-149) is deliberately skipped: a schedule that deep is
    /// below any sane `lr_min`, and skipping it keeps the op sequence free of
    /// subnormal-rounding ambiguity. A nonzero `lr_min` (1e-8 is the
    /// suggested floor) prevents the denormal/zero-drift class.
    /// `lr0 * 2^-(t / halve_every)`, floored at `lr_min` (see [`LrSchedule`]
    /// for the full op sequence). `halve_every == 0` never halves (the
    /// constant-`lr0` identity — a degenerate but well-defined config,
    /// never a division by zero).
    Halving {
        lr0: f32,
        lr_min: f32,
        halve_every: u64,
    },
}

impl LrSchedule {
    /// The peak lr: the value `Constant` holds, the warmup target of
    /// `Cosine`, the initial value of `Halving`.
    pub fn peak(&self) -> f32 {
        match self {
            LrSchedule::Constant(lr) => *lr,
            LrSchedule::Cosine { lr0, .. } => *lr0,
            LrSchedule::Halving { lr0, .. } => *lr0,
        }
    }

    /// The effective learning rate at applied-step count `t` (1-based).
    ///
    /// Pinned op sequences:
    /// - `Constant`: the stored value, unmodified — one branch, zero ops.
    /// - `Cosine` warmup (`warmup_steps > 0 && t < warmup_steps`):
    ///   `lr0 * ((t as f32) / (warmup_steps as f32))` — the division first,
    ///   then the multiply.
    /// - `Cosine` decay (`warmup_steps <= t < total_steps`):
    ///   `progress = ((t - warmup_steps) as f32) / ((total_steps - warmup_steps) as f32)`
    ///   (denominator structurally > 0 in this branch), then
    ///   `lr_min + 0.5 * (lr0 - lr_min) * (1.0 + (PI * progress).cos())` —
    ///   evaluated left-to-right: `PI * progress`, `.cos()`, `1.0 + c`,
    ///   `0.5 * (lr0 - lr_min)`, that product times `(1.0 + c)`, plus
    ///   `lr_min`.
    /// - `Cosine` clamp (`t >= total_steps`): the `lr_min` field, unmodified.
    /// - `Halving` (`t >= halve_every`): `k = t / halve_steps` (u64 division),
    ///   `factor = 2^-k` (exact bit-pattern exponent arithmetic, hard 0.0
    ///   at k >= 127), `raw = lr0 * factor`, `raw.max(lr_min)`.
    /// - `Halving` before the first halving: the `lr0` field, unmodified.
    pub fn lr(&self, t: u64) -> f32 {
        match self {
            LrSchedule::Constant(lr) => *lr,
            LrSchedule::Cosine {
                lr0,
                lr_min,
                warmup_steps,
                total_steps,
            } => {
                if t >= *total_steps {
                    return *lr_min;
                }
                if *warmup_steps > 0 && t < *warmup_steps {
                    return lr0 * ((t as f32) / (*warmup_steps as f32));
                }
                let denom = (*total_steps - *warmup_steps) as f32;
                let progress = ((t - *warmup_steps) as f32) / denom;
                let cos_half = (core::f32::consts::PI * progress).cos();
                lr_min + 0.5 * (lr0 - lr_min) * (1.0 + cos_half)
            }
            LrSchedule::Halving {
                lr0,
                lr_min,
                halve_every,
            } => {
                if *halve_every == 0 || t < *halve_every {
                    return *lr0;
                }
                let k = t / *halve_every;
                let factor = halving_factor(k);
                (lr0 * factor).max(*lr_min)
            }
        }
    }
}

/// The exact 2^-k for k < 127 via exponent arithmetic — the IEEE-754
/// single-precision encoding of a normal power of two is `(127 - k) << 23`.
/// k >= 127 is hard 0.0 (see the `Halving` doc for why the subnormal tail
/// is skipped).
pub(crate) fn halving_factor(k: u64) -> f32 {
    if k >= 127 {
        0.0
    } else {
        f32::from_bits(((127 - k) as u32) << 23)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_is_the_stored_value_bits_and_all() {
        let s = LrSchedule::Constant(1e-3);
        for t in [1u64, 2, 1000, u64::MAX] {
            assert_eq!(s.lr(t).to_bits(), 1e-3f32.to_bits());
        }
        assert_eq!(s.peak(), 1e-3);
    }

    #[test]
    fn cosine_warmup_is_linear_from_zero_and_hits_lr0_at_the_boundary() {
        let s = LrSchedule::Cosine {
            lr0: 1.0,
            lr_min: 0.0,
            warmup_steps: 10,
            total_steps: 100,
        };
        // t = 1..9 are the warmup ramp: lr = t/10 * lr0
        for t in 1..10u64 {
            assert!(
                (s.lr(t) - (t as f32 / 10.0)).abs() < 1e-7,
                "t={t} lr={}",
                s.lr(t)
            );
        }
        // t = warmup_steps is the FIRST full-lr0 step (cosine progress 0);
        // lr_min == 0.0 makes the boundary arithmetic exact here
        assert_eq!(s.lr(10).to_bits(), 1.0f32.to_bits());
        // no warmup: decay starts at the very first step (t=1 has progress
        // 1/total) — there is no full-lr0 step when warmup_steps == 0
        let s0 = LrSchedule::Cosine {
            lr0: 1.0,
            lr_min: 0.0,
            warmup_steps: 0,
            total_steps: 100,
        };
        let expected = 0.5f32 * (1.0f32 + (core::f32::consts::PI / 100.0f32).cos());
        assert!((s0.lr(1) - expected).abs() < 1e-7, "lr(1)={}", s0.lr(1));
        assert!(s0.lr(1) < 1.0);
    }

    #[test]
    fn cosine_decay_midpoint_is_halfway_and_endpoint_clamps_exactly() {
        let s = LrSchedule::Cosine {
            lr0: 1.0,
            lr_min: 0.1,
            warmup_steps: 0,
            total_steps: 100,
        };
        // midpoint: progress 0.5, cos(pi/2) = 0 -> lr = lr_min + 0.5*(lr0-lr_min)
        let mid = s.lr(50);
        assert!((mid - 0.55).abs() < 1e-6, "midpoint lr {mid}");
        // the clamp is the FIELD, exactly: past and at the endpoint
        assert_eq!(s.lr(100).to_bits(), 0.1f32.to_bits());
        assert_eq!(s.lr(101).to_bits(), 0.1f32.to_bits());
        assert_eq!(s.lr(u64::MAX).to_bits(), 0.1f32.to_bits());
        // monotone non-increasing after warmup across the whole curve
        let mut prev = s.lr(1);
        for t in 2..=100 {
            let cur = s.lr(t);
            assert!(cur <= prev, "lr rose at t={t}: {cur} > {prev}");
            prev = cur;
        }
    }

    #[test]
    fn cosine_with_warmup_equals_total_steps_decays_from_the_boundary() {
        // warmup == total: every t < warmup is the ramp, t >= total clamps
        let s = LrSchedule::Cosine {
            lr0: 2.0,
            lr_min: 0.5,
            warmup_steps: 4,
            total_steps: 4,
        };
        assert!((s.lr(1) - 0.5).abs() < 1e-6);
        assert_eq!(s.lr(4).to_bits(), 0.5f32.to_bits());
        assert!(s.lr(1) > 0.0 && s.lr(3) < 2.0);
    }

    #[test]
    fn halving_steps_at_the_configured_boundary() {
        let s = LrSchedule::Halving {
            lr0: 1.0,
            lr_min: 0.0,
            halve_every: 10,
        };
        for t in 1..10u64 {
            assert_eq!(s.lr(t).to_bits(), 1.0f32.to_bits(), "t={t}");
        }
        assert_eq!(s.lr(10).to_bits(), 0.5f32.to_bits());
        assert_eq!(s.lr(19).to_bits(), 0.5f32.to_bits());
        assert_eq!(s.lr(20).to_bits(), 0.25f32.to_bits());
        assert_eq!(s.lr(1000).to_bits(), 2.0f32.powi(-100).to_bits());
        assert_eq!(s.peak(), 1.0);
    }

    #[test]
    fn halving_floor_prevents_the_denormal_drift() {
        let s = LrSchedule::Halving {
            lr0: 1.0,
            lr_min: 1e-8,
            halve_every: 1,
        };
        // deep past the subnormal range: floored at lr_min exactly
        assert_eq!(s.lr(400).to_bits(), 1e-8f32.to_bits());
        assert_eq!(s.lr(u64::MAX).to_bits(), 1e-8f32.to_bits());
        // the floor engages the moment the raw value drops below it
        let mut t = 1u64;
        while s.lr(t) > 1e-8 {
            t += 1;
        }
        assert_eq!(s.lr(t).to_bits(), 1e-8f32.to_bits());
        // and with zero lr_min the deep tail is exactly 0.0 (hard zero at
        // k >= 127), never a drifting subnormal
        let z = LrSchedule::Halving {
            lr0: 1.0,
            lr_min: 0.0,
            halve_every: 1,
        };
        assert_eq!(z.lr(127).to_bits(), 0.0f32.to_bits());
        assert_eq!(z.lr(10_000).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn halving_factor_is_the_exact_power_of_two() {
        assert_eq!(halving_factor(0).to_bits(), 1.0f32.to_bits());
        assert_eq!(halving_factor(1).to_bits(), 0.5f32.to_bits());
        assert_eq!(halving_factor(126).to_bits(), 2.0f32.powi(-126).to_bits());
        assert_eq!(halving_factor(127).to_bits(), 0.0f32.to_bits());
        assert_eq!(halving_factor(u64::MAX).to_bits(), 0.0f32.to_bits());
        // the bit-pattern identity itself: exponent (127-k), mantissa 0
        for k in [0u64, 1, 7, 64, 126] {
            assert_eq!(halving_factor(k).to_bits(), ((127 - k) as u32) << 23);
        }
    }

    /// The resume contract at the schedule tier: lr is a pure function of
    /// the step count, so any (schedule, t) pair recomputes the same bits.
    #[test]
    fn lr_is_pure_in_the_step_count() {
        let scheds = [
            LrSchedule::Constant(1e-2),
            LrSchedule::Cosine {
                lr0: 1e-2,
                lr_min: 1e-5,
                warmup_steps: 7,
                total_steps: 50,
            },
            LrSchedule::Halving {
                lr0: 1e-2,
                lr_min: 1e-8,
                halve_every: 5,
            },
        ];
        for s in &scheds {
            for t in [0u64, 1, 2, 7, 8, 25, 49, 50, 51, 500] {
                assert_eq!(s.lr(t).to_bits(), s.lr(t).to_bits());
                assert!(s.lr(t).is_finite(), "non-finite lr at t={t}");
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Kani mirrors (staged, fishtank-run): the schedule arithmetic is
    // integer-dominated by design — the halving arm is pure bit arithmetic
    // and the cosine arm's only float risk is the single `cos` call on a
    // structurally-bounded [0, PI] argument (the CBMC float model is
    // probed with is_finite asserts, not range asserts, per the house
    // convention). Verus twin: verus-verified/src/schedule.rs.

    #[kani::proof]
    #[kani::unwind(8)]
    fn cosine_lr_at_symbolic_step_is_finite() {
        let t: u64 = kani::any();
        kani::assume(t < 64);
        let s = LrSchedule::Cosine {
            lr0: 1.0,
            lr_min: 1e-4,
            warmup_steps: 8,
            total_steps: 32,
        };
        let lr = s.lr(t);
        assert!(lr.is_finite());
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn halving_lr_at_symbolic_step_is_finite_and_floored() {
        let t: u64 = kani::any();
        kani::assume(t < 256);
        let s = LrSchedule::Halving {
            lr0: 1.0,
            lr_min: 1e-8,
            halve_every: 3,
        };
        let lr = s.lr(t);
        assert!(lr.is_finite());
        assert!(lr >= 0.0);
    }

    #[kani::proof]
    fn halving_factor_is_exact_bits() {
        let k: u64 = kani::any();
        kani::assume(k < 127);
        assert_eq!(halving_factor(k).to_bits(), ((127 - k) as u32) << 23);
    }

    #[kani::proof]
    fn enum_dispatch_all_variants_no_panic() {
        let t: u64 = kani::any();
        let c = LrSchedule::Constant(0.5);
        let cos = LrSchedule::Cosine {
            lr0: 1.0,
            lr_min: 0.0,
            warmup_steps: 4,
            total_steps: 16,
        };
        let h = LrSchedule::Halving {
            lr0: 1.0,
            lr_min: 0.0,
            halve_every: 4,
        };
        assert!(c.lr(t).is_finite());
        assert!(cos.lr(t).is_finite());
        assert!(h.lr(t).is_finite());
    }
}
