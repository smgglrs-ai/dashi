//! The MatMul-free Linear Gated Recurrent Unit — forward + hand-written
//! backward through time (arXiv:2406.02528 §6.3.1, the paper's exact form).
//!
//! Per timestep, with input-side pre-activations `a_f, a_c, a_g` (the
//! caller's BitLinear outputs, bias included) and hidden state
//! `h_{t-1}` (`h_{-1} = 0`):
//!
//! ```text
//! f_t = σ(a_f_t)                       (forget gate)
//! c_t = τ(a_c_t)                       (candidate, τ = SiLU)
//! h_t = f_t ⊙ h_{t-1} + (1 − f_t) ⊙ c_t
//! op_t = a_g_t ⊙ σ(h_t)                (the output gate applies HERE in the
//!                                       paper's MLGRU: o'_t = g_t ⊙ σ(h_t))
//! ```
//!
//! σ and SiLU are glu's single-definition helpers — the backward
//! recomputes gate activations through the SAME functions, so every
//! recomputed quantity is bit-identical to the forward's by construction.
//!
//! Fixed loop orders (the order-faithful spec): the forward unrolls t
//! ASCENDING (the natural recurrence order); the backward's state-adjoint
//! chain runs t DESCENDING — the mathematically forced direction, since
//! `d_h_t` receives `f_{t+1}·d_h_{t+1}` from the future — while the
//! caller accumulates parameter gradients over t ascending.
//!
//! Backward (given `d_op_t`, the adjoint of `op_t`), per t descending:
//!
//! ```text
//! d_h_t = d_op_t ⊙ g_t ⊙ σ'(h_t)  +  f_{t+1} ⊙ d_h_{t+1}
//! d_a_f_t = d_h_t ⊙ (h_{t-1} − c_t) ⊙ σ'(a_f_t)
//! d_a_c_t = d_h_t ⊙ (1 − f_t) ⊙ τ'(a_c_t)
//! d_a_g_t = d_op_t ⊙ σ(h_t)
//! ```

use crate::glu::{sigmoid_f32, silu_f32, silu_prime_f32};

/// The recurrence core: `h_out`/`op_out` are row-major `[T][d]`, the
/// pre-activations `a_f`/`a_c`/`a_g` likewise. `h_out[t]` is the
/// POST-UPDATE state (the caller caches it for the backward). Panics on
/// shape mismatch or an empty sequence.
pub fn mlgru_forward(
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h_out: &mut [f32],
    op_out: &mut [f32],
) {
    checked_shape(t_len, d, a_f, a_c, a_g, h_out, op_out);
    let mut h_prev = vec![0.0f32; d];
    for t in 0..t_len {
        for e in 0..d {
            let f = sigmoid_f32(a_f[t * d + e]);
            let c = silu_f32(a_c[t * d + e]);
            let h = f * h_prev[e] + (1.0 - f) * c;
            h_out[t * d + e] = h;
            op_out[t * d + e] = a_g[t * d + e] * sigmoid_f32(h);
            h_prev[e] = h;
        }
    }
}

/// The backward through time: exact adjoint of [`mlgru_forward`] (see the
/// module docs for the equations and the descending-sweep order). `h` is
/// the forward's cached post-update state row-major `[T][d]`; outputs
/// `d_a_f`/`d_a_c`/`d_a_g` are the pre-activation adjoints the caller
/// feeds into the BitLinear backwards. Panics on shape mismatch.
pub fn mlgru_backward(
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h: &[f32],
    d_op: &[f32],
    d_a_f: &mut [f32],
    d_a_c: &mut [f32],
    d_a_g: &mut [f32],
) {
    assert_eq!(
        d_op.len(),
        a_f.len(),
        "d_op {} != a_f {}",
        d_op.len(),
        a_f.len()
    );
    assert_eq!(
        d_a_f.len(),
        a_f.len(),
        "d_a_f {} != a_f {}",
        d_a_f.len(),
        a_f.len()
    );
    assert_eq!(
        d_a_c.len(),
        a_c.len(),
        "d_a_c {} != a_c {}",
        d_a_c.len(),
        a_c.len()
    );
    assert_eq!(
        d_a_g.len(),
        a_g.len(),
        "d_a_g {} != a_g {}",
        d_a_g.len(),
        a_g.len()
    );
    checked_shape(t_len, d, a_f, a_c, a_g, h, d_op);
    let mut dh = vec![0.0f32; d]; // d_h_t once t is reached (descending)
    let mut carry = vec![0.0f32; d]; // f_{t+1} ⊙ d_h_{t+1}, the future's share of d_h_t
    for t in (0..t_len).rev() {
        for e in 0..d {
            let sig_h = sigmoid_f32(h[t * d + e]);
            let sig_h_prime = sig_h * (1.0 - sig_h);
            dh[e] = carry[e] + d_op[t * d + e] * a_g[t * d + e] * sig_h_prime;
        }
        for e in 0..d {
            let f = sigmoid_f32(a_f[t * d + e]);
            let f_prime = f * (1.0 - f);
            let c = silu_f32(a_c[t * d + e]);
            let h_prev = if t == 0 { 0.0 } else { h[(t - 1) * d + e] };
            d_a_f[t * d + e] = dh[e] * (h_prev - c) * f_prime;
            d_a_c[t * d + e] = dh[e] * (1.0 - f) * silu_prime_f32(a_c[t * d + e]);
            carry[e] = dh[e] * f;
        }
        for e in 0..d {
            d_a_g[t * d + e] = d_op[t * d + e] * sigmoid_f32(h[t * d + e]);
        }
    }
}

fn checked_shape(
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h_out: &[f32],
    op_out: &[f32],
) {
    assert!(t_len >= 1, "MLGRU needs at least one timestep");
    assert!(d >= 1, "MLGRU needs d >= 1");
    assert_eq!(
        a_f.len(),
        t_len * d,
        "a_f: {} elements, expected {}x{}",
        a_f.len(),
        t_len,
        d
    );
    assert_eq!(
        a_f.len(),
        a_c.len(),
        "a_f {} != a_c {}",
        a_f.len(),
        a_c.len()
    );
    assert_eq!(
        a_f.len(),
        a_g.len(),
        "a_f {} != a_g {}",
        a_f.len(),
        a_g.len()
    );
    assert_eq!(
        a_f.len(),
        h_out.len(),
        "a_f {} != h_out {}",
        a_f.len(),
        h_out.len()
    );
    assert_eq!(
        a_f.len(),
        op_out.len(),
        "a_f {} != op_out {}",
        a_f.len(),
        op_out.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t1_hand_computed() {
        // a_f = 0 → f = 0.5; a_c = 0 → c = 0; h_0 = 0.5·0 + 0.5·0 = 0;
        // op = a_g·σ(0) = a_g/2
        let a_f = [0.0f32];
        let a_c = [0.0f32];
        let a_g = [4.0f32];
        let mut h = vec![0.0f32; 1];
        let mut op = vec![0.0f32; 1];
        mlgru_forward(1, 1, &a_f, &a_c, &a_g, &mut h, &mut op);
        assert!(h[0].abs() < 1e-7);
        assert!((op[0] - 2.0).abs() < 1e-6, "op {}", op[0]);
    }

    #[test]
    fn saturated_forget_gate_carries_state_and_forgets_input() {
        // f ≡ σ(80) ≈ 1: h_t = h_{t-1} for t ≥ 1 (h_0 = 0 + 0·c = 0), so
        // the state stays at 0 forever — the recurrence is inert.
        const T: usize = 4;
        let a_f = [80.0f32; T];
        let a_c = [1000.0f32; T];
        let a_g = [1.0f32; T];
        let mut h = vec![0.0f32; T];
        let mut op = vec![0.0f32; T];
        mlgru_forward(T, 1, &a_f, &a_c, &a_g, &mut h, &mut op);
        for x in &h {
            assert!(x.abs() < 1e-6, "h {x}");
        }
        // op = 1·σ(0) = 0.5 everywhere
        for x in &op {
            assert!((x - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn state_accumulates_when_forget_gate_open() {
        // f ≡ 0 (a_f = −80): h_t = c_t — the candidate passes through, no
        // memory of h_{t-1}.
        const T: usize = 3;
        let a_f = [-80.0f32; T];
        let a_c = [1.0f32, 2.0f32, 3.0f32];
        let a_g = [0.0f32; T];
        let mut h = vec![0.0f32; T];
        let mut op = vec![0.0f32; T];
        mlgru_forward(T, 1, &a_f, &a_c, &a_g, &mut h, &mut op);
        let silu = |z: f32| silu_f32(z);
        for tt in 0..T {
            assert!(
                (h[tt] - silu(a_c[tt])).abs() < 1e-5,
                "t {tt}: {} vs {}",
                h[tt],
                silu(a_c[tt])
            );
        }
        assert!(op.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn backward_forward_consistency_t1() {
        // T=1: d_h = d_op·g·σ'(h) (no future); with a_f=a_c=0, a_g=1,
        // d_op=1: h=0, σ'(0)=0.25 → d_h=0.25; d_a_f = 0.25·(0−0)·0.25 = 0;
        // d_a_c = 0.25·0.5·silu'(0) = 0.125·0.5 = 0.0625; d_a_g = σ(0) = 0.5
        let a_f = [0.0f32];
        let a_c = [0.0f32];
        let a_g = [1.0f32];
        let mut h = vec![0.0f32; 1];
        let mut op = vec![0.0f32; 1];
        mlgru_forward(1, 1, &a_f, &a_c, &a_g, &mut h, &mut op);
        let d_op = [1.0f32];
        let mut d_a_f = vec![0.0f32; 1];
        let mut d_a_c = vec![0.0f32; 1];
        let mut d_a_g = vec![0.0f32; 1];
        mlgru_backward(
            1, 1, &a_f, &a_c, &a_g, &h, &d_op, &mut d_a_f, &mut d_a_c, &mut d_a_g,
        );
        assert!(d_a_f[0].abs() < 1e-7);
        assert!((d_a_c[0] - 0.0625).abs() < 1e-6, "d_a_c {}", d_a_c[0]);
        assert!((d_a_g[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn forward_and_backward_deterministic() {
        let (t, d) = (5usize, 4usize);
        let mut rng = dashi_data::SplitMix64::new(0x5EED);
        let draw = |rng: &mut dashi_data::SplitMix64| rng.uniform(-2.0, 4.0);
        let a_f: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let a_c: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let a_g: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let d_op: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let mut h1 = vec![0.0f32; t * d];
        let mut op1 = vec![0.0f32; t * d];
        let mut h2 = vec![0.0f32; t * d];
        let mut op2 = vec![0.0f32; t * d];
        mlgru_forward(t, d, &a_f, &a_c, &a_g, &mut h1, &mut op1);
        mlgru_forward(t, d, &a_f, &a_c, &a_g, &mut h2, &mut op2);
        assert_eq!(h1, h2);
        assert_eq!(op1, op2);
        let mut d1 = (
            vec![0.0f32; t * d],
            vec![0.0f32; t * d],
            vec![0.0f32; t * d],
        );
        let mut d2 = (
            vec![0.0f32; t * d],
            vec![0.0f32; t * d],
            vec![0.0f32; t * d],
        );
        mlgru_backward(
            t, d, &a_f, &a_c, &a_g, &h1, &d_op, &mut d1.0, &mut d1.1, &mut d1.2,
        );
        mlgru_backward(
            t, d, &a_f, &a_c, &a_g, &h1, &d_op, &mut d2.0, &mut d2.1, &mut d2.2,
        );
        assert_eq!(d1.0, d2.0);
        assert_eq!(d1.1, d2.1);
        assert_eq!(d1.2, d2.2);
        assert!(d1.0.iter().chain(&d1.1).chain(&d1.2).all(|x| x.is_finite()));
    }

    #[test]
    fn shapes_must_match() {
        let a_f = [0.0f32; 4];
        let a_c = [0.0f32; 4];
        let a_g = [0.0f32; 3];
        let mut h = vec![0.0f32; 4];
        let mut op = vec![0.0f32; 4];
        let result = std::panic::catch_unwind(move || {
            mlgru_forward(4, 1, &a_f, &a_c, &a_g, &mut h, &mut op)
        });
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The BPTT formula gate: two-sided finite differences of
        /// J = Σ_t ⟨op_t, r_t⟩ w.r.t. every element of a_f/a_c/a_g (f64
        /// formula validation at 1e-6; the f32 kernel in the f32 band).
        /// This is the gate that catches a crossed wire in the d_h chain —
        /// the future share f_{t+1}·d_h_{t+1} — which pointwise checks
        /// cannot see.
        #[test]
        fn backward_matches_finite_differences(
            t in 1usize..=6,
            d in 1usize..=5,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let a_f: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let a_c: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let a_g: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();

            let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
            let silu = |z: f64| { let s = sig(z); z * s };
            let j = |a_f: &[f64], a_c: &[f64], a_g: &[f64]| -> f64 {
                let mut h_prev = vec![0.0f64; d];
                let mut total = 0.0f64;
                for tt in 0..t {
                    for e in 0..d {
                        let f = sig(a_f[tt * d + e]);
                        let c = silu(a_c[tt * d + e]);
                        let h = f * h_prev[e] + (1.0 - f) * c;
                        total += a_g[tt * d + e] * sig(h) * r[tt * d + e];
                        h_prev[e] = h;
                    }
                }
                total
            };

            let f32s = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
            let a_f32 = f32s(&a_f);
            let a_c32 = f32s(&a_c);
            let a_g32 = f32s(&a_g);
            let r32 = f32s(&r);
            let mut h = vec![0.0f32; t * d];
            let mut op = vec![0.0f32; t * d];
            mlgru_forward(t, d, &a_f32, &a_c32, &a_g32, &mut h, &mut op);
            let mut d_a_f = vec![0.0f32; t * d];
            let mut d_a_c = vec![0.0f32; t * d];
            let mut d_a_g = vec![0.0f32; t * d];
            mlgru_backward(t, d, &a_f32, &a_c32, &a_g32, &h, &r32, &mut d_a_f, &mut d_a_c, &mut d_a_g);

            let h = 1e-6f64;
            for (name, which, kernel) in [
                ("a_f", 0usize, &d_a_f[..]),
                ("a_c", 1, &d_a_c[..]),
                ("a_g", 2, &d_a_g[..]),
            ] {
                for idx in 0..t * d {
                    let pert = |src: &[f64], delta: f64| -> Vec<f64> {
                        let mut v = src.to_vec();
                        v[idx] += delta;
                        v
                    };
                    let fd = match which {
                        0 => (j(&pert(&a_f, h), &a_c, &a_g) - j(&pert(&a_f, -h), &a_c, &a_g)) / (2.0 * h),
                        1 => (j(&a_f, &pert(&a_c, h), &a_g) - j(&a_f, &pert(&a_c, -h), &a_g)) / (2.0 * h),
                        _ => (j(&a_f, &a_c, &pert(&a_g, h)) - j(&a_f, &a_c, &pert(&a_g, -h))) / (2.0 * h),
                    };
                    let g32 = kernel[idx] as f64;
                    prop_assert!(
                        (fd - g32).abs() <= 1e-4 * (1.0 + fd.abs()),
                        "{name}[{idx}]: fd {fd} vs kernel {g32}"
                    );
                }
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // σ/silu evaluate exp(-z): overflow class B=80 (glu's pinned bound —
    // exp(80) is finite, exp of anything larger is not).
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 80.0);
        v
    }

    /// Forward + backward through the recurrence for ANY bounded
    /// pre-activations: no panic, every intermediate finite (|h| bounded
    /// by T·max|c| — linear growth, far from overflow at these dims).
    #[kani::proof]
    // Measured bound (2026-12-23 window): unwind(8) and (20) FAIL on the
    // 16-iteration setup loops + the T*D recurrence unwinding; (84)
    // verifies (0/810 checks, 4108s x86 under CaDiCaL). Do not lower
    // without re-verifying.
    #[kani::unwind(84)]
    fn mlgru_forward_backward_bounded_no_panic() {
        const T: usize = 4;
        const D: usize = 4;
        let mut a_f = Vec::with_capacity(T * D);
        let mut a_c = Vec::with_capacity(T * D);
        let mut a_g = Vec::with_capacity(T * D);
        let mut d_op = Vec::with_capacity(T * D);
        for _ in 0..T * D {
            a_f.push(any_bounded_f32());
            a_c.push(any_bounded_f32());
            a_g.push(any_bounded_f32());
            d_op.push(any_bounded_f32());
        }
        let mut h = vec![0.0f32; T * D];
        let mut op = vec![0.0f32; T * D];
        mlgru_forward(T, D, &a_f, &a_c, &a_g, &mut h, &mut op);
        let mut d_a_f = vec![0.0f32; T * D];
        let mut d_a_c = vec![0.0f32; T * D];
        let mut d_a_g = vec![0.0f32; T * D];
        mlgru_backward(
            T, D, &a_f, &a_c, &a_g, &h, &d_op, &mut d_a_f, &mut d_a_c, &mut d_a_g,
        );
        for x in h
            .iter()
            .chain(&op)
            .chain(&d_a_f)
            .chain(&d_a_c)
            .chain(&d_a_g)
        {
            assert!(x.is_finite());
        }
    }
}
