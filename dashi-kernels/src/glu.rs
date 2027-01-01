//! SiLU-GLU elementwise block — forward + hand-written backward.
//!
//! `out = silu(g) ⊙ u` with `silu(z) = z·σ(z)`. σ and silu are each defined
//! ONCE (the helpers below); forward and backward share them, so the op
//! sequence can never diverge between the two passes. The helpers are
//! public: [`mlgru`](crate::mlgru) shares them (same single-definition
//! discipline across the crate).

pub fn sigmoid_f32(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

pub fn silu_f32(z: f32) -> f32 {
    let s = sigmoid_f32(z);
    z * s
}

/// `silu'(z) = s·(1 + z·(1−s))`, `s = σ(z)` — the one definition the GLU
/// and MLGRU backwards share.
pub fn silu_prime_f32(z: f32) -> f32 {
    let s = sigmoid_f32(z);
    s * (1.0 + z * (1.0 - s))
}

/// `out[i] = silu(g[i]) · u[i]`. Panics on length mismatch.
pub fn silu_glu_forward(g: &[f32], u: &[f32], out: &mut [f32]) {
    assert_eq!(g.len(), u.len(), "g.len {} != u.len {}", g.len(), u.len());
    assert_eq!(
        g.len(),
        out.len(),
        "g.len {} != out.len {}",
        g.len(),
        out.len()
    );
    for i in 0..g.len() {
        out[i] = silu_f32(g[i]) * u[i];
    }
}

/// `d_g = d_out ⊙ u ⊙ silu'(g)` and `d_u = d_out ⊙ silu(g)`, with
/// `silu'(z) = s·(1 + z·(1−s))`, `s = σ(z)` — silu recomputed through the
/// same [`silu_f32`]/[`sigmoid_f32`] helpers as the forward. Panics on
/// length mismatch.
pub fn silu_glu_backward(g: &[f32], u: &[f32], d_out: &[f32], d_g: &mut [f32], d_u: &mut [f32]) {
    assert_eq!(g.len(), u.len(), "g.len {} != u.len {}", g.len(), u.len());
    assert_eq!(
        g.len(),
        d_out.len(),
        "g.len {} != d_out.len {}",
        g.len(),
        d_out.len()
    );
    assert_eq!(
        g.len(),
        d_g.len(),
        "g.len {} != d_g.len {}",
        g.len(),
        d_g.len()
    );
    assert_eq!(
        g.len(),
        d_u.len(),
        "g.len {} != d_u.len {}",
        g.len(),
        d_u.len()
    );
    for i in 0..g.len() {
        let silu_prime = silu_prime_f32(g[i]);
        d_g[i] = d_out[i] * u[i] * silu_prime;
        d_u[i] = d_out[i] * silu_f32(g[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_gate_zeroes_output_regardless_of_up() {
        let g = [0.0f32, 0.0];
        let u = [5.0f32, -7.0];
        let mut out = vec![0.0f32; 2];
        silu_glu_forward(&g, &u, &mut out);
        assert_eq!(out, vec![0.0f32, 0.0]);
    }

    #[test]
    fn known_value() {
        // silu(1) = 1·σ(1) = 0.7310586; out = 0.7310586·2 = 1.4621172
        let g = [1.0f32];
        let u = [2.0f32];
        let mut out = vec![0.0f32; 1];
        silu_glu_forward(&g, &u, &mut out);
        let silu_one = 1.0f32 / (1.0 + (-1.0f32).exp());
        assert!((out[0] - 2.0 * silu_one).abs() < 1e-6);
    }

    #[test]
    fn backward_zero_gate_kills_both_gradients() {
        // silu(0) = 0 and silu'(0) = σ(0)·(1+0) = 0.5.
        let g = [0.0f32];
        let u = [3.0f32];
        let d_out = [2.0f32];
        let mut d_g = vec![0.0f32; 1];
        let mut d_u = vec![0.0f32; 1];
        silu_glu_backward(&g, &u, &d_out, &mut d_g, &mut d_u);
        assert!((d_g[0] - 2.0 * 3.0 * 0.5).abs() < 1e-6);
        assert_eq!(d_u[0], 0.0);
    }

    #[test]
    fn shapes_must_match() {
        let g = vec![1.0f32; 2];
        let u = vec![1.0f32; 2];
        let d_out = vec![1.0f32; 3];
        let mut d_g = vec![0.0f32; 2];
        let mut d_u = vec![0.0f32; 2];
        let result =
            std::panic::catch_unwind(move || silu_glu_backward(&g, &u, &d_out, &mut d_g, &mut d_u));
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    fn sigmoid_f64(z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    fn silu_f64(z: f64) -> f64 {
        let s = sigmoid_f64(z);
        z * s
    }

    proptest! {
        /// Two gates: the f64 analytic backward matches central finite
        /// differences of J = ⟨silu(g) ⊙ u, R⟩ (perturbing g and u), and the
        /// f32 kernel matches the f64 analytic gradient within the f32 band.
        #[test]
        fn backward_matches_finite_differences(
            n in 1usize..=12,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let g: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();
            let u: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();

            let j = |g: &[f64], u: &[f64]| -> f64 {
                let mut acc = 0.0f64;
                for i in 0..n {
                    acc += silu_f64(g[i]) * u[i] * r[i];
                }
                acc
            };

            let analytic_d_g: Vec<f64> = (0..n)
                .map(|i| {
                    let s = sigmoid_f64(g[i]);
                    r[i] * u[i] * (s * (1.0 + g[i] * (1.0 - s)))
                })
                .collect();
            let analytic_d_u: Vec<f64> = (0..n).map(|i| r[i] * silu_f64(g[i])).collect();

            let h = 1e-6f64;
            for idx in 0..n {
                let mut gp = g.clone();
                let mut gm = g.clone();
                gp[idx] += h;
                gm[idx] -= h;
                let fd = (j(&gp, &u) - j(&gm, &u)) / (2.0 * h);
                prop_assert!((fd - analytic_d_g[idx]).abs() <= 1e-6 * (1.0 + analytic_d_g[idx].abs()));
            }
            for idx in 0..n {
                let mut up = u.clone();
                let mut um = u.clone();
                up[idx] += h;
                um[idx] -= h;
                let fd = (j(&g, &up) - j(&g, &um)) / (2.0 * h);
                prop_assert!((fd - analytic_d_u[idx]).abs() <= 1e-6 * (1.0 + analytic_d_u[idx].abs()));
            }

            let g32: Vec<f32> = g.iter().map(|v| *v as f32).collect();
            let u32: Vec<f32> = u.iter().map(|v| *v as f32).collect();
            let r32: Vec<f32> = r.iter().map(|v| *v as f32).collect();
            let mut d_g32 = vec![0.0f32; n];
            let mut d_u32 = vec![0.0f32; n];
            silu_glu_backward(&g32, &u32, &r32, &mut d_g32, &mut d_u32);
            for i in 0..n {
                prop_assert!((d_g32[i] as f64 - analytic_d_g[i]).abs() <= 1e-4 * (1.0 + analytic_d_g[i].abs()));
                prop_assert!((d_u32[i] as f64 - analytic_d_u[i]).abs() <= 1e-4 * (1.0 + analytic_d_u[i].abs()));
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Bounded to 80, not 1e10: silu evaluates exp(-z), which overflows to
    // +Inf for -z > ~88.7; |z| <= 80 keeps exp finite and every intermediate
    // far from the f32 edges.
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 80.0);
        v
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn silu_glu_backward_bounded_no_panic() {
        const N: usize = 8;
        let mut g = Vec::with_capacity(N);
        let mut u = Vec::with_capacity(N);
        let mut d_out = Vec::with_capacity(N);
        for _ in 0..N {
            g.push(any_bounded_f32());
            u.push(any_bounded_f32());
            d_out.push(any_bounded_f32());
        }
        let mut d_g = vec![0.0f32; N];
        let mut d_u = vec![0.0f32; N];
        silu_glu_backward(&g, &u, &d_out, &mut d_g, &mut d_u);
    }
}
