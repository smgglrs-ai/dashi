//! Softmax cross-entropy, single row — forward + hand-written backward.
//!
//! Stable softmax with a fixed op sequence: `m = max(logits)` (order-free),
//! `s = Σ_i exp(l_i − m)` in ascending `i`. The backward RECOMPUTES `m` and
//! `s` through the same op sequence, so forward and backward can never
//! disagree about the probabilities.

/// `loss = (m − logits[target]) + s.ln()`. Panics on empty logits or a
/// target out of range.
pub fn softmax_ce_forward(logits: &[f32], target: u32, loss: &mut f32) {
    assert!(!logits.is_empty(), "softmax_ce of empty logits");
    assert!(
        (target as usize) < logits.len(),
        "target {} out of range {}",
        target,
        logits.len()
    );
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for &l in logits {
        s += (l - m).exp();
    }
    *loss = (m - logits[target as usize]) + s.ln();
}

/// `d_logits[i] = d_loss · (p_i − (i == target))` with `p_i = exp(l_i − m)/s`
/// recomputed by the same op sequence as the forward. Panics on empty
/// logits, a target out of range, or a `d_logits` length mismatch.
pub fn softmax_ce_backward(logits: &[f32], target: u32, d_loss: f32, d_logits: &mut [f32]) {
    assert!(!logits.is_empty(), "softmax_ce of empty logits");
    assert!(
        (target as usize) < logits.len(),
        "target {} out of range {}",
        target,
        logits.len()
    );
    assert_eq!(
        d_logits.len(),
        logits.len(),
        "d_logits: {} elements, expected {}",
        d_logits.len(),
        logits.len()
    );
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for &l in logits {
        s += (l - m).exp();
    }
    for i in 0..logits.len() {
        let p = (logits[i] - m).exp() / s;
        d_logits[i] = d_loss * (p - if i == target as usize { 1.0 } else { 0.0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_logits_loss_is_ln_n() {
        let mut loss = 0.0f32;
        softmax_ce_forward(&[1.5f32; 4], 2, &mut loss);
        assert!((loss - 4.0f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn uniform_logits_backward_sums_to_zero() {
        let logits = [1.5f32; 4];
        let mut d_logits = vec![0.0f32; 4];
        softmax_ce_backward(&logits, 2, 1.0, &mut d_logits);
        let sum: f32 = d_logits.iter().sum();
        assert!(sum.abs() < 1e-6, "sum {sum}");
        for i in 0..4 {
            let expected = 0.25f32 - if i == 2 { 1.0 } else { 0.0 };
            assert!((d_logits[i] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn two_logit_known_values() {
        let mut loss = 0.0f32;
        softmax_ce_forward(&[0.0f32, 0.0], 0, &mut loss);
        assert!((loss - 2.0f32.ln()).abs() < 1e-6);
        let mut d_logits = vec![0.0f32; 2];
        softmax_ce_backward(&[0.0f32, 0.0], 0, 1.0, &mut d_logits);
        assert!((d_logits[0] + 0.5).abs() < 1e-6);
        assert!((d_logits[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn confident_correct_prediction_has_near_zero_loss() {
        let logits = [10.0f32, 0.0, 0.0];
        let mut loss = 0.0f32;
        softmax_ce_forward(&logits, 0, &mut loss);
        assert!(loss.abs() < 1e-4, "loss {loss}");
    }

    #[test]
    fn d_loss_scales_the_gradient() {
        let logits = [1.0f32, 2.0, 0.5];
        let mut d1 = vec![0.0f32; 3];
        let mut d2 = vec![0.0f32; 3];
        softmax_ce_backward(&logits, 1, 1.0, &mut d1);
        softmax_ce_backward(&logits, 1, -3.5, &mut d2);
        for i in 0..3 {
            assert!((d2[i] + 3.5 * d1[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn target_out_of_range_panics() {
        let mut loss = 0.0f32;
        let result =
            std::panic::catch_unwind(move || softmax_ce_forward(&[1.0f32, 2.0], 2, &mut loss));
        assert!(result.is_err());
    }

    #[test]
    fn backward_shapes_must_match() {
        let logits = vec![1.0f32, 2.0];
        let mut d_logits = vec![0.0f32; 3];
        let result =
            std::panic::catch_unwind(move || softmax_ce_backward(&logits, 0, 1.0, &mut d_logits));
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// Two gates: the f64 analytic gradient `p_i − δ_{i,target}` matches
        /// central finite differences of the loss (d_loss = 1), and the f32
        /// kernel matches the f64 analytic gradient within the f32 band.
        #[test]
        fn backward_matches_finite_differences(
            n in 2usize..=8,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let logits: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();
            let target = (rng.next_u64() % n as u64) as u32;
            let d_loss = 1.0f64;

            let j = |l: &[f64]| -> f64 {
                let m = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut s = 0.0f64;
                for &v in l {
                    s += (v - m).exp();
                }
                (m - l[target as usize]) + s.ln()
            };

            let analytic: Vec<f64> = {
                let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut s = 0.0f64;
                for &v in &logits {
                    s += (v - m).exp();
                }
                (0..n)
                    .map(|i| d_loss * ((logits[i] - m).exp() / s - (i == target as usize) as i32 as f64))
                    .collect()
            };

            let h = 1e-6f64;
            for idx in 0..n {
                let mut lp = logits.clone();
                let mut lm = logits.clone();
                lp[idx] += h;
                lm[idx] -= h;
                let fd = (j(&lp) - j(&lm)) / (2.0 * h);
                prop_assert!((fd - analytic[idx]).abs() <= 1e-6 * (1.0 + analytic[idx].abs()));
            }

            let logits32: Vec<f32> = logits.iter().map(|v| *v as f32).collect();
            let mut d_logits32 = vec![0.0f32; n];
            softmax_ce_backward(&logits32, target, d_loss as f32, &mut d_logits32);
            for i in 0..n {
                prop_assert!((d_logits32[i] as f64 - analytic[i]).abs() <= 1e-4 * (1.0 + analytic[i].abs()));
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Bounded to 40.0 (fishtank-verified, 0/509): CBMC 6.10's expf model
    // returns Inf-class garbage for args below ~-87.34 (126·ln2, where true
    // exp goes subnormal) instead of underflowing to 0 — so the logit
    // spread 2B must keep every exp(l−m) argument >= -87.3: B <= 43.6.
    // Raw kani::any::<f32>() also yields NaN/Inf patterns, excluded here.
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 40.0);
        v
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn softmax_ce_backward_bounded_no_panic() {
        const N: usize = 8;
        let mut logits = Vec::with_capacity(N);
        for _ in 0..N {
            logits.push(any_bounded_f32());
        }
        let target: u32 = kani::any();
        kani::assume((target as usize) < N);
        let d_loss: f32 = any_bounded_f32();
        let mut d_logits = vec![0.0f32; N];
        softmax_ce_backward(&logits, target, d_loss, &mut d_logits);
    }
}
