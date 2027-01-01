//! f32 RMSNorm — forward reference + hand-written backward.
//!
//! `y = w ⊙ x̂` with `x̂ = x / sqrt(mean(x²) + eps)`. Fixed loop order.

/// Panics on length mismatch; `x` must be non-empty.
pub fn rmsnorm_forward_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), w.len(), "x.len {} != w.len {}", x.len(), w.len());
    assert_eq!(
        x.len(),
        out.len(),
        "x.len {} != out.len {}",
        x.len(),
        out.len()
    );
    assert!(!x.is_empty(), "rmsnorm of empty input");
    let n = x.len() as f32;
    let mut ms = 0.0f32;
    for &xi in x {
        ms += xi * xi;
    }
    ms /= n;
    let s = 1.0f32 / (ms + eps).sqrt();
    for i in 0..x.len() {
        out[i] = w[i] * s * x[i];
    }
}

/// Exact adjoint of [`rmsnorm_forward_f32`]:
/// `d_x_j = s·w_j·d_out_j − (s³·x_j/n)·Σ_i w_i·x_i·d_out_i` and
/// `d_w_i = d_out_i·s·x_i`, with the Σ reduced in ascending index order.
pub fn rmsnorm_backward_f32(
    x: &[f32],
    w: &[f32],
    eps: f32,
    d_out: &[f32],
    d_x: &mut [f32],
    d_w: &mut [f32],
) {
    assert_eq!(x.len(), w.len(), "x.len {} != w.len {}", x.len(), w.len());
    assert_eq!(
        x.len(),
        d_out.len(),
        "x.len {} != d_out.len {}",
        x.len(),
        d_out.len()
    );
    assert_eq!(
        x.len(),
        d_x.len(),
        "x.len {} != d_x.len {}",
        x.len(),
        d_x.len()
    );
    assert_eq!(
        x.len(),
        d_w.len(),
        "x.len {} != d_w.len {}",
        x.len(),
        d_w.len()
    );
    assert!(!x.is_empty(), "rmsnorm of empty input");
    let n = x.len();
    let nf = n as f32;
    let mut ms = 0.0f32;
    for &xi in x {
        ms += xi * xi;
    }
    ms /= nf;
    let s = 1.0f32 / (ms + eps).sqrt();
    let mut dot = 0.0f32;
    for i in 0..n {
        dot += w[i] * x[i] * d_out[i];
    }
    let s3_over_n = s * s * s / nf;
    for i in 0..n {
        d_x[i] = s * w[i] * d_out[i] - s3_over_n * x[i] * dot;
        d_w[i] = d_out[i] * s * x[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_norm_scaled_by_w() {
        let x = [3.0f32, 4.0];
        let w = [2.0f32, 2.0];
        let mut out = vec![0.0f32; 2];
        rmsnorm_forward_f32(&x, &w, 1e-6, &mut out);
        // rms = 5/√2? mean(9,16)=12.5, sqrt≈3.5355 → x̂≈(0.8485,1.1314), y=2x̂
        assert!((out[0] - 2.0 * 3.0 / (12.5f32 + 1e-6).sqrt()).abs() < 1e-5);
        assert!((out[1] - 2.0 * 4.0 / (12.5f32 + 1e-6).sqrt()).abs() < 1e-5);
    }

    #[test]
    fn backward_constant_w_zero_when_x_is_zero() {
        // x = 0 → s = 1/√eps (large), but d_x = s·w·d_out − 0 and d_w = 0.
        let x = [0.0f32, 0.0];
        let w = [1.0f32, 1.0];
        let d_out = [1.0f32, -1.0];
        let mut d_x = vec![0.0f32; 2];
        let mut d_w = vec![0.0f32; 2];
        rmsnorm_backward_f32(&x, &w, 1e-6, &d_out, &mut d_x, &mut d_w);
        let s = 1.0f32 / (1e-6f32).sqrt();
        assert!((d_x[0] - s).abs() < 1e-3);
        assert!((d_x[1] + s).abs() < 1e-3);
        assert_eq!(d_w, vec![0.0f32, 0.0]);
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// f64 finite differences validate the formula (J = ⟨y, d_out⟩,
        /// perturbing x_j — which moves BOTH x̂_j and s — and w_i); the f32
        /// kernel must sit inside the f32 band of the f64 analytic gradient.
        #[test]
        fn backward_matches_finite_differences(
            n in 2usize..=12,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let x: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();
            let w: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();
            let d_out: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();
            let eps = 1e-6f64;

            let j = |x: &[f64], w: &[f64]| -> f64 {
                let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
                let s = 1.0 / (ms + eps).sqrt();
                x.iter()
                    .zip(w)
                    .zip(&d_out)
                    .map(|((&xi, &wi), &di)| wi * s * xi * di)
                    .sum()
            };

            let analytic_d_x: Vec<f64> = {
                let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
                let s = 1.0 / (ms + eps).sqrt();
                let dot: f64 = (0..n).map(|i| w[i] * x[i] * d_out[i]).sum();
                (0..n)
                    .map(|i| s * w[i] * d_out[i] - (s * s * s / n as f64) * x[i] * dot)
                    .collect()
            };
            let analytic_d_w: Vec<f64> = {
                let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
                let s = 1.0 / (ms + eps).sqrt();
                (0..n).map(|i| d_out[i] * s * x[i]).collect()
            };

            let h = 1e-6f64;
            for idx in 0..n {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[idx] += h;
                xm[idx] -= h;
                let fd = (j(&xp, &w) - j(&xm, &w)) / (2.0 * h);
                prop_assert!((fd - analytic_d_x[idx]).abs() <= 1e-6 * (1.0 + analytic_d_x[idx].abs()));
            }
            for idx in 0..n {
                let mut wp = w.clone();
                let mut wm = w.clone();
                wp[idx] += h;
                wm[idx] -= h;
                let fd = (j(&x, &wp) - j(&x, &wm)) / (2.0 * h);
                prop_assert!((fd - analytic_d_w[idx]).abs() <= 1e-6 * (1.0 + analytic_d_w[idx].abs()));
            }

            let x32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
            let w32: Vec<f32> = w.iter().map(|v| *v as f32).collect();
            let d32: Vec<f32> = d_out.iter().map(|v| *v as f32).collect();
            let mut d_x32 = vec![0.0f32; n];
            let mut d_w32 = vec![0.0f32; n];
            rmsnorm_backward_f32(&x32, &w32, eps as f32, &d32, &mut d_x32, &mut d_w32);
            for i in 0..n {
                prop_assert!((d_x32[i] as f64 - analytic_d_x[i]).abs() <= 1e-3 * (1.0 + analytic_d_x[i].abs()));
                prop_assert!((d_w32[i] as f64 - analytic_d_w[i]).abs() <= 1e-4 * (1.0 + analytic_d_w[i].abs()));
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Kani 0.67 checks NaN generation: a raw kani::any::<f32>() yields NaN/Inf
    // bit patterns, so every float draw is bounded to a finite magnitude
    // (tempura's finite-f32 harness pattern). 1e10 keeps every intermediate
    // here finite (worst products <= ~1e20, far under f32::MAX).
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 1.0e10);
        v
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn rmsnorm_forward_backward_bounded_no_panic() {
        const N: usize = 8;
        let mut x = Vec::with_capacity(N);
        let mut w = Vec::with_capacity(N);
        let mut d_out = Vec::with_capacity(N);
        for _ in 0..N {
            x.push(any_bounded_f32());
            w.push(any_bounded_f32());
            d_out.push(any_bounded_f32());
        }
        let mut out = vec![0.0f32; N];
        let mut d_x = vec![0.0f32; N];
        let mut d_w = vec![0.0f32; N];
        rmsnorm_forward_f32(&x, &w, 1e-6, &mut out);
        rmsnorm_backward_f32(&x, &w, 1e-6, &d_out, &mut d_x, &mut d_w);
    }
}
