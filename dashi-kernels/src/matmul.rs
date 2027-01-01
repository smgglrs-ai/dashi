//! f32 matmul — forward reference + hand-written backward.
//!
//! Row-major, `a: [m, k]`, `b: [k, n]`, `out: [m, n]`. The loop orders are
//! the order-faithful spec: any optimized twin must reproduce these
//! reduction orders bit-exactly (tempura's controlled-reduction discipline).

/// `out = a · b`. Panics on shape mismatch.
pub fn matmul_f32(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(
        a.len(),
        m * k,
        "a: {} elements, expected {}x{}",
        a.len(),
        m,
        k
    );
    assert_eq!(
        b.len(),
        k * n,
        "b: {} elements, expected {}x{}",
        b.len(),
        k,
        n
    );
    assert_eq!(
        out.len(),
        m * n,
        "out: {} elements, expected {}x{}",
        out.len(),
        m,
        n
    );
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k {
                acc += a[i * k + l] * b[l * n + j];
            }
            out[i * n + j] = acc;
        }
    }
}

/// `d_a = d_out · bᵀ`, `d_b = aᵀ · d_out` — the exact adjoint of
/// [`matmul_f32`]. Same fixed loop orders.
pub fn matmul_backward_f32(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &[f32],
    d_out: &[f32],
    d_a: &mut [f32],
    d_b: &mut [f32],
) {
    assert_eq!(
        a.len(),
        m * k,
        "a: {} elements, expected {}x{}",
        a.len(),
        m,
        k
    );
    assert_eq!(
        b.len(),
        k * n,
        "b: {} elements, expected {}x{}",
        b.len(),
        k,
        n
    );
    assert_eq!(
        d_out.len(),
        m * n,
        "d_out: {} elements, expected {}x{}",
        d_out.len(),
        m,
        n
    );
    assert_eq!(
        d_a.len(),
        m * k,
        "d_a: {} elements, expected {}x{}",
        d_a.len(),
        m,
        k
    );
    assert_eq!(
        d_b.len(),
        k * n,
        "d_b: {} elements, expected {}x{}",
        d_b.len(),
        k,
        n
    );
    for i in 0..m {
        for l in 0..k {
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += d_out[i * n + j] * b[l * n + j];
            }
            d_a[i * k + l] = acc;
        }
    }
    for l in 0..k {
        for j in 0..n {
            let mut acc = 0.0f32;
            for i in 0..m {
                acc += d_out[i * n + j] * a[i * k + l];
            }
            d_b[l * n + j] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_matrix() {
        let a = [1.0f32, 0.0, 0.0, 1.0];
        let b = [5.0f32, 7.0, -3.0, 2.0];
        let mut out = vec![0.0f32; 4];
        matmul_f32(2, 2, 2, &a, &b, &mut out);
        assert_eq!(out, b.to_vec());
    }

    #[test]
    fn known_product() {
        // [[1, 2], [3, 4]] · [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        let mut out = vec![0.0f32; 4];
        matmul_f32(2, 2, 2, &a, &b, &mut out);
        assert_eq!(out, vec![19.0f32, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn backward_identity_matrices() {
        // With a = b = I: d_a = d_out, d_b = d_out.
        let a = [1.0f32, 0.0, 0.0, 1.0];
        let b = [1.0f32, 0.0, 0.0, 1.0];
        let d_out = [1.0f32, -2.0, 3.0, -4.0];
        let mut d_a = vec![0.0f32; 4];
        let mut d_b = vec![0.0f32; 4];
        matmul_backward_f32(2, 2, 2, &a, &b, &d_out, &mut d_a, &mut d_b);
        assert_eq!(d_a, d_out.to_vec());
        assert_eq!(d_b, d_out.to_vec());
    }

    #[test]
    fn forward_backward_shapes_must_match() {
        let a = vec![0.0f32; 6];
        let b = vec![0.0f32; 6];
        let d_out = vec![0.0f32; 4];
        let mut d_a = vec![0.0f32; 5];
        let mut d_b = vec![0.0f32; 6];
        let result = std::panic::catch_unwind(move || {
            matmul_backward_f32(2, 3, 2, &a, &b, &d_out, &mut d_a, &mut d_b)
        });
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    fn matmul_f64(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for l in 0..k {
                    acc += a[i * k + l] * b[l * n + j];
                }
                out[i * n + j] = acc;
            }
        }
    }

    fn matmul_backward_f64(
        m: usize,
        k: usize,
        n: usize,
        a: &[f64],
        b: &[f64],
        d_out: &[f64],
        d_a: &mut [f64],
        d_b: &mut [f64],
    ) {
        for i in 0..m {
            for l in 0..k {
                let mut acc = 0.0f64;
                for j in 0..n {
                    acc += d_out[i * n + j] * b[l * n + j];
                }
                d_a[i * k + l] = acc;
            }
        }
        for l in 0..k {
            for j in 0..n {
                let mut acc = 0.0f64;
                for i in 0..m {
                    acc += d_out[i * n + j] * a[i * k + l];
                }
                d_b[l * n + j] = acc;
            }
        }
    }

    proptest! {
        /// Two gates: the f64 analytic backward matches central finite
        /// differences of J(θ) = ⟨a·b, r⟩ (formula validation), and the f32
        /// kernel matches the f64 analytic gradient within the f32 rounding
        /// band (implementation validation).
        #[test]
        fn backward_matches_finite_differences(
            m in 1..=4usize,
            k in 1..=4usize,
            n in 1..=3usize,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let a: Vec<f64> = (0..m * k).map(|_| draw(&mut rng)).collect();
            let b: Vec<f64> = (0..k * n).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..m * n).map(|_| draw(&mut rng)).collect();

            let mut c = vec![0.0f64; m * n];
            matmul_f64(m, k, n, &a, &b, &mut c);
            let j = |a: &[f64], b: &[f64]| -> f64 {
                let mut cc = vec![0.0f64; m * n];
                matmul_f64(m, k, n, a, b, &mut cc);
                cc.iter().zip(&r).map(|(x, y)| x * y).sum()
            };

            let mut d_a64 = vec![0.0f64; m * k];
            let mut d_b64 = vec![0.0f64; k * n];
            matmul_backward_f64(m, k, n, &a, &b, &r, &mut d_a64, &mut d_b64);

            let h = 1e-6f64;
            for idx in 0..m * k {
                let mut ap = a.clone();
                let mut am = a.clone();
                ap[idx] += h;
                am[idx] -= h;
                let fd = (j(&ap, &b) - j(&am, &b)) / (2.0 * h);
                prop_assert!((fd - d_a64[idx]).abs() <= 1e-6 * (1.0 + d_a64[idx].abs()));
            }
            for idx in 0..k * n {
                let mut bp = b.clone();
                let mut bm = b.clone();
                bp[idx] += h;
                bm[idx] -= h;
                let fd = (j(&a, &bp) - j(&a, &bm)) / (2.0 * h);
                prop_assert!((fd - d_b64[idx]).abs() <= 1e-6 * (1.0 + d_b64[idx].abs()));
            }

            let a32: Vec<f32> = a.iter().map(|x| *x as f32).collect();
            let b32: Vec<f32> = b.iter().map(|x| *x as f32).collect();
            let r32: Vec<f32> = r.iter().map(|x| *x as f32).collect();
            let mut d_a32 = vec![0.0f32; m * k];
            let mut d_b32 = vec![0.0f32; k * n];
            matmul_backward_f32(m, k, n, &a32, &b32, &r32, &mut d_a32, &mut d_b32);
            for idx in 0..m * k {
                prop_assert!(
                    (d_a32[idx] as f64 - d_a64[idx]).abs() <= 1e-4 * (1.0 + d_a64[idx].abs())
                );
            }
            for idx in 0..k * n {
                prop_assert!(
                    (d_b32[idx] as f64 - d_b64[idx]).abs() <= 1e-4 * (1.0 + d_b64[idx].abs())
                );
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
    fn matmul_forward_bounded_no_panic() {
        const M: usize = 3;
        const K: usize = 4;
        const N: usize = 2;
        let mut a = Vec::with_capacity(M * K);
        let mut b = Vec::with_capacity(K * N);
        for _ in 0..M * K {
            a.push(any_bounded_f32());
        }
        for _ in 0..K * N {
            b.push(any_bounded_f32());
        }
        let mut out = vec![0.0f32; M * N];
        matmul_f32(M, K, N, &a, &b, &mut out);
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn matmul_backward_bounded_no_panic() {
        const M: usize = 3;
        const K: usize = 4;
        const N: usize = 2;
        let mut a = Vec::with_capacity(M * K);
        let mut b = Vec::with_capacity(K * N);
        let mut d_out = Vec::with_capacity(M * N);
        for _ in 0..M * K {
            a.push(any_bounded_f32());
        }
        for _ in 0..K * N {
            b.push(any_bounded_f32());
        }
        for _ in 0..M * N {
            d_out.push(any_bounded_f32());
        }
        let mut d_a = vec![0.0f32; M * K];
        let mut d_b = vec![0.0f32; K * N];
        matmul_backward_f32(M, K, N, &a, &b, &d_out, &mut d_a, &mut d_b);
    }
}
