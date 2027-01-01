//! f32 linear layer — forward reference + hand-written backward.
//!
//! `y = W·x` with `w` row-major `[m, k]`. The loop orders are the
//! order-faithful spec: `l` ascending in both reductions, `d_w` written
//! directly (no reduction).

use dashi_kernel_api::{KernelError, TrainableLayer};

/// `y[i] = Σ_l w[i*k+l]·x[l]`, `l` ascending. Panics on shape mismatch.
pub fn linear_forward(m: usize, k: usize, x: &[f32], w: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), k, "x: {} elements, expected k={}", x.len(), k);
    assert_eq!(
        w.len(),
        m * k,
        "w: {} elements, expected {}x{}",
        w.len(),
        m,
        k
    );
    assert_eq!(y.len(), m, "y: {} elements, expected m={}", y.len(), m);
    for i in 0..m {
        let mut acc = 0.0f32;
        for l in 0..k {
            acc += w[i * k + l] * x[l];
        }
        y[i] = acc;
    }
}

/// `d_x[l] = Σ_i w[i*k+l]·d_y[i]` (`i` ascending) and
/// `d_w[i*k+l] = d_y[i]·x[l]` — the exact adjoint of [`linear_forward`].
/// Panics on shape mismatch.
pub fn linear_backward(
    m: usize,
    k: usize,
    x: &[f32],
    w: &[f32],
    d_y: &[f32],
    d_x: &mut [f32],
    d_w: &mut [f32],
) {
    assert_eq!(x.len(), k, "x: {} elements, expected k={}", x.len(), k);
    assert_eq!(
        w.len(),
        m * k,
        "w: {} elements, expected {}x{}",
        w.len(),
        m,
        k
    );
    assert_eq!(
        d_y.len(),
        m,
        "d_y: {} elements, expected m={}",
        d_y.len(),
        m
    );
    assert_eq!(
        d_x.len(),
        k,
        "d_x: {} elements, expected k={}",
        d_x.len(),
        k
    );
    assert_eq!(
        d_w.len(),
        m * k,
        "d_w: {} elements, expected {}x{}",
        d_w.len(),
        m,
        k
    );
    for l in 0..k {
        let mut acc = 0.0f32;
        for i in 0..m {
            acc += w[i * k + l] * d_y[i];
        }
        d_x[l] = acc;
    }
    for i in 0..m {
        for l in 0..k {
            d_w[i * k + l] = d_y[i] * x[l];
        }
    }
}

/// `y = W·x` over a row-major `[m, k]` weight — the `TrainableLayer` face of
/// the free kernels above. Trait methods return shape errors; the free
/// kernels they call assert.
pub struct Linear {
    m: usize,
    k: usize,
    w: Vec<f32>,
}

impl Linear {
    pub fn new(m: usize, k: usize, w: Vec<f32>) -> Self {
        assert_eq!(
            w.len(),
            m * k,
            "w: {} elements, expected {}x{}",
            w.len(),
            m,
            k
        );
        Linear { m, k, w }
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn params(&self) -> &[f32] {
        &self.w
    }

    pub fn params_mut(&mut self) -> &mut [f32] {
        &mut self.w
    }
}

impl TrainableLayer for Linear {
    fn param_count(&self) -> usize {
        self.m * self.k
    }

    fn forward_into(&self, x: &[f32], out: &mut Vec<f32>) -> Result<(), KernelError> {
        if x.len() != self.k {
            return Err(KernelError::Shape {
                expected: self.k,
                got: x.len(),
            });
        }
        out.resize(self.m, 0.0);
        linear_forward(self.m, self.k, x, &self.w, out);
        Ok(())
    }

    fn backward_into(
        &self,
        x: &[f32],
        d_out: &[f32],
        d_input: &mut Vec<f32>,
        d_params: &mut Vec<f32>,
    ) -> Result<(), KernelError> {
        if x.len() != self.k {
            return Err(KernelError::Shape {
                expected: self.k,
                got: x.len(),
            });
        }
        if d_out.len() != self.m {
            return Err(KernelError::Shape {
                expected: self.m,
                got: d_out.len(),
            });
        }
        d_input.resize(self.k, 0.0);
        d_params.resize(self.m * self.k, 0.0);
        linear_backward(self.m, self.k, x, &self.w, d_out, d_input, d_params);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_matrix_copies_x() {
        let lin = Linear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let mut out = Vec::new();
        lin.forward_into(&[5.0, -3.0], &mut out).unwrap();
        assert_eq!(out, vec![5.0, -3.0]);
    }

    #[test]
    fn known_product() {
        // [[1, 2], [3, 4]] · [5, 6] = [17, 39]
        let lin = Linear::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let mut out = Vec::new();
        lin.forward_into(&[5.0, 6.0], &mut out).unwrap();
        assert_eq!(out, vec![17.0, 39.0]);
    }

    #[test]
    fn backward_identity_weight() {
        // W = I: d_x = d_y, d_w = d_y · xᵀ.
        let lin = Linear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let x = [5.0, -3.0];
        let d_out = [1.0, 2.0];
        let mut d_input = Vec::new();
        let mut d_params = Vec::new();
        lin.backward_into(&x, &d_out, &mut d_input, &mut d_params)
            .unwrap();
        assert_eq!(d_input, vec![1.0, 2.0]);
        assert_eq!(d_params, vec![5.0, -3.0, 10.0, -6.0]);
    }

    #[test]
    fn free_kernel_roundtrip_against_matmul() {
        // y = W·x is matmul's b-as-column: pin the op order against matmul_f32.
        let m = 3;
        let k = 4;
        let x = [1.0f32, -2.0, 3.0, 0.5];
        let w = [
            0.5f32, -1.0, 2.0, 0.0, 1.5, 0.25, -0.75, 1.0, 2.0, -2.0, 0.5, 0.5,
        ];
        let mut y = vec![0.0f32; m];
        linear_forward(m, k, &x, &w, &mut y);
        let mut y_mm = vec![0.0f32; m];
        crate::matmul::matmul_f32(m, k, 1, &w, &x, &mut y_mm);
        assert_eq!(y, y_mm);
    }

    #[test]
    fn param_count_is_mk() {
        let lin = Linear::new(3, 4, vec![0.0; 12]);
        assert_eq!(lin.param_count(), 12);
        assert_eq!(lin.params().len(), 12);
    }

    #[test]
    fn trait_shape_errors_not_panics() {
        let lin = Linear::new(2, 3, vec![0.0; 6]);
        let mut out = Vec::new();
        assert_eq!(
            lin.forward_into(&[1.0, 2.0], &mut out),
            Err(KernelError::Shape {
                expected: 3,
                got: 2
            })
        );
        let mut d_input = Vec::new();
        let mut d_params = Vec::new();
        assert_eq!(
            lin.backward_into(&[1.0, 2.0], &[0.0; 2], &mut d_input, &mut d_params),
            Err(KernelError::Shape {
                expected: 3,
                got: 2
            })
        );
        assert_eq!(
            lin.backward_into(&[1.0, 2.0, 3.0], &[0.0], &mut d_input, &mut d_params),
            Err(KernelError::Shape {
                expected: 2,
                got: 1
            })
        );
    }

    #[test]
    fn backward_resizes_preallocated_outputs() {
        let lin = Linear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let mut d_input = vec![9.9, 9.9, 9.9, 9.9];
        let mut d_params = vec![9.9; 2];
        lin.backward_into(&[1.0, 2.0], &[3.0, 4.0], &mut d_input, &mut d_params)
            .unwrap();
        assert_eq!(d_input, vec![3.0, 4.0]);
        assert_eq!(d_params, vec![3.0, 6.0, 4.0, 8.0]);
    }

    #[test]
    fn free_kernel_shapes_must_match() {
        let x = vec![0.0f32; 3];
        let w = vec![0.0f32; 6];
        let d_y = vec![0.0f32; 2];
        let mut d_x = vec![0.0f32; 2];
        let mut d_w = vec![0.0f32; 6];
        let result = std::panic::catch_unwind(move || {
            linear_backward(2, 3, &x, &w, &d_y, &mut d_x, &mut d_w)
        });
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// Two gates: the f64 analytic backward matches central finite
        /// differences of J(θ) = ⟨W·x, d_y⟩ (formula validation), and the f32
        /// kernel matches the f64 analytic gradient within the f32 rounding
        /// band (implementation validation).
        #[test]
        fn backward_matches_finite_differences(
            m in 1..=4usize,
            k in 1..=4usize,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let x: Vec<f64> = (0..k).map(|_| draw(&mut rng)).collect();
            let w: Vec<f64> = (0..m * k).map(|_| draw(&mut rng)).collect();
            let d_y: Vec<f64> = (0..m).map(|_| draw(&mut rng)).collect();

            let j = |x: &[f64], w: &[f64]| -> f64 {
                (0..m)
                    .map(|i| {
                        let mut acc = 0.0f64;
                        for l in 0..k {
                            acc += w[i * k + l] * x[l];
                        }
                        acc
                    })
                    .zip(&d_y)
                    .map(|(y, r)| y * r)
                    .sum()
            };

            let mut d_x64 = vec![0.0f64; k];
            for l in 0..k {
                let mut acc = 0.0f64;
                for i in 0..m {
                    acc += w[i * k + l] * d_y[i];
                }
                d_x64[l] = acc;
            }
            let mut d_w64 = vec![0.0f64; m * k];
            for i in 0..m {
                for l in 0..k {
                    d_w64[i * k + l] = d_y[i] * x[l];
                }
            }

            let h = 1e-6f64;
            for idx in 0..k {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[idx] += h;
                xm[idx] -= h;
                let fd = (j(&xp, &w) - j(&xm, &w)) / (2.0 * h);
                prop_assert!((fd - d_x64[idx]).abs() <= 1e-6 * (1.0 + d_x64[idx].abs()));
            }
            for idx in 0..m * k {
                let mut wp = w.clone();
                let mut wm = w.clone();
                wp[idx] += h;
                wm[idx] -= h;
                let fd = (j(&x, &wp) - j(&x, &wm)) / (2.0 * h);
                prop_assert!((fd - d_w64[idx]).abs() <= 1e-6 * (1.0 + d_w64[idx].abs()));
            }

            let x32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
            let w32: Vec<f32> = w.iter().map(|v| *v as f32).collect();
            let dy32: Vec<f32> = d_y.iter().map(|v| *v as f32).collect();
            let mut d_x32 = vec![0.0f32; k];
            let mut d_w32 = vec![0.0f32; m * k];
            linear_backward(m, k, &x32, &w32, &dy32, &mut d_x32, &mut d_w32);
            for idx in 0..k {
                prop_assert!((d_x32[idx] as f64 - d_x64[idx]).abs() <= 1e-4 * (1.0 + d_x64[idx].abs()));
            }
            for idx in 0..m * k {
                prop_assert!((d_w32[idx] as f64 - d_w64[idx]).abs() <= 1e-4 * (1.0 + d_w64[idx].abs()));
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
    fn linear_backward_bounded_no_panic() {
        const M: usize = 3;
        const K: usize = 4;
        let mut x = Vec::with_capacity(K);
        let mut w = Vec::with_capacity(M * K);
        let mut d_y = Vec::with_capacity(M);
        for _ in 0..K {
            x.push(any_bounded_f32());
        }
        for _ in 0..M * K {
            w.push(any_bounded_f32());
        }
        for _ in 0..M {
            d_y.push(any_bounded_f32());
        }
        let mut d_x = vec![0.0f32; K];
        let mut d_w = vec![0.0f32; M * K];
        linear_backward(M, K, &x, &w, &d_y, &mut d_x, &mut d_w);
    }
}
