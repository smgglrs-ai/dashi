//! `TrainableLayer` wrapper around the rmsnorm free kernels.
//!
//! No new math: [`RmsNormBlock`] is the layer face of
//! [`rmsnorm_forward_f32`]/[`rmsnorm_backward_f32`], adding only the trait's
//! shape-error discipline (KernelError::Shape, never a panic).

use dashi_kernel_api::{KernelError, TrainableLayer};

use crate::rmsnorm::{rmsnorm_backward_f32, rmsnorm_forward_f32};

pub struct RmsNormBlock {
    w: Vec<f32>,
    eps: f32,
}

impl RmsNormBlock {
    pub fn new(w: Vec<f32>, eps: f32) -> Self {
        assert!(!w.is_empty(), "rmsnorm weight must be non-empty");
        RmsNormBlock { w, eps }
    }

    pub fn params(&self) -> &[f32] {
        &self.w
    }

    pub fn params_mut(&mut self) -> &mut [f32] {
        &mut self.w
    }
}

impl TrainableLayer for RmsNormBlock {
    fn param_count(&self) -> usize {
        self.w.len()
    }

    fn forward_into(&self, x: &[f32], out: &mut Vec<f32>) -> Result<(), KernelError> {
        if x.len() != self.w.len() {
            return Err(KernelError::Shape {
                expected: self.w.len(),
                got: x.len(),
            });
        }
        out.resize(self.w.len(), 0.0);
        rmsnorm_forward_f32(x, &self.w, self.eps, out);
        Ok(())
    }

    fn backward_into(
        &self,
        x: &[f32],
        d_out: &[f32],
        d_input: &mut Vec<f32>,
        d_params: &mut Vec<f32>,
    ) -> Result<(), KernelError> {
        if x.len() != self.w.len() {
            return Err(KernelError::Shape {
                expected: self.w.len(),
                got: x.len(),
            });
        }
        if d_out.len() != self.w.len() {
            return Err(KernelError::Shape {
                expected: self.w.len(),
                got: d_out.len(),
            });
        }
        d_input.resize(self.w.len(), 0.0);
        d_params.resize(self.w.len(), 0.0);
        rmsnorm_backward_f32(x, &self.w, self.eps, d_out, d_input, d_params);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trait_forward_matches_free_kernel_bitexact() {
        let x = [3.0f32, 4.0, -1.0];
        let w = [2.0f32, 0.5, 1.5];
        let block = RmsNormBlock::new(w.to_vec(), 1e-6);
        let mut out_trait = Vec::new();
        block.forward_into(&x, &mut out_trait).unwrap();
        let mut out_free = vec![0.0f32; 3];
        rmsnorm_forward_f32(&x, &w, 1e-6, &mut out_free);
        assert_eq!(out_trait, out_free);
    }

    #[test]
    fn trait_backward_matches_free_kernel_bitexact() {
        let x = [3.0f32, 4.0, -1.0];
        let w = [2.0f32, 0.5, 1.5];
        let d_out = [0.1f32, -0.2, 0.3];
        let block = RmsNormBlock::new(w.to_vec(), 1e-6);
        let mut d_input = Vec::new();
        let mut d_params = Vec::new();
        block
            .backward_into(&x, &d_out, &mut d_input, &mut d_params)
            .unwrap();
        let mut d_x_free = vec![0.0f32; 3];
        let mut d_w_free = vec![0.0f32; 3];
        rmsnorm_backward_f32(&x, &w, 1e-6, &d_out, &mut d_x_free, &mut d_w_free);
        assert_eq!(d_input, d_x_free);
        assert_eq!(d_params, d_w_free);
    }

    #[test]
    fn param_count_and_access() {
        let block = RmsNormBlock::new(vec![1.0, 2.0, 3.0], 1e-6);
        assert_eq!(block.param_count(), 3);
        assert_eq!(block.params(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn trait_shape_errors_not_panics() {
        let block = RmsNormBlock::new(vec![1.0, 2.0, 3.0], 1e-6);
        let mut out = Vec::new();
        assert_eq!(
            block.forward_into(&[1.0, 2.0], &mut out),
            Err(KernelError::Shape {
                expected: 3,
                got: 2
            })
        );
        let mut d_input = Vec::new();
        let mut d_params = Vec::new();
        assert_eq!(
            block.backward_into(&[1.0, 2.0], &[0.0; 3], &mut d_input, &mut d_params),
            Err(KernelError::Shape {
                expected: 3,
                got: 2
            })
        );
        assert_eq!(
            block.backward_into(&[1.0, 2.0, 3.0], &[0.0; 2], &mut d_input, &mut d_params),
            Err(KernelError::Shape {
                expected: 3,
                got: 2
            })
        );
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// Two-sided gate THROUGH the trait: f64 central finite differences
        /// of J = ⟨rmsnorm(x, w), d_out⟩ validate the formula (perturbing x,
        /// which moves both x̂ and s, and w); the trait's f32 outputs must sit
        /// in the f32 band of the f64 analytic gradient.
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
            let block = RmsNormBlock::new(w32, eps as f32);
            let mut d_input = Vec::new();
            let mut d_params = Vec::new();
            block.backward_into(&x32, &d32, &mut d_input, &mut d_params).unwrap();
            for i in 0..n {
                prop_assert!((d_input[i] as f64 - analytic_d_x[i]).abs() <= 1e-3 * (1.0 + analytic_d_x[i].abs()));
                prop_assert!((d_params[i] as f64 - analytic_d_w[i]).abs() <= 1e-4 * (1.0 + analytic_d_w[i].abs()));
            }
        }
    }
}
