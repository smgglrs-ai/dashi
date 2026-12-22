//! # dashi-opt — deterministic optimizers
//!
//! The update must be bit-reproducible: same (params, grads, state) => same
//! output bits, run after run. The element loop is ascending and the op
//! sequence per element is fixed; there is no parallelism in v1 (an
//! order-preserving parallel split is allowed later only if it preserves
//! the per-element op sequence — each element's update is independent, so
//! element order cannot matter).

use dashi_kernel_api::{KernelError, Optimizer, VerifiedOptimizer};

/// AdamW with bias correction, decoupled weight decay.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step_count: u64,
    m: Vec<f32>,
    v: Vec<f32>,
}

/// The optimizer's resumable state: the moment buffers as exact f32 bits and
/// the applied-step counter. Hyperparameters are NOT part of the state — they
/// belong to the experiment's config (the run manifest records them); resume
/// passes them back in via [`AdamW::from_state`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdamWState {
    pub step_count: u64,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamW {
    pub fn new(param_count: usize, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Self {
        assert!(param_count > 0);
        AdamW {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            m: vec![0.0; param_count],
            v: vec![0.0; param_count],
        }
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// The exact state, cloned — the resume-grade checkpoint stores these
    /// bits verbatim (never f16/lossy: a rounded moment is a new trajectory).
    pub fn state(&self) -> AdamWState {
        AdamWState { step_count: self.step_count, m: self.m.clone(), v: self.v.clone() }
    }

    /// Rebuild an optimizer mid-trajectory: hyperparameters from the run's
    /// config, moments and step counter from a recorded state. The next
    /// `step` produces bit-identical updates to the run that recorded the
    /// state (same inputs → same bits; the bias correction reads
    /// `step_count`, which the state carries).
    pub fn from_state(
        state: AdamWState,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Self {
        assert!(!state.m.is_empty(), "state must carry at least one parameter");
        assert_eq!(state.m.len(), state.v.len(), "moment buffers must be equal-length");
        AdamW {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: state.step_count,
            m: state.m,
            v: state.v,
        }
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [f32], grads: &[f32]) -> Result<(), KernelError> {
        if params.len() != self.m.len() {
            return Err(KernelError::Shape {
                expected: self.m.len(),
                got: params.len(),
            });
        }
        if grads.len() != params.len() {
            return Err(KernelError::Shape {
                expected: params.len(),
                got: grads.len(),
            });
        }
        self.assert_well_formed(params.len());
        self.step_count += 1;
        let t = self.step_count as f32;
        let bc1 = 1.0f32 - self.beta1.powf(t);
        let bc2 = 1.0f32 - self.beta2.powf(t);
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let mhat = self.m[i] / bc1;
            let vhat = self.v[i] / bc2;
            params[i] -= self.lr * (mhat / (vhat.sqrt() + self.eps) + self.weight_decay * params[i]);
        }
        Ok(())
    }
}

impl VerifiedOptimizer for AdamW {
    fn well_formed(&self, param_count: usize) -> bool {
        self.m.len() == param_count && self.v.len() == param_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_correction_first_step_is_signed_gradient() {
        // step 1 from zero state: mhat == g, vhat == g² → the update is
        // -lr·(g/(|g|+eps) + wd·w). With g=1, lr=0.1, wd=0: p ≈ -0.1.
        let mut opt = AdamW::new(1, 0.1, 0.9, 0.999, 1e-8, 0.0);
        let mut p = vec![0.0f32];
        opt.step(&mut p, &[1.0f32]).unwrap();
        assert!((p[0] + 0.1).abs() < 1e-6, "p[0] = {}", p[0]);
        assert_eq!(opt.step_count(), 1);
    }

    #[test]
    fn bit_deterministic_across_runs() {
        let run = || {
            let mut rng = dashi_data::SplitMix64::new(42);
            let mut opt = AdamW::new(4, 0.01, 0.9, 0.999, 1e-8, 0.01);
            let mut p = vec![0.5f32; 4];
            for _ in 0..10 {
                let g: Vec<f32> = (0..4).map(|_| rng.uniform(-1.0, 2.0)).collect();
                opt.step(&mut p, &g).unwrap();
            }
            p
        };
        let a = run();
        let b = run();
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn shape_mismatch_is_an_error_not_a_panic() {
        let mut opt = AdamW::new(2, 0.01, 0.9, 0.999, 1e-8, 0.0);
        let mut p = vec![0.0f32; 2];
        assert!(opt.step(&mut p, &[1.0f32]).is_err());
        assert!(opt.step(&mut p, &[1.0f32, 2.0, 3.0]).is_err());
    }

    /// The resume contract: state → from_state → continued training is
    /// bit-identical to an uninterrupted run (per-element bits AND the step
    /// counter). This is the optimizer's half of the checkpoint resume gate;
    /// the format's half (fresh process, files on disk) lives in dashi-model.
    #[test]
    fn from_state_resume_is_bit_identical_to_uninterrupted() {
        let mut rng = dashi_data::SplitMix64::new(0x5EED_2);
        let grads: Vec<Vec<f32>> =
            (0..20).map(|_| (0..4).map(|_| rng.uniform(-1.0, 2.0)).collect()).collect();

        let plain = {
            let mut opt = AdamW::new(4, 0.01, 0.9, 0.999, 1e-8, 0.01);
            let mut p = vec![0.5f32; 4];
            for g in &grads {
                opt.step(&mut p, g).unwrap();
            }
            (p, opt.step_count())
        };

        let resumed = {
            let mut opt = AdamW::new(4, 0.01, 0.9, 0.999, 1e-8, 0.01);
            let mut p = vec![0.5f32; 4];
            for g in &grads[..7] {
                opt.step(&mut p, g).unwrap();
            }
            // the reload: params and state restored from the recorded values,
            // the optimizer rebuilt from state — then the trajectory continues
            let st = opt.state();
            let p_saved = p.clone();
            opt = AdamW::from_state(st, 0.01, 0.9, 0.999, 1e-8, 0.01);
            p = p_saved;
            for g in &grads[7..] {
                opt.step(&mut p, g).unwrap();
            }
            (p, opt.step_count())
        };

        for (x, y) in plain.0.iter().zip(&resumed.0) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        assert_eq!(plain.1, resumed.1);
    }

    #[test]
    fn state_roundtrip_is_exact_bits() {
        let mut opt = AdamW::new(3, 0.01, 0.9, 0.999, 1e-8, 0.0);
        let mut p = vec![1.0f32; 3];
        for _ in 0..5 {
            opt.step(&mut p, &[0.3, -0.7, 1.1]).unwrap();
        }
        let st = opt.state();
        let rebuilt = AdamW::from_state(st.clone(), 0.01, 0.9, 0.999, 1e-8, 0.0);
        assert_eq!(rebuilt.state(), st);
        assert_eq!(rebuilt.step_count(), opt.step_count());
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
    #[kani::unwind(8)]
    fn adamw_step_bounded_no_panic() {
        const P: usize = 4;
        let mut opt = AdamW::new(P, 0.001, 0.9, 0.999, 1e-8, 0.01);
        let mut params = Vec::with_capacity(P);
        let mut grads = Vec::with_capacity(P);
        for _ in 0..P {
            params.push(any_bounded_f32());
            grads.push(any_bounded_f32());
        }
        opt.step(&mut params, &grads).unwrap();
    }
}
