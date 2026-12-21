//! # dashi-kernel-api — traits only, zero impls (the verification contract)
//!
//! dashi's mirror of tempura's kernel-api discipline: the trainer is generic
//! over kernels, optimizers and collectives, and every trait here is a
//! contract that Kani/Verus harnesses and finite-difference gates hold
//! implementations to. Training adds what inference never needed:
//! `backward` is part of the contract, and `GradientCombine` pins the
//! distributed collective's determinism.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    Shape { expected: usize, got: usize },
    Transport(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationTier {
    Compiled,
    Tested,
    Proven,
}

/// Order-faithful cross-rank gradient combination (the DP allreduce).
///
/// Contract: after `combine` returns, EVERY rank's `grads` holds the same
/// bit-pattern — the element-wise sum of all ranks' local gradients in the
/// collective's FIXED reduction order (the tp-ring spec), independent of
/// message timing. World size is part of the experiment's identity:
/// changing it changes the sum's rounding, never its determinism.
pub trait GradientCombine {
    fn combine(&mut self, grads: &mut [f32]) -> Result<(), KernelError>;
}

/// Deterministic parameter update.
///
/// Contract: same (params, grads, optimizer state) => same output bits, run
/// after run; the element loop order is fixed by the implementation.
pub trait Optimizer {
    fn step(&mut self, params: &mut [f32], grads: &[f32]) -> Result<(), KernelError>;
}

/// One differentiable block: forward + hand-written backward. dashi has no
/// autograd — the backward IS the product, gated against finite differences
/// and a fixed-order reference.
pub trait TrainableLayer {
    fn param_count(&self) -> usize;

    fn forward_into(&self, x: &[f32], out: &mut Vec<f32>) -> Result<(), KernelError>;

    /// `d_out` is the upstream gradient (w.r.t. this layer's output); writes
    /// `d_input` (w.r.t. `x`) and `d_params` (w.r.t. the layer's
    /// parameters), both in fixed reduction order.
    fn backward_into(
        &self,
        x: &[f32],
        d_out: &[f32],
        d_input: &mut Vec<f32>,
        d_params: &mut Vec<f32>,
    ) -> Result<(), KernelError>;
}

/// Well-formedness contract for optimizers (tempura's `Verified*` pattern:
/// the same spec implemented by real structs and, later, the Verus crate).
pub trait VerifiedOptimizer: Optimizer {
    fn well_formed(&self, param_count: usize) -> bool;

    fn assert_well_formed(&self, param_count: usize) {
        debug_assert!(self.well_formed(param_count));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct IdentityCombine;

    impl GradientCombine for IdentityCombine {
        fn combine(&mut self, _grads: &mut [f32]) -> Result<(), KernelError> {
            Ok(())
        }
    }

    struct ConstantOpt;

    impl Optimizer for ConstantOpt {
        fn step(&mut self, params: &mut [f32], grads: &[f32]) -> Result<(), KernelError> {
            if params.len() != grads.len() {
                return Err(KernelError::Shape {
                    expected: params.len(),
                    got: grads.len(),
                });
            }
            for p in params.iter_mut() {
                *p -= 1.0;
            }
            Ok(())
        }
    }

    impl VerifiedOptimizer for ConstantOpt {
        fn well_formed(&self, _param_count: usize) -> bool {
            true
        }
    }

    #[test]
    fn traits_compose() {
        let mut combine = IdentityCombine;
        let mut opt = ConstantOpt;
        let mut params = vec![0.0f32, 1.0];
        let mut grads = vec![2.0f32, 3.0];
        combine.combine(&mut grads).unwrap();
        opt.step(&mut params, &grads).unwrap();
        opt.assert_well_formed(params.len());
        assert_eq!(params, vec![-1.0f32, 0.0]);
        assert_eq!(grads, vec![2.0f32, 3.0]);
    }
}
