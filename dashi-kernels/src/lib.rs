//! # dashi-kernels — training kernels with hand-written backward passes
//!
//! Reference implementations first (CPU, f32, fixed loop order — the
//! order-faithful spec). Optimized variants follow the tempura discipline:
//! each must be `VerifiedEquivalent` against the reference (DualPipeline
//! style) or bisect-gated. No autograd — every backward here is the product
//! and is gated against finite differences in `proptest`.

pub mod attention;
pub mod embedding;
pub mod glu;
pub mod linear;
pub mod loss;
pub mod matmul;
pub mod mlgru;
pub mod rmsnorm;
pub mod rmsnorm_block;
pub mod ternary;

#[cfg(feature = "cutile")]
pub mod cutile_mlgru;
#[cfg(feature = "cutile")]
pub mod cutile_rung4;
#[cfg(feature = "cutile")]
pub mod cutile_ternary;
