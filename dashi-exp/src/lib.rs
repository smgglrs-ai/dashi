//! # dashi-exp — the science experiments
//!
//! [`grokking`] is the first experiment: the canonical phase transition
//! (Power et al. 2022) on `(a, b) → (a + b) mod p`, with the full
//! trajectory recorded as a deterministic chronology — every eval point a
//! pure function of the recorded seeds.

pub mod fourier;
pub mod grokking;
pub mod inspect;
pub mod svd;
