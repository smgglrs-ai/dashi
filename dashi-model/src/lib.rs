//! # dashi-model — the first end-to-end model
//!
//! [`param_store`] gives every parameter one flat, manifest-addressed `Vec<f32>`
//! — the layout `dp_step` + AdamW consume directly. [`tiny`] wires the gated
//! kernels (attention, linear, RMSNorm, SiLU-GLU, softmax-CE) into a tiny
//! decoder-only LM with a hand-written backward — no autograd, every
//! reduction order fixed and documented. [`train`] drives the loop through
//! the same `dp_step` code path the cluster will use.

pub mod param_store;
pub mod tiny;
pub mod train;
