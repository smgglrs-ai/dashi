//! # dashi-model — the first end-to-end model
//!
//! [`param_store`] gives every parameter one flat, manifest-addressed `Vec<f32>`
//! — the layout `dp_step` + AdamW consume directly. [`tiny`] wires the gated
//! kernels (attention, linear, RMSNorm, SiLU-GLU, softmax-CE) into a tiny
//! decoder-only LM with a hand-written backward — no autograd, every
//! reduction order fixed and documented. [`train`] drives the loop through
//! the same `dp_step` code path the cluster will use; [`chronology`] and
//! [`checkpoint`] add the experiment-capture layer — the per-step
//! per-position fossil record and the `run-<seed>/` checkpoint layout:
//! DSHK v2 (dense model-only `step-<n>.dshk`, sparse resume-grade
//! `resume-<n>.dshk` with the AdamW moments, and the append-only
//! `chronology.dshl` sidecar the checkpoints reference by range) — with
//! `train_with_capture` as the instrumented driver and
//! `resume_with_capture` for bit-identical continuation; [`manifest`] is
//! the driver-emitted BOM written at launch.

pub mod checkpoint;
pub mod chronology;
pub mod lm;
pub mod manifest;
pub mod param_store;
pub mod tiny;
pub mod tinymlm;
/// The TinyMLM mixer's GPU offload state (dashi #4 M1a — behind
/// `cutile`): the MLGRU t-scan dispatch with the CPU bitexact
/// companions as the always-available fallback.
#[cfg(feature = "cutile")]
pub mod tinymlm_gpu;
pub mod train;
