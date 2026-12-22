//! Verus-verified components for dashi
//!
//! This crate re-declares the deterministic core of dashi (dashi-data,
//! dashi-opt, dashi-model) inside verus!{} blocks with formal
//! specifications. Verus proves properties for ALL possible inputs
//! (deductive verification), complementing Kani's bounded model checking
//! which verifies for finite instances.
//!
//! Tier split (tempura's discipline): pure integer/bit arithmetic and
//! struct invariants live here, unbounded; float properties stay in the
//! proptest tier (finite-difference gradient gates), which reasons about
//! IEEE 754 behavior beyond what the SMT float encoding supports.
//!
//! Proof categories:
//!   - Integer/bit arithmetic: splitmix64 (rank bound, generator totality,
//!     the mix bijection), batcher (epoch-wrap modular arithmetic)
//!   - Struct invariants: adamw (shape preservation across step),
//!     param_store (manifest bounds built by from_specs)
//!   - Backward-pass shape algebra (round 2): backward_shapes --
//!     adjoint extents determined by forward shapes for every kernel
//!     (matmul/linear/embedding/rmsnorm/softmax_ce/silu_glu/attention),
//!     index bounds, coverage and injectivity of the row-major index
//!     maps, the attention strided-core extent discipline
//!   - Name-lookup index arithmetic (round 2): view_by_name --
//!     index_of scan bounds/first-match/uniqueness + the
//!     view_by_name/view_at composition

#![no_std]

use vstd::prelude::*;

pub mod adamw;
pub mod backward_shapes;
pub mod batcher;
pub mod param_store;
pub mod schedule;
pub mod splitmix64;
pub mod view_by_name;
