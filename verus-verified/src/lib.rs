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

#![no_std]

use vstd::prelude::*;

pub mod adamw;
pub mod batcher;
pub mod param_store;
pub mod splitmix64;
