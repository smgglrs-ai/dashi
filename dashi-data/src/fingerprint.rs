//! The host-class fingerprint canary.
//!
//! A fixed battery of libm and kernel calls over pinned inputs, hashed into
//! one u64. Same battery + same host class ⇒ same fingerprint — the
//! EMPIRICAL test that a replay host is numerically equivalent to the
//! recording host (glibc libm and codegen choices differ across hosts;
//! those differences are exactly what shifts f32 bits and breaks
//! bit-replay). The run MANIFEST is the debuggable claim (every host fact
//! spelled out); this fingerprint is the cheap test of the claim. A
//! mismatch means: same-host-class replay is not available, only
//! band-class comparison (the class-seam rule).
//!
//! Determinism of the battery itself: every input is a fixed function of
//! hard-coded seeds (SplitMix64 — the generator IS the spec), every output
//! feeds the hash in a fixed order, and the hash is hand-rolled FNV-1a —
//! zero dependencies, no iteration-order hazards. Two calls on the same
//! host produce the same u64 (gated); the value is NOT pinned in source —
//! it is a property of the HOST, not of the code.

use crate::SplitMix64;
use dashi_kernels::{matmul::matmul_f32, rmsnorm::rmsnorm_forward_f32};

/// FNV-1a, 64-bit — the hash behind both the fingerprint and the manifest's
/// cheap content hashes. Hand-rolled: the manifest and the fingerprint must
/// not grow a dependency, and the offset/basis are part of the format.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fnv1a64_continue(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hash_f32(h: &mut u64, x: f32) {
    *h = fnv1a64_continue(*h, &x.to_bits().to_le_bytes());
}

/// The battery's input seed — part of the fingerprint's identity; changing
/// any battery constant changes every host's fingerprint, so it is frozen.
const BATTERY_SEED: u64 = 0xF11A_E5A1_5EED_0F51;

/// Run the pinned battery and hash the outputs. Pure: no wall-clock, no
/// environment reads — a pure function of (host libm, host codegen).
pub fn host_class_fingerprint() -> u64 {
    let mut h = fnv1a64(b"dashi-host-class-fingerprint-v1");
    libm_sweep(&mut h);
    kernel_ops(&mut h);
    h
}

/// exp / ln / powf / sqrt over recorded values — the libm surface every
/// training step touches (softmax exp, CE ln, AdamW powf/sqrt). Ranges stay
/// inside the numerically boring middle: the point is to detect libm
/// IMPLEMENTATION differences, not edge-case policies.
fn libm_sweep(h: &mut u64) {
    let mut rng = SplitMix64::new(BATTERY_SEED ^ 0x1);
    for _ in 0..256 {
        let x = rng.uniform(-80.0, 160.0);
        hash_f32(h, x.exp());
    }
    let mut rng = SplitMix64::new(BATTERY_SEED ^ 0x2);
    for _ in 0..256 {
        let x = rng.uniform(1e-6, 1e6);
        hash_f32(h, x.ln());
    }
    let mut rng = SplitMix64::new(BATTERY_SEED ^ 0x3);
    for _ in 0..128 {
        let (b, e) = (rng.uniform(0.01, 8.0), rng.uniform(-3.0, 8.0));
        hash_f32(h, b.powf(e));
    }
    let mut rng = SplitMix64::new(BATTERY_SEED ^ 0x4);
    for _ in 0..128 {
        let x = rng.uniform(1e-8, 1e8);
        hash_f32(h, x.sqrt());
    }
}

/// Fixed-dim matmul + RMSNorm over pinned inputs — the compiled-kernel
/// surface (codegen differences: FMA contraction, vectorized reduction
/// order, all show up in f32 bits).
fn kernel_ops(h: &mut u64) {
    const M: usize = 12;
    const K: usize = 16;
    const N: usize = 8;
    let mut rng = SplitMix64::new(BATTERY_SEED ^ 0x5);
    let a: Vec<f32> = (0..M * K).map(|_| rng.uniform(-2.0, 4.0)).collect();
    let b: Vec<f32> = (0..K * N).map(|_| rng.uniform(-2.0, 4.0)).collect();
    let mut out = vec![0.0f32; M * N];
    matmul_f32(M, K, N, &a, &b, &mut out);
    for &x in &out {
        hash_f32(h, x);
    }

    const D: usize = 32;
    let mut rng = SplitMix64::new(BATTERY_SEED ^ 0x6);
    let x: Vec<f32> = (0..D).map(|_| rng.uniform(-3.0, 3.0)).collect();
    let w: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();
    let mut normed = vec![0.0f32; D];
    rmsnorm_forward_f32(&x, &w, 1e-6, &mut normed);
    for &v in &normed {
        hash_f32(h, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The determinism gate: two evaluations on the same host agree — the
    /// fingerprint is a stable property of the host class, not of the call.
    #[test]
    fn fingerprint_is_deterministic_on_this_host() {
        let a = host_class_fingerprint();
        let b = host_class_fingerprint();
        assert_eq!(a, b);
        println!("host_class_fingerprint: {a:#018x}");
    }

    #[test]
    fn fnv1a64_known_vectors_and_input_sensitivity() {
        // FNV-1a 64 reference vectors (the basis/offset are the format).
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x85944171f73967e8);
        // different inputs must differ (a hash that collides on everything
        // would make the fingerprint vacuous)
        assert_ne!(fnv1a64(b"foo"), fnv1a64(b"bar"));
        // continuation composes with the one-shot form
        let whole = fnv1a64(b"hello world");
        let split = fnv1a64_continue(fnv1a64(b"hello "), b"world");
        assert_eq!(whole, split);
    }

    /// The battery is a pure, seed-keyed function of the host: the same
    /// in-process sequence reproduces the fingerprint bit-for-bit (the
    /// hash chains in a fixed order — reordering the sweep would change
    /// the value).
    #[test]
    fn fingerprint_battery_is_seed_pure() {
        let mut h1 = fnv1a64(b"dashi-host-class-fingerprint-v1");
        libm_sweep(&mut h1);
        kernel_ops(&mut h1);
        let mut h2 = fnv1a64(b"dashi-host-class-fingerprint-v1");
        libm_sweep(&mut h2);
        kernel_ops(&mut h2);
        assert_eq!(h1, h2);
        assert_eq!(h1, host_class_fingerprint());
    }
}
