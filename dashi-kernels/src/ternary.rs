//! Ternary ({-1, 0, +1}) weight quantization + accumulation — the
//! MatMul-free dense layer (arXiv:2406.02528 §6.1, BitNet b1.58 absmean).
//!
//! The paper's Algorithm 1 `weight_quant` (and the reference
//! `mmfreelm.ops.fusedbitnet.weight_quant`): training carries LATENT
//! full-precision weights; every forward quantizes them per-tensor by
//! absmean scaling,
//!
//! ```text
//! scale = mean(|W|)            (clamped to >= 1e-5, the reference's guard)
//! code  = clamp(round(W/scale), -1, +1)      effective weight = code·scale
//! ```
//!
//! so the weight path is the decidable {-1, 0, +1} arithmetic: the
//! "matmul" y = x·W̃ becomes add/sub/skip accumulation. Gradients reach
//! the latent weights through the straight-through estimator (STE) — the
//! surrogate that treats round+clamp as the identity in backward (the
//! reference backward: `dW = dYᵀ·X_normed`, input gradient through the
//! QUANTIZED weights). The STE is a definition, not the true derivative
//! (the true one is 0 a.e.); it is validated downstream — every adjoint
//! AROUND the fixed codes is exact, gated by finite differences on the
//! non-latent parameters.
//!
//! Rounding: `f32::round` (half away from zero). torch's `round` is
//! half-to-even — a documented divergence, exact-tie cases only.
//!
//! Fixed op order (the order-faithful spec): the absmean reduces
//! ascending; the accumulate is a single j-ascending pass (the product
//! form of add/sub/skip — see [`ternary_accumulate`] for the
//! bit-identity argument); the scale multiplies the accumulated sum ONCE
//! (factored form — pinned; differs in rounding from scaling each term).

/// Quantize `latent` into per-tensor (`scale`, `codes`) — the paper's
/// `weight_quant`. `codes.len() == latent.len()` (row-major when the
/// caller views the parameter as a matrix). Panics on length mismatch or
/// an empty latent.
pub fn ternarize(latent: &[f32], scale: &mut f32, codes: &mut [i8]) {
    assert!(!latent.is_empty(), "ternarize of an empty latent weight");
    assert_eq!(
        latent.len(),
        codes.len(),
        "latent {} != codes {}",
        latent.len(),
        codes.len()
    );
    let mut abs_sum = 0.0f32;
    for &w in latent {
        abs_sum += w.abs();
    }
    let mean = abs_sum / latent.len() as f32;
    // the reference clamps the mean away from zero before the reciprocal
    *scale = if mean < 1e-5 { 1e-5 } else { mean };
    for i in 0..latent.len() {
        let c = (latent[i] / *scale).round();
        let c = if c > 1.0 {
            1.0
        } else if c < -1.0 {
            -1.0
        } else {
            c
        };
        codes[i] = c as i8;
    }
}

/// `out[i] = scale · Σ_j code[i,j]·x[j]` — the ternary accumulate, one
/// j-ascending pass per row, the scale applied once. `codes` is row-major
/// `[n, k]`. Panics on shape mismatch.
///
/// The product form (`acc += code·x[j]`, code ∈ {-1, 0, +1}) is
/// BIT-IDENTICAL to the literal add/sub/skip accumulation for every
/// FINITE input: ±1 multipliers are exact sign flips, a 0-code product is
/// ±0 whose addition never changes the accumulator's bits. A NaN `x[j]`
/// would propagate through a 0-code product where add/sub/skip would
/// skip it — unreachable here (every upstream op is finite-by-construction
/// and the Kani harness pins finiteness). This mirrors the paper's own
/// reference implementation (`F.linear` on the quantized weight); the
/// add/sub/skip form is the ternary-HARDWARE realization (the paper's
/// FPGA/Loihi units), and the scalar select form remains the
/// order-faithful spec this kernel's reduction order implements.
pub fn ternary_accumulate(k: usize, x: &[f32], codes: &[i8], scale: f32, out: &mut [f32]) {
    let n = out.len();
    assert_eq!(x.len(), k, "x: {} elements, expected k={}", x.len(), k);
    assert_eq!(
        codes.len(),
        n * k,
        "codes: {} elements, expected {}x{}",
        codes.len(),
        n,
        k
    );
    for i in 0..n {
        let mut acc = 0.0f32;
        let row = &codes[i * k..(i + 1) * k];
        for j in 0..k {
            acc += row[j] as f32 * x[j];
        }
        out[i] = scale * acc;
    }
}

/// The transpose accumulate: `d_x[j] = scale · Σ_i code[i,j]·d_y[i]` —
/// the input adjoint of [`ternary_accumulate`], one i-ascending pass per
/// column through the SAME codes (the forward's quantized weights —
/// bit-identity discipline). `codes` is row-major `[n, k]`. Panics on
/// shape mismatch.
///
/// Restructured to a ROW-major walk (i outer, j inner) for cache: per
/// column j the adds still run i-ascending — the exact chain of the
/// column form — so the output is bit-identical (gated bit-exact in the
/// tests). Product form as in [`ternary_accumulate`].
pub fn ternary_accumulate_transpose(
    n: usize,
    k: usize,
    d_y: &[f32],
    codes: &[i8],
    scale: f32,
    d_x: &mut [f32],
) {
    assert_eq!(
        d_y.len(),
        n,
        "d_y: {} elements, expected n={}",
        d_y.len(),
        n
    );
    assert_eq!(
        codes.len(),
        n * k,
        "codes: {} elements, expected {}x{}",
        codes.len(),
        n,
        k
    );
    assert_eq!(
        d_x.len(),
        k,
        "d_x: {} elements, expected k={}",
        d_x.len(),
        k
    );
    for j in 0..k {
        d_x[j] = 0.0;
    }
    for i in 0..n {
        let dy = d_y[i];
        let row = &codes[i * k..(i + 1) * k];
        for j in 0..k {
            d_x[j] += row[j] as f32 * dy;
        }
    }
    for j in 0..k {
        d_x[j] *= scale;
    }
}

/// The STE weight gradient: `d_latent[i,j] = d_y[i]·x_normed[j]` — the
/// adjoint of the linear map as if the quantizer were the identity (the
/// reference backward's `dW = dYᵀ·X_normed`). WRITES (not accumulates);
/// the caller accumulates over timesteps/positions in their fixed order.
/// `d_latent` is row-major `[m, k]`. Panics on shape mismatch.
pub fn ternary_weight_grad(m: usize, k: usize, d_y: &[f32], x: &[f32], d_latent: &mut [f32]) {
    assert_eq!(
        d_y.len(),
        m,
        "d_y: {} elements, expected m={}",
        d_y.len(),
        m
    );
    assert_eq!(x.len(), k, "x: {} elements, expected k={}", x.len(), k);
    assert_eq!(
        d_latent.len(),
        m * k,
        "d_latent: {} elements, expected {}x{}",
        d_latent.len(),
        m,
        k
    );
    for i in 0..m {
        for j in 0..k {
            d_latent[i * k + j] = d_y[i] * x[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_absmean_codes() {
        let latent = [0.1f32, -0.05, 0.3, -0.4];
        let mut scale = 0.0f32;
        let mut codes = [0i8; 4];
        ternarize(&latent, &mut scale, &mut codes);
        // mean|W| = 0.2125; w/scale = (0.47, -0.24, 1.41, -1.88) → (0, 0, 1, -1)
        assert!((scale - 0.2125).abs() < 1e-6, "scale {scale}");
        assert_eq!(codes, [0, 0, 1, -1]);
    }

    #[test]
    fn codes_always_ternary_and_zero_latent_stays_zero() {
        let mut rng = dashi_data::SplitMix64::new(0x7E3);
        for _ in 0..64 {
            let latent: Vec<f32> = (0..37).map(|_| rng.uniform(-1.0, 2.0)).collect();
            let mut scale = 0.0f32;
            let mut codes = vec![0i8; latent.len()];
            ternarize(&latent, &mut scale, &mut codes);
            assert!(scale >= 1e-5);
            assert!(codes.iter().all(|&c| c == -1 || c == 0 || c == 1));
            // effective weight is code·scale — round-trips the latent up to
            // the quantizer's grid
            for i in 0..latent.len() {
                let eff = codes[i] as f32 * scale;
                assert!(
                    (eff - latent[i]).abs() <= 1.5 * scale + 1e-6,
                    "element {i}: {eff} vs {}",
                    latent[i]
                );
            }
        }
        let zero = [0.0f32; 8];
        let mut scale = 0.0f32;
        let mut codes = [0i8; 8];
        ternarize(&zero, &mut scale, &mut codes);
        assert!((scale - 1e-5).abs() < 1e-12);
        assert!(codes.iter().all(|&c| c == 0));
    }

    #[test]
    fn accumulate_known_value() {
        let x = [1.0f32, 2.0, 3.0];
        let codes = [1i8, 0, -1];
        let mut out = vec![0.0f32; 1];
        ternary_accumulate(3, &x, &codes, 2.0, &mut out);
        assert_eq!(out[0], 2.0 * (1.0 - 3.0));
    }

    #[test]
    fn accumulate_matches_dequantized_linear_up_to_factored_scale() {
        let mut rng = dashi_data::SplitMix64::new(0x5CA1E);
        for (n, k) in [(1usize, 1usize), (3, 5), (8, 4)] {
            let latent: Vec<f32> = (0..n * k)
                .map(|_| rng.uniform(-0.5, 100.0) as f32)
                .collect();
            let x: Vec<f32> = (0..k).map(|_| rng.uniform(-2.0, 100.0) as f32).collect();
            let mut scale = 0.0f32;
            let mut codes = vec![0i8; n * k];
            ternarize(&latent, &mut scale, &mut codes);
            let mut out = vec![0.0f32; n];
            ternary_accumulate(k, &x, &codes, scale, &mut out);
            // the factored form is the spec; per-term scaling agrees up to
            // one f32 rounding per row
            for i in 0..n {
                let mut want = 0.0f32;
                for j in 0..k {
                    want += (codes[i * k + j] as f32 * scale) * x[j];
                }
                assert!(
                    (out[i] - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "({n}x{k}) row {i}: {} vs {want}",
                    out[i]
                );
            }
            // and vs the plain linear kernel on the dequantized weight
            let dequant: Vec<f32> = codes.iter().map(|&c| c as f32 * scale).collect();
            let mut lin = vec![0.0f32; n];
            crate::linear::linear_forward(n, k, &x, &dequant, &mut lin);
            for i in 0..n {
                assert!(
                    (out[i] - lin[i]).abs() <= 1e-5 * (1.0 + lin[i].abs()),
                    "({n}x{k}) row {i}: {} vs linear {}",
                    out[i],
                    lin[i]
                );
            }
        }
    }

    #[test]
    fn transpose_is_the_exact_adjoint_of_accumulate() {
        // J = <accumulate(x), r>: dJ/dx[j] = scale·Σ_i code[i,j]·r[i] — the
        // transpose kernel reproduces it BIT-EXACTLY (same reduction form).
        let mut rng = dashi_data::SplitMix64::new(0xAD1);
        let (n, k) = (5usize, 3usize);
        let latent: Vec<f32> = (0..n * k)
            .map(|_| rng.uniform(-1.0, 100.0) as f32)
            .collect();
        let x: Vec<f32> = (0..k).map(|_| rng.uniform(-2.0, 100.0) as f32).collect();
        let r: Vec<f32> = (0..n).map(|_| rng.uniform(-1.0, 100.0) as f32).collect();
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; n * k];
        ternarize(&latent, &mut scale, &mut codes);
        let mut out = vec![0.0f32; n];
        ternary_accumulate(k, &x, &codes, scale, &mut out);
        let mut d_x = vec![0.0f32; k];
        ternary_accumulate_transpose(n, k, &r, &codes, scale, &mut d_x);
        for j in 0..k {
            let mut want = 0.0f64;
            for i in 0..n {
                want += (codes[i * k + j] as i64 as f64) * r[i] as f64;
            }
            let want = (want * scale as f64) as f32;
            assert_eq!(d_x[j].to_bits(), want.to_bits(), "column {j}");
        }
    }

    #[test]
    fn ste_weight_grad_is_the_outer_product() {
        let d_y = [2.0f32, -3.0];
        let x = [0.5f32, 1.5, -0.25];
        let mut d_latent = vec![0.0f32; 6];
        ternary_weight_grad(2, 3, &d_y, &x, &mut d_latent);
        assert_eq!(d_latent, vec![1.0, 3.0, -0.5, -1.5, -4.5, 0.75]);
    }

    #[test]
    fn shapes_must_match() {
        let latent = vec![1.0f32; 4];
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; 3];
        let result = std::panic::catch_unwind(move || ternarize(&latent, &mut scale, &mut codes));
        assert!(result.is_err());

        let x = vec![1.0f32; 3];
        let codes = vec![1i8; 4];
        let mut out = vec![0.0f32; 2];
        let result =
            std::panic::catch_unwind(move || ternary_accumulate(3, &x, &codes, 1.0, &mut out));
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The linear kernels are exact adjoints of each other: two-sided
        /// finite differences of J = ⟨accumulate(x; codes, scale), r⟩ w.r.t.
        /// x (f64 formula validation at 1e-6 — the map is linear, so FD is
        /// essentially exact), and the f32 kernel in the f32 band.
        #[test]
        fn transpose_matches_finite_differences(
            n in 1usize..=8,
            k in 1usize..=8,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let latent: Vec<f64> = (0..n * k).map(|_| draw(&mut rng)).collect();
            let x: Vec<f64> = (0..k).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();

            let latent32: Vec<f32> = latent.iter().map(|&v| v as f32).collect();
            let mut scale = 0.0f32;
            let mut codes = vec![0i8; n * k];
            ternarize(&latent32, &mut scale, &mut codes);
            let scale = scale as f64;
            let cf = |i: usize, j: usize| codes[i * k + j] as i64 as f64;

            let j = |x: &[f64]| -> f64 {
                let mut acc = 0.0f64;
                for i in 0..n {
                    let mut row = 0.0f64;
                    for jj in 0..k {
                        row += cf(i, jj) * x[jj];
                    }
                    acc += scale * row * r[i];
                }
                acc
            };

            let analytic: Vec<f64> = (0..k)
                .map(|jj| {
                    let mut acc = 0.0f64;
                    for i in 0..n {
                        acc += cf(i, jj) * r[i];
                    }
                    scale * acc
                })
                .collect();

            let h = 1e-6f64;
            for idx in 0..k {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[idx] += h;
                xm[idx] -= h;
                let fd = (j(&xp) - j(&xm)) / (2.0 * h);
                prop_assert!((fd - analytic[idx]).abs() <= 1e-6 * (1.0 + analytic[idx].abs()));
            }

            let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
            let mut d_x32 = vec![0.0f32; k];
            ternary_accumulate_transpose(n, k, &r32, &codes, scale as f32, &mut d_x32);
            for idx in 0..k {
                prop_assert!((d_x32[idx] as f64 - analytic[idx]).abs() <= 1e-4 * (1.0 + analytic[idx].abs()));
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // The decidable weight path: pure arithmetic + round + clamp, no
    // transcendentals — the generous bound only keeps the absmean sum far
    // from overflow (N·bound << f32::MAX).
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 1.0e10);
        v
    }

    /// For ANY bounded latent weight: no panic, the scale is the clamped
    /// absmean, and every code lands in {-1, 0, +1} — the integer-decidable
    /// invariant of the whole MatMul-free weight path.
    #[kani::proof]
    #[kani::unwind(12)]
    fn ternarize_codes_ternary_and_scale_clamped() {
        const N: usize = 8;
        let mut latent = Vec::with_capacity(N);
        for _ in 0..N {
            latent.push(any_bounded_f32());
        }
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; N];
        ternarize(&latent, &mut scale, &mut codes);
        assert!(scale >= 1e-5);
        for &c in &codes {
            assert!(c == -1 || c == 0 || c == 1);
        }
    }

    /// The accumulate stays finite and in bounds for ANY bounded inputs and
    /// ANY ternary codes (codes drawn from the ternary set directly — the
    /// integers are the trusted alphabet).
    #[kani::proof]
    // Measured bound (2026-12-23 fishtank+a772 window): unwind(8) FAILS on the
    // 16-iteration setup loops (unwinding assertion); 20 verifies in 28s/39s
    // x86/aarch64. Do not lower without re-verifying.
    #[kani::unwind(20)]
    fn ternary_accumulate_bounded_no_panic() {
        const N: usize = 4;
        const K: usize = 4;
        let mut x = Vec::with_capacity(K);
        for _ in 0..K {
            x.push(any_bounded_f32());
        }
        let mut codes = Vec::with_capacity(N * K);
        for _ in 0..N * K {
            let c: i8 = kani::any();
            kani::assume(c == -1 || c == 0 || c == 1);
            codes.push(c);
        }
        let scale = any_bounded_f32();
        let mut out = vec![0.0f32; N];
        ternary_accumulate(K, &x, &codes, scale, &mut out);
        for &o in &out {
            assert!(o.is_finite());
        }
    }

    /// The transpose accumulate: same class, column pass over the same
    /// codes — indices provably in bounds for every (n, k) of the harness.
    #[kani::proof]
    // Measured bound (2026-12-23 fishtank+a772 window): unwind(8) FAILS on the
    // 16-iteration setup loops (unwinding assertion); 20 verifies in 28s/39s
    // x86/aarch64. Do not lower without re-verifying.
    #[kani::unwind(20)]
    fn ternary_transpose_bounded_no_panic() {
        const N: usize = 4;
        const K: usize = 4;
        let mut d_y = Vec::with_capacity(N);
        for _ in 0..N {
            d_y.push(any_bounded_f32());
        }
        let mut codes = Vec::with_capacity(N * K);
        for _ in 0..N * K {
            let c: i8 = kani::any();
            kani::assume(c == -1 || c == 0 || c == 1);
            codes.push(c);
        }
        let scale = any_bounded_f32();
        let mut d_x = vec![0.0f32; K];
        ternary_accumulate_transpose(N, K, &d_y, &codes, scale, &mut d_x);
        for &d in &d_x {
            assert!(d.is_finite());
        }
    }

    /// The STE weight gradient: pure outer product, in bounds, finite.
    #[kani::proof]
    // Measured bound (2026-12-23 fishtank+a772 window): unwind(8) FAILS on the
    // 16-iteration setup loops (unwinding assertion); 20 verifies in 28s/39s
    // x86/aarch64. Do not lower without re-verifying.
    #[kani::unwind(20)]
    fn ternary_weight_grad_bounded_no_panic() {
        const M: usize = 4;
        const K: usize = 4;
        let mut d_y = Vec::with_capacity(M);
        let mut x = Vec::with_capacity(K);
        for _ in 0..M {
            d_y.push(any_bounded_f32());
        }
        for _ in 0..K {
            x.push(any_bounded_f32());
        }
        let mut d_latent = vec![0.0f32; M * K];
        ternary_weight_grad(M, K, &d_y, &x, &mut d_latent);
        for &d in &d_latent {
            assert!(d.is_finite());
        }
    }
}
