//! f32 causal attention — forward reference + hand-written backward.
//!
//! Single-head, full-sequence (prefill-style) attention over one sequence:
//! `q`, `k`, `v` are `[t, d]` row-major for one head (`d` = head dim) and
//! query row `i` attends over keys `j = 0..=i`. The multi-head wrappers use
//! the standard `[t][n_heads][hd]` layout, in which each head's rows are
//! STRIDED — the head kernel takes `(row_stride, offset)`, so the multi-head
//! path runs the same op sequence as the contiguous single-head path and is
//! bit-consistent by construction (gated by test).
//!
//! Every reduction order here is the order-faithful spec: dot products
//! reduce over `e` ascending, softmax terms sum over `j` ascending, and the
//! backward scatter-adds into `dV`/`dK` in `i` ascending order. IEEE 754
//! addition is not associative — a different order is a different kernel.

/// Single-head causal attention forward: `out = softmax(scale · q·kᵀ) · v`
/// with `scale = 1/√d` (computed as `1.0 / (d as f32).sqrt()`, one fixed
/// form). The stable softmax reuses one set of exp values: they are computed
/// once into the row, summed, then divided — exp is never recomputed with a
/// different op sequence. `t = 1` degenerates cleanly: `p = 1`, `out = v₀`
/// exactly. Panics on length mismatch.
pub fn attention_head_forward(
    t: usize,
    d: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) {
    assert_eq!(
        q.len(),
        t * d,
        "q: {} elements, expected {}x{}",
        q.len(),
        t,
        d
    );
    assert_eq!(
        k.len(),
        t * d,
        "k: {} elements, expected {}x{}",
        k.len(),
        t,
        d
    );
    assert_eq!(
        v.len(),
        t * d,
        "v: {} elements, expected {}x{}",
        v.len(),
        t,
        d
    );
    assert_eq!(
        out.len(),
        t * d,
        "out: {} elements, expected {}x{}",
        out.len(),
        t,
        d
    );
    attention_core_forward(t, d, d, 0, q, k, v, out);
}

/// Multi-head causal attention forward, layout `[t][n_heads][hd]`.
///
/// Heads are processed in ascending order; each head runs the single-head
/// kernel over strided row views (`row_stride = n_heads * hd`,
/// `offset = h * hd`), so the per-head op sequence — and therefore the bits
/// — are identical to calling [`attention_head_forward`] on gathered
/// contiguous slices. Panics on length mismatch.
pub fn attention_forward(
    t: usize,
    n_heads: usize,
    hd: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) {
    assert!(n_heads >= 1, "n_heads must be >= 1, got {n_heads}");
    let total = t * n_heads * hd;
    assert_eq!(
        q.len(),
        total,
        "q: {} elements, expected {}x{}x{}",
        q.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        k.len(),
        total,
        "k: {} elements, expected {}x{}x{}",
        k.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        v.len(),
        total,
        "v: {} elements, expected {}x{}x{}",
        v.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        out.len(),
        total,
        "out: {} elements, expected {}x{}x{}",
        out.len(),
        t,
        n_heads,
        hd
    );
    let row_stride = n_heads * hd;
    for h in 0..n_heads {
        attention_core_forward(t, hd, row_stride, h * hd, q, k, v, out);
    }
}

/// Exact adjoint of [`attention_head_forward`]. `d_out`, `dq`, `dk`, `dv`
/// are `[t, d]`; `dq`/`dk`/`dv` are OVERWRITTEN (zeroed, then accumulated).
/// The softmax probabilities are recomputed through the same private
/// row-softmax helper the forward uses, so the op sequence cannot drift
/// between the two passes. Panics on length mismatch.
pub fn attention_head_backward(
    t: usize,
    d: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    assert_eq!(
        q.len(),
        t * d,
        "q: {} elements, expected {}x{}",
        q.len(),
        t,
        d
    );
    assert_eq!(
        k.len(),
        t * d,
        "k: {} elements, expected {}x{}",
        k.len(),
        t,
        d
    );
    assert_eq!(
        v.len(),
        t * d,
        "v: {} elements, expected {}x{}",
        v.len(),
        t,
        d
    );
    assert_eq!(
        d_out.len(),
        t * d,
        "d_out: {} elements, expected {}x{}",
        d_out.len(),
        t,
        d
    );
    assert_eq!(
        dq.len(),
        t * d,
        "dq: {} elements, expected {}x{}",
        dq.len(),
        t,
        d
    );
    assert_eq!(
        dk.len(),
        t * d,
        "dk: {} elements, expected {}x{}",
        dk.len(),
        t,
        d
    );
    assert_eq!(
        dv.len(),
        t * d,
        "dv: {} elements, expected {}x{}",
        dv.len(),
        t,
        d
    );
    attention_core_backward(t, d, d, 0, q, k, v, d_out, dq, dk, dv);
}

/// Multi-head backward, layout `[t][n_heads][hd]` — the exact adjoint of
/// [`attention_forward`]. Same head-ascending loop; `dq`/`dk`/`dv` are
/// overwritten per head (each head touches only its own strided rows).
/// Panics on length mismatch.
pub fn attention_backward(
    t: usize,
    n_heads: usize,
    hd: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    assert!(n_heads >= 1, "n_heads must be >= 1, got {n_heads}");
    let total = t * n_heads * hd;
    assert_eq!(
        q.len(),
        total,
        "q: {} elements, expected {}x{}x{}",
        q.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        k.len(),
        total,
        "k: {} elements, expected {}x{}x{}",
        k.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        v.len(),
        total,
        "v: {} elements, expected {}x{}x{}",
        v.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        d_out.len(),
        total,
        "d_out: {} elements, expected {}x{}x{}",
        d_out.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        dq.len(),
        total,
        "dq: {} elements, expected {}x{}x{}",
        dq.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        dk.len(),
        total,
        "dk: {} elements, expected {}x{}x{}",
        dk.len(),
        t,
        n_heads,
        hd
    );
    assert_eq!(
        dv.len(),
        total,
        "dv: {} elements, expected {}x{}x{}",
        dv.len(),
        t,
        n_heads,
        hd
    );
    let row_stride = n_heads * hd;
    for h in 0..n_heads {
        attention_core_backward(t, hd, row_stride, h * hd, q, k, v, d_out, dq, dk, dv);
    }
}

/// Row `i` of one head lives at `i * row_stride + offset .. + d`; the buffer
/// must hold the last row.
fn assert_extent(len: usize, t: usize, d: usize, row_stride: usize, offset: usize, name: &str) {
    let need = (t - 1) * row_stride + offset + d;
    assert!(
        len >= need,
        "{name}: {len} elements, need {need} = (t-1)*row_stride + offset + d"
    );
}

/// Stable row-softmax for query row `i`: fills `probs[j] = p_ij` for
/// `j = 0..=i`. THE single op sequence for the softmax — forward and
/// backward both call this, so the exp values cannot drift between passes.
/// Public so a probe consumer (dashi-model's inspection path) reads the
/// exact probabilities the kernel computed, never a reimplementation.
pub fn attention_row_probs(
    d: usize,
    row_stride: usize,
    offset: usize,
    q: &[f32],
    k: &[f32],
    i: usize,
    scale: f32,
    probs: &mut [f32],
) {
    let qb = i * row_stride + offset;
    for j in 0..=i {
        let kb = j * row_stride + offset;
        let mut acc = 0.0f32;
        for e in 0..d {
            acc += q[qb + e] * k[kb + e];
        }
        probs[j] = acc * scale;
    }
    let mut m = f32::NEG_INFINITY;
    for j in 0..=i {
        m = m.max(probs[j]);
    }
    let mut denom = 0.0f32;
    for j in 0..=i {
        probs[j] = (probs[j] - m).exp();
        denom += probs[j];
    }
    for j in 0..=i {
        probs[j] /= denom;
    }
}

fn attention_core_forward(
    t: usize,
    d: usize,
    row_stride: usize,
    offset: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) {
    assert!(t >= 1, "attention needs at least one token, got t = {t}");
    assert!(d >= 1, "head dim must be >= 1, got d = {d}");
    assert_extent(q.len(), t, d, row_stride, offset, "q");
    assert_extent(k.len(), t, d, row_stride, offset, "k");
    assert_extent(v.len(), t, d, row_stride, offset, "v");
    assert_extent(out.len(), t, d, row_stride, offset, "out");
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut probs = vec![0.0f32; t];
    for i in 0..t {
        attention_row_probs(d, row_stride, offset, q, k, i, scale, &mut probs);
        let ob = i * row_stride + offset;
        for e in 0..d {
            out[ob + e] = 0.0;
        }
        for j in 0..=i {
            let p = probs[j];
            let vb = j * row_stride + offset;
            for e in 0..d {
                out[ob + e] += p * v[vb + e];
            }
        }
    }
}

fn attention_core_backward(
    t: usize,
    d: usize,
    row_stride: usize,
    offset: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    assert!(t >= 1, "attention needs at least one token, got t = {t}");
    assert!(d >= 1, "head dim must be >= 1, got d = {d}");
    assert_extent(q.len(), t, d, row_stride, offset, "q");
    assert_extent(k.len(), t, d, row_stride, offset, "k");
    assert_extent(v.len(), t, d, row_stride, offset, "v");
    assert_extent(d_out.len(), t, d, row_stride, offset, "d_out");
    assert_extent(dq.len(), t, d, row_stride, offset, "dq");
    assert_extent(dk.len(), t, d, row_stride, offset, "dk");
    assert_extent(dv.len(), t, d, row_stride, offset, "dv");
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut probs = vec![0.0f32; t];
    let mut dp = vec![0.0f32; t];
    let mut ds = vec![0.0f32; t];
    for i in 0..t {
        let row = i * row_stride + offset;
        for e in 0..d {
            dq[row + e] = 0.0;
            dk[row + e] = 0.0;
            dv[row + e] = 0.0;
        }
    }
    for i in 0..t {
        attention_row_probs(d, row_stride, offset, q, k, i, scale, &mut probs);
        let qb = i * row_stride + offset;
        let mut rowdot = 0.0f32;
        for j in 0..=i {
            let vb = j * row_stride + offset;
            let mut acc = 0.0f32;
            for e in 0..d {
                acc += d_out[qb + e] * v[vb + e];
            }
            dp[j] = acc;
            rowdot += probs[j] * acc;
        }
        for j in 0..=i {
            ds[j] = probs[j] * (dp[j] - rowdot);
        }
        for e in 0..d {
            let mut acc = 0.0f32;
            for j in 0..=i {
                acc += ds[j] * k[j * row_stride + offset + e];
            }
            dq[qb + e] = scale * acc;
        }
        // The outer i loop ascends, so each dV/dK row accumulates in
        // ascending-i order — the spec's reduction order.
        for j in 0..=i {
            let kb = j * row_stride + offset;
            for e in 0..d {
                dv[kb + e] += probs[j] * d_out[qb + e];
                dk[kb + e] += ds[j] * q[qb + e];
            }
        }
    }
    // dK = scale · Σ_i dS·q: the scale is applied once per element after the
    // ascending-i sum completes, NOT folded into each term (formula-faithful).
    for i in 0..t {
        let row = i * row_stride + offset;
        for e in 0..d {
            dk[row + e] *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t1_forward_is_v0_exactly() {
        let q = [1.5f32, -2.0, 0.5];
        let k = [0.25f32, 3.0, -1.0];
        let v = [7.0f32, -0.5, 2.25];
        let mut out = vec![0.0f32; 3];
        attention_head_forward(1, 3, &q, &k, &v, &mut out);
        // softmax of one element is exactly 1.0, so out == v bit-for-bit
        assert_eq!(out, v.to_vec());
    }

    #[test]
    fn t2_d1_hand_computed() {
        // d=1 ⇒ scale=1. q1=0 makes row 1's two scores equal (both 0):
        // p = (1/2, 1/2), so out1 = (v0+v1)/2 — exact in f32.
        let q = [1.0f32, 0.0];
        let k = [3.0f32, 5.0];
        let v = [2.0f32, 7.0];
        let mut out = vec![0.0f32; 2];
        attention_head_forward(2, 1, &q, &k, &v, &mut out);
        assert_eq!(out, vec![2.0f32, 4.5]);
    }

    #[test]
    fn t2_d1_asymmetric_matches_f64_hand_eval() {
        // Non-degenerate softmax: exact bits are unreachable through exp, so
        // pin against an f64 hand evaluation with a tight relative band.
        let q = [2.0f32, 1.0];
        let k = [0.5f32, -1.5];
        let v = [1.0f32, -2.0];
        let mut out = vec![0.0f32; 2];
        attention_head_forward(2, 1, &q, &k, &v, &mut out);
        assert_eq!(out[0], 1.0); // row 0 attends only to v0, p00 = 1 exactly
        let (s10, s11) = (1.0f64 * 0.5, 1.0f64 * -1.5);
        let m = s10.max(s11);
        let (e10, e11) = ((s10 - m).exp(), (s11 - m).exp());
        let denom = e10 + e11;
        let ref1 = e10 / denom * 1.0 + e11 / denom * -2.0;
        assert!(
            (out[1] as f64 - ref1).abs() <= 1e-6 * (1.0 + ref1.abs()),
            "out1 = {}, ref = {ref1}",
            out[1]
        );
    }

    #[test]
    fn backward_t1_softmax_of_one_has_zero_score_gradient() {
        let q = [1.5f32, -2.0];
        let k = [0.25f32, 3.0];
        let v = [7.0f32, -0.5];
        let d_out = [0.75f32, -1.25];
        let mut dq = vec![123.0f32; 2];
        let mut dk = vec![123.0f32; 2];
        let mut dv = vec![123.0f32; 2];
        attention_head_backward(1, 2, &q, &k, &v, &d_out, &mut dq, &mut dk, &mut dv);
        // p = 1 and dP - p·dP = 0 exactly ⇒ dS = 0 ⇒ dQ = dK = 0
        assert_eq!(dq, vec![0.0f32, 0.0]);
        assert_eq!(dk, vec![0.0f32, 0.0]);
        assert_eq!(dv, d_out.to_vec()); // p = 1 ⇒ dV = d_out bit-for-bit
    }

    #[test]
    fn multi_head_t1_degenerates_per_head() {
        // [t][H][hd] with t=1: every head's output is its own v row exactly.
        let (h, hd) = (3usize, 2usize);
        let q = vec![1.0f32; h * hd];
        let k = vec![1.0f32; h * hd];
        let v: Vec<f32> = (0..h * hd).map(|i| i as f32 - 3.0).collect();
        let mut out = vec![0.0f32; h * hd];
        attention_forward(1, h, hd, &q, &k, &v, &mut out);
        assert_eq!(out, v);
    }

    #[test]
    fn forward_and_backward_are_deterministic() {
        let mut rng = dashi_data::SplitMix64::new(0xC0FF_EE01);
        let (t, d) = (5usize, 3usize);
        let draw = |rng: &mut dashi_data::SplitMix64| rng.uniform(-2.0, 4.0);
        let q: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let k: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let v: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let d_out: Vec<f32> = (0..t * d).map(|_| draw(&mut rng)).collect();
        let run = || {
            let mut out = vec![0.0f32; t * d];
            let mut dq = vec![0.0f32; t * d];
            let mut dk = vec![0.0f32; t * d];
            let mut dv = vec![0.0f32; t * d];
            attention_head_forward(t, d, &q, &k, &v, &mut out);
            attention_head_backward(t, d, &q, &k, &v, &d_out, &mut dq, &mut dk, &mut dv);
            (out, dq, dk, dv)
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn shape_mismatches_panic() {
        let q = vec![0.0f32; 4];
        let k = vec![0.0f32; 4];
        let v = vec![0.0f32; 4];
        let mut out = vec![0.0f32; 3];
        let result =
            std::panic::catch_unwind(move || attention_head_forward(2, 2, &q, &k, &v, &mut out));
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    fn row_probs_f64(d: usize, q: &[f64], k: &[f64], i: usize, scale: f64, probs: &mut [f64]) {
        for j in 0..=i {
            let mut acc = 0.0f64;
            for e in 0..d {
                acc += q[i * d + e] * k[j * d + e];
            }
            probs[j] = acc * scale;
        }
        let mut m = f64::NEG_INFINITY;
        for j in 0..=i {
            m = m.max(probs[j]);
        }
        let mut denom = 0.0f64;
        for j in 0..=i {
            probs[j] = (probs[j] - m).exp();
            denom += probs[j];
        }
        for j in 0..=i {
            probs[j] /= denom;
        }
    }

    fn attention_head_forward_f64(
        t: usize,
        d: usize,
        q: &[f64],
        k: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) {
        let scale = 1.0f64 / (d as f64).sqrt();
        let mut probs = vec![0.0f64; t];
        for i in 0..t {
            row_probs_f64(d, q, k, i, scale, &mut probs);
            for e in 0..d {
                out[i * d + e] = 0.0;
            }
            for j in 0..=i {
                for e in 0..d {
                    out[i * d + e] += probs[j] * v[j * d + e];
                }
            }
        }
    }

    fn attention_head_backward_f64(
        t: usize,
        d: usize,
        q: &[f64],
        k: &[f64],
        v: &[f64],
        d_out: &[f64],
        dq: &mut [f64],
        dk: &mut [f64],
        dv: &mut [f64],
    ) {
        let scale = 1.0f64 / (d as f64).sqrt();
        let mut probs = vec![0.0f64; t];
        let mut dp = vec![0.0f64; t];
        let mut ds = vec![0.0f64; t];
        for x in dq.iter_mut() {
            *x = 0.0;
        }
        for x in dk.iter_mut() {
            *x = 0.0;
        }
        for x in dv.iter_mut() {
            *x = 0.0;
        }
        for i in 0..t {
            row_probs_f64(d, q, k, i, scale, &mut probs);
            let mut rowdot = 0.0f64;
            for j in 0..=i {
                let mut acc = 0.0f64;
                for e in 0..d {
                    acc += d_out[i * d + e] * v[j * d + e];
                }
                dp[j] = acc;
                rowdot += probs[j] * acc;
            }
            for j in 0..=i {
                ds[j] = probs[j] * (dp[j] - rowdot);
            }
            for e in 0..d {
                let mut acc = 0.0f64;
                for j in 0..=i {
                    acc += ds[j] * k[j * d + e];
                }
                dq[i * d + e] = scale * acc;
            }
            for j in 0..=i {
                for e in 0..d {
                    dv[j * d + e] += probs[j] * d_out[i * d + e];
                    dk[j * d + e] += ds[j] * q[i * d + e];
                }
            }
        }
        for x in dk.iter_mut() {
            *x *= scale;
        }
    }

    proptest! {
        /// Three gates: (a) the f64 analytic backward matches f64 central
        /// finite differences of J(θ) = ⟨out, R⟩ (formula validation);
        /// (b) the f32 kernel sits inside a band around the f64 analytic
        /// gradient (implementation validation — the band is looser than
        /// matmul's because softmax/exp amplify f32 rounding);
        /// the f32 forward sits inside the same class of band too.
        #[test]
        fn backward_matches_finite_differences(
            t in 1..=6usize,
            d in 1..=4usize,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let q: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let k: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let v: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();

            let j = |q: &[f64], k: &[f64], v: &[f64]| -> f64 {
                let mut out = vec![0.0f64; t * d];
                attention_head_forward_f64(t, d, q, k, v, &mut out);
                out.iter().zip(&r).map(|(x, y)| x * y).sum()
            };

            let mut dq64 = vec![0.0f64; t * d];
            let mut dk64 = vec![0.0f64; t * d];
            let mut dv64 = vec![0.0f64; t * d];
            attention_head_backward_f64(t, d, &q, &k, &v, &r, &mut dq64, &mut dk64, &mut dv64);

            let h = 1e-6f64;
            let fd_for = |which: usize, idx: usize| -> f64 {
                let mut qq = q.clone();
                let mut kk = k.clone();
                let mut vv = v.clone();
                {
                    let target = match which {
                        0 => &mut qq,
                        1 => &mut kk,
                        _ => &mut vv,
                    };
                    target[idx] += h;
                }
                let jp = j(&qq, &kk, &vv);
                {
                    let target = match which {
                        0 => &mut qq,
                        1 => &mut kk,
                        _ => &mut vv,
                    };
                    target[idx] -= 2.0 * h;
                }
                let jm = j(&qq, &kk, &vv);
                (jp - jm) / (2.0 * h)
            };
            for idx in 0..t * d {
                let fd = fd_for(0, idx);
                prop_assert!((fd - dq64[idx]).abs() <= 1e-6 * (1.0 + dq64[idx].abs()));
            }
            for idx in 0..t * d {
                let fd = fd_for(1, idx);
                prop_assert!((fd - dk64[idx]).abs() <= 1e-6 * (1.0 + dk64[idx].abs()));
            }
            for idx in 0..t * d {
                let fd = fd_for(2, idx);
                prop_assert!((fd - dv64[idx]).abs() <= 1e-6 * (1.0 + dv64[idx].abs()));
            }

            let q32: Vec<f32> = q.iter().map(|x| *x as f32).collect();
            let k32: Vec<f32> = k.iter().map(|x| *x as f32).collect();
            let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();
            let r32: Vec<f32> = r.iter().map(|x| *x as f32).collect();
            let mut out32 = vec![0.0f32; t * d];
            attention_head_forward(t, d, &q32, &k32, &v32, &mut out32);
            let mut out64 = vec![0.0f64; t * d];
            attention_head_forward_f64(t, d, &q, &k, &v, &mut out64);
            for idx in 0..t * d {
                prop_assert!((out32[idx] as f64 - out64[idx]).abs() <= 1e-3 * (1.0 + out64[idx].abs()));
            }
            let mut dq32 = vec![0.0f32; t * d];
            let mut dk32 = vec![0.0f32; t * d];
            let mut dv32 = vec![0.0f32; t * d];
            attention_head_backward(t, d, &q32, &k32, &v32, &r32, &mut dq32, &mut dk32, &mut dv32);
            for idx in 0..t * d {
                prop_assert!((dq32[idx] as f64 - dq64[idx]).abs() <= 1e-3 * (1.0 + dq64[idx].abs()));
                prop_assert!((dk32[idx] as f64 - dk64[idx]).abs() <= 1e-3 * (1.0 + dk64[idx].abs()));
                prop_assert!((dv32[idx] as f64 - dv64[idx]).abs() <= 1e-3 * (1.0 + dv64[idx].abs()));
            }
        }

        /// The multi-head wrappers must be BIT-identical to running the
        /// single-head kernels on gathered per-head slices: the strided core
        /// is the same op sequence, only the base addresses differ.
        #[test]
        fn multi_head_matches_per_head_bits(
            t in 1..=4usize,
            n_heads in 1..=3usize,
            hd in 1..=3usize,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let total = t * n_heads * hd;
            let draw = |rng: &mut dashi_data::SplitMix64| rng.uniform(-2.0, 4.0);
            let q: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();
            let k: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();
            let v: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();
            let d_out: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();

            let mut out = vec![0.0f32; total];
            attention_forward(t, n_heads, hd, &q, &k, &v, &mut out);
            let mut dq = vec![0.0f32; total];
            let mut dk = vec![0.0f32; total];
            let mut dv = vec![0.0f32; total];
            attention_backward(t, n_heads, hd, &q, &k, &v, &d_out, &mut dq, &mut dk, &mut dv);

            let gather = |buf: &[f32], h: usize| -> Vec<f32> {
                (0..t)
                    .flat_map(|i| {
                        let base = i * n_heads * hd + h * hd;
                        buf[base..base + hd].to_vec()
                    })
                    .collect()
            };
            for h in 0..n_heads {
                let (qh, kh, vh, dh) =
                    (gather(&q, h), gather(&k, h), gather(&v, h), gather(&d_out, h));
                let mut outh = vec![0.0f32; t * hd];
                attention_head_forward(t, hd, &qh, &kh, &vh, &mut outh);
                prop_assert!(outh == gather(&out, h), "head {h} forward bits");
                let mut dqh = vec![0.0f32; t * hd];
                let mut dkh = vec![0.0f32; t * hd];
                let mut dvh = vec![0.0f32; t * hd];
                attention_head_backward(t, hd, &qh, &kh, &vh, &dh, &mut dqh, &mut dkh, &mut dvh);
                prop_assert!(dqh == gather(&dq, h), "head {h} dq bits");
                prop_assert!(dkh == gather(&dk, h), "head {h} dk bits");
                prop_assert!(dvh == gather(&dv, h), "head {h} dv bits");
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Bounded to 5.0 (fishtank-verified multi-head, 0/777): CBMC 6.10's
    // expf model breaks below ~-87.34 (see loss.rs — true exp goes
    // subnormal there). Score spread = 2·B²·√D must stay under 87.3:
    // B <= 5.56 at D=2. Raw kani::any::<f32>() also yields NaN/Inf
    // patterns, excluded here.
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 5.0);
        v
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn attention_head_forward_backward_bounded_no_panic() {
        const T: usize = 3;
        const D: usize = 2;
        let mut q = Vec::with_capacity(T * D);
        let mut k = Vec::with_capacity(T * D);
        let mut v = Vec::with_capacity(T * D);
        let mut d_out = Vec::with_capacity(T * D);
        for _ in 0..T * D {
            q.push(any_bounded_f32());
            k.push(any_bounded_f32());
            v.push(any_bounded_f32());
            d_out.push(any_bounded_f32());
        }
        let mut out = vec![0.0f32; T * D];
        attention_head_forward(T, D, &q, &k, &v, &mut out);
        let mut dq = vec![0.0f32; T * D];
        let mut dk = vec![0.0f32; T * D];
        let mut dv = vec![0.0f32; T * D];
        attention_head_backward(T, D, &q, &k, &v, &d_out, &mut dq, &mut dk, &mut dv);
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn attention_multi_head_forward_backward_bounded_no_panic() {
        const T: usize = 2;
        const H: usize = 2;
        const D: usize = 2;
        let total = T * H * D;
        let mut q = Vec::with_capacity(total);
        let mut k = Vec::with_capacity(total);
        let mut v = Vec::with_capacity(total);
        let mut d_out = Vec::with_capacity(total);
        for _ in 0..total {
            q.push(any_bounded_f32());
            k.push(any_bounded_f32());
            v.push(any_bounded_f32());
            d_out.push(any_bounded_f32());
        }
        let mut out = vec![0.0f32; total];
        attention_forward(T, H, D, &q, &k, &v, &mut out);
        let mut dq = vec![0.0f32; total];
        let mut dk = vec![0.0f32; total];
        let mut dv = vec![0.0f32; total];
        attention_backward(T, H, D, &q, &k, &v, &d_out, &mut dq, &mut dk, &mut dv);
    }
}
