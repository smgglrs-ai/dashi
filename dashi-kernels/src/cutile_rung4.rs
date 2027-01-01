//! The rung-4 non-ternary kernel classes (dashi #4): the GPU forms of
//! the kernels that bound the offloaded step — first the rmsnorm
//! family, bit-exact vs the PRODUCTION CPU kernels (no companion
//! needed: every op in [`crate::rmsnorm`]'s fixed sequence is an IEEE
//! f32 primitive — the sqrt and the two divisions emit as
//! `sqrt.rn.f32` / `div.rn.f32` through the Tile IR's explicit
//! `rounding::NearestEven` + `ftz::Disabled`, and the mul/add chains
//! are the separately-rounded forms the rung-2 STE finding pinned).
//!
//! The construction discipline is the rung-1..3 one: each program
//! reproduces the CPU reference's OWN op sequence per output row — the
//! j-ascending serial mean-of-squares chain, the dot chain of the
//! backward, element writes in the reference's left-associative order —
//! so bit-exactness is by construction and the gate re-proves it
//! empirically (a cutile/compiler update re-runs the gate, fail-closed).
//!
//! The transcendental classes (attention-row softmax, softmax-CE) grow
//! CPU COMPANIONS behind this same feature (the bitexact_exp pattern —
//! the fixed-order polynomial evaluated verbatim on both sides); the
//! rmsnorm class needs none unless the emission probe fails (then the
//! Newton-iteration companion becomes the design, per the rung-4
//! spike's decision tree).

use std::sync::Arc;

use cuda_core::Stream;
use cutile::prelude::{DeviceOp, IntoPartition, TileKernel};
use cutile::tensor::Tensor;
use dashi_kernel_api::KernelError;

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// The bitexact-exp construction as a MODULE-LOCAL helper (the
    /// shared fixed-order formula of [`crate::cutile_ternary::bitexact_exp`]
    /// — the same literals, the same op order, evaluated on a `[1]`
    /// tile). Called from the CE kernels' exp sites (the s-sum, the
    /// backward's p_i, and the Newton-log's four steps); if the cutile
    /// compiler declines to trace a plain helper fn, the fallback is
    /// inlining the construction at every call site (the E1-gated token
    /// stream).
    fn bitexact_exp_tile(x: Tile<f32, { [1] }>) -> Tile<f32, { [1] }> {
        let neg87: Tile<f32, { [1] }> = broadcast_scalar(-87.0_f32, shape![1]);
        let zero: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let escale: Tile<f32, { [1] }> = broadcast_scalar(0.00390625_f32, shape![1]);
        let r = x * escale;
        let mut p = broadcast_scalar(0.000024801587_f32, shape![1]);
        p = p * r + broadcast_scalar(0.0001984127_f32, shape![1]);
        p = p * r + broadcast_scalar(0.0013888889_f32, shape![1]);
        p = p * r + broadcast_scalar(0.008333333_f32, shape![1]);
        p = p * r + broadcast_scalar(0.041666668_f32, shape![1]);
        p = p * r + broadcast_scalar(0.16666667_f32, shape![1]);
        p = p * r + broadcast_scalar(0.5_f32, shape![1]);
        p = p * r + broadcast_scalar(1.0_f32, shape![1]);
        p = p * r + broadcast_scalar(1.0_f32, shape![1]);
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        select(lt_tile(x, neg87), zero, p)
    }

    /// RMSNorm forward, one program per row: the CPU reference
    /// ([`crate::rmsnorm::rmsnorm_forward_f32`]) op sequence verbatim —
    /// the j-ascending `ms += x_j·x_j` chain, `ms / n`, `1 / √(ms+eps)`
    /// (sqrt and div at IEEE nearest-even, denormals unflushed), the
    /// row written as `w·s·x` in the reference's left-associative
    /// order. `x`/`w` are `[rows, D]` row-major; `out` is `[rows, D]`
    /// with each program storing its whole row.
    #[cutile::entry()]
    pub fn rmsnorm_forward<const D: i32>(
        out: &mut Tensor<f32, { [D] }>,
        x: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        eps: f32,
        d_f32: f32,
    ) {
        let pid = program_id(0);
        let part_x = x.partition(shape![1]);
        let part_w = w.partition(shape![1]);
        let base = pid * D;
        let mut ms: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..D {
            let xj: Tile<f32, { [1] }> = part_x.load([base + j]);
            ms = ms + xj * xj;
        }
        let nf: Tile<f32, { [1] }> = broadcast_scalar(d_f32, shape![1]);
        let mean = divf(ms, nf, rounding::NearestEven, ftz::Disabled);
        let eps_t: Tile<f32, { [1] }> = broadcast_scalar(eps, shape![1]);
        let ms_eps = mean + eps_t;
        let sqrt_ms = sqrt(ms_eps, rounding::NearestEven, ftz::Disabled);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let s = divf(one, sqrt_ms, rounding::NearestEven, ftz::Disabled);
        // the row, element-wise in the reference's order: w*s then *x
        // (w is the SHARED gain row — one [D] chunk, read by every
        // program; x is [rows, D], chunked per program)
        let part_xr = x.partition(shape![D]);
        let part_wr = w.partition(shape![D]);
        let xt: Tile<f32, { [D] }> = part_xr.load([pid]);
        let wt: Tile<f32, { [D] }> = part_wr.load([0]);
        let sb = s.broadcast(shape![D]);
        out.store(wt * sb * xt);
    }

    /// RMSNorm backward, one program per row: the exact adjoint's op
    /// sequence verbatim — the ms chain, `s`, the i-ascending
    /// `dot += (w_i·x_i)·d_i` chain, `s³/n`, then
    /// `d_x_i = (s·w_i)·d_i − (s³/n · x_i)·dot` and
    /// `d_w_i = (d_i·s)·x_i` — the reference's left-associative forms.
    #[cutile::entry()]
    pub fn rmsnorm_backward<const D: i32>(
        d_x: &mut Tensor<f32, { [D] }>,
        d_w: &mut Tensor<f32, { [D] }>,
        x: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        d_out: &Tensor<f32, { [-1] }>,
        eps: f32,
        d_f32: f32,
    ) {
        let pid = program_id(0);
        let part_x = x.partition(shape![1]);
        let part_w = w.partition(shape![1]);
        let part_d = d_out.partition(shape![1]);
        let base = pid * D;
        let mut ms: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..D {
            let xj: Tile<f32, { [1] }> = part_x.load([base + j]);
            ms = ms + xj * xj;
        }
        let nf: Tile<f32, { [1] }> = broadcast_scalar(d_f32, shape![1]);
        let mean = divf(ms, nf, rounding::NearestEven, ftz::Disabled);
        let eps_t: Tile<f32, { [1] }> = broadcast_scalar(eps, shape![1]);
        let ms_eps = mean + eps_t;
        let sqrt_ms = sqrt(ms_eps, rounding::NearestEven, ftz::Disabled);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let s = divf(one, sqrt_ms, rounding::NearestEven, ftz::Disabled);
        let mut dot: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..D {
            // w is the SHARED gain row — indexed j, not base+j (the
            // reference's own per-row form)
            let wj: Tile<f32, { [1] }> = part_w.load([j]);
            let xj: Tile<f32, { [1] }> = part_x.load([base + j]);
            let dj: Tile<f32, { [1] }> = part_d.load([base + j]);
            dot = dot + (wj * xj) * dj;
        }
        let s3 = s * s * s;
        let s3_over_n = divf(s3, nf, rounding::NearestEven, ftz::Disabled);
        let part_xr = x.partition(shape![D]);
        let part_wr = w.partition(shape![D]);
        let part_dr = d_out.partition(shape![D]);
        let xt: Tile<f32, { [D] }> = part_xr.load([pid]);
        let wt: Tile<f32, { [D] }> = part_wr.load([0]);
        let dt: Tile<f32, { [D] }> = part_dr.load([pid]);
        // d_x = (s·w)·d − (s³/n · x)·dot ; d_w = (d·s)·x — the
        // reference's left-associative orders
        let sb = s.broadcast(shape![D]);
        let s3b = s3_over_n.broadcast(shape![D]);
        let dotb = dot.broadcast(shape![D]);
        d_x.store(sb * wt * dt - s3b * xt * dotb);
        d_w.store(dt * sb * xt);
    }

    /// The bit-exact attention head forward (dashi #4 rung 4 class 2):
    /// one program per query row `i`, the production single-head op
    /// sequence verbatim with the ONE transcendental swapped — exp is
    /// the shared fixed-order polynomial (the E1-gated construction:
    /// exact 2⁻⁸ scaling, degree-8 Horner, 8 squarings, the −87
    /// clamp), everything else IEEE primitives (the e-ascending score
    /// dots, the j-ascending max and sum chains, the nearest-even
    /// division, the j-ascending P·V lane accumulation). The scores
    /// are RECOMPUTED per pass instead of staged — each recomputed
    /// value runs the same op sequence on the same inputs, so every
    /// VALUE is bit-identical to the staged form (the companion's);
    /// only compute count differs. `q`/`k`/`v` are `[t, D]` row-major;
    /// `out` is `[t, D]` with each program storing its row; `scale` is
    /// the host-computed `1/√d` launch scalar.
    #[cutile::entry()]
    pub fn attention_forward_bitexact<const D: i32>(
        out: &mut Tensor<f32, { [D] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        scale: f32,
    ) {
        let i = program_id(0);
        let part_q = q.partition(shape![1]);
        let part_k = k.partition(shape![1]);
        let scale_t: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let j_end = i + 1;

        // pass 1: the row max over the scores (the j-ascending max
        // chain of the production row-softmax)
        let mut m = ninf;
        for j in 0i32..j_end {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..D {
                let qe: Tile<f32, { [1] }> = part_q.load([i * D + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([j * D + e]);
                acc = acc + qe * ke;
            }
            m = maxf(m, acc * scale_t, nan::Disabled, ftz::Disabled);
        }

        // pass 2: exp + denom (the j-ascending sum)
        let mut denom: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..j_end {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..D {
                let qe: Tile<f32, { [1] }> = part_q.load([i * D + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([j * D + e]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            denom = denom + e_j;
        }

        // pass 3: the P·V accumulation — p_j = e_j/denom (nearest-even
        // division, the production's per-j divide), out row built
        // j-ascending in [D] lanes (each lane: 0 + p_0·v_0 + p_1·v_1 …)
        let part_v = v.partition(shape![D]);
        let mut out_acc: Tile<f32, { [D] }> = broadcast_scalar(0.0_f32, shape![D]);
        for j in 0i32..j_end {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..D {
                let qe: Tile<f32, { [1] }> = part_q.load([i * D + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([j * D + e]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            let p_j = divf(e_j, denom, rounding::NearestEven, ftz::Disabled);
            let vt: Tile<f32, { [D] }> = part_v.load([j]);
            let pb = p_j.broadcast(shape![D]);
            out_acc = out_acc + pb * vt;
        }
        out.store(out_acc);
    }

    /// The bit-exact softmax-CE FORWARD (dashi #4 rung 4 class 3): one
    /// program per row, the production fixed op sequence with BOTH
    /// transcendentals swapped — exp is the shared polynomial
    /// ([`bitexact_exp_tile`]), ln(s) is the NEWTON-LOG construction
    /// (the rung-4 spike's sketch): a degree-6 Chebyshev seed of ln on
    /// s ∈ [1, 128] (the CE sum lives there — s ≥ 1 exactly, the max
    /// term contributes exp(0) = 1; s ≤ n, each term ≤ 1) evaluated by
    /// the T-recurrence summed n-ascending, then FOUR Newton steps
    /// `x ← x + s·exp(−x) − 1` on the shared exp — a FIXED op
    /// sequence, bit-exact by construction on both sides, accuracy
    /// seam ≈ the exp construction's own (~1.4e-5, the CE4 gate
    /// records it). `logits` is `[rows, V]` row-major; `target_logits`
    /// is `[rows]` (the host-staged `logits[r·V + target_r]` — integer
    /// indexing stays host-side, exact); `loss` is `[rows]`.
    #[cutile::entry()]
    pub fn softmax_ce_forward_bitexact(
        loss: &mut Tensor<f32, { [1] }>,
        logits: &Tensor<f32, { [-1] }>,
        target_logits: &Tensor<f32, { [-1] }>,
        v: i32,
    ) {
        let i = program_id(0);
        let part_l = logits.partition(shape![1]);
        let part_lt = target_logits.partition(shape![1]);
        let base = i * v;
        // m = max(logits) — the ascending max chain
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let mut m = ninf;
        for j in 0i32..v {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            m = maxf(m, lj, nan::Disabled, ftz::Disabled);
        }
        // s = Σ exp(l_j − m), j-ascending
        let mut s: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..v {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            s = s + bitexact_exp_tile(lj - m);
        }
        // ln(s): the Chebyshev seed (T-recurrence, n-ascending sum),
        // then 4 Newton steps on the shared exp
        let c64_5: Tile<f32, { [1] }> = broadcast_scalar(64.5_f32, shape![1]);
        let c63_5: Tile<f32, { [1] }> = broadcast_scalar(63.5_f32, shape![1]);
        let two: Tile<f32, { [1] }> = broadcast_scalar(2.0_f32, shape![1]);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let u = divf(s - c64_5, c63_5, rounding::NearestEven, ftz::Disabled);
        let t0: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let t1 = u;
        let t2 = two * u * t1 - t0;
        let t3 = two * u * t2 - t1;
        let t4 = two * u * t3 - t2;
        let t5 = two * u * t4 - t3;
        let t6 = two * u * t5 - t4;
        let mut x: Tile<f32, { [1] }> = broadcast_scalar(3.6466057774_f32, shape![1]);
        x = x + broadcast_scalar(1.6514270384_f32, shape![1]) * t1;
        x = x + broadcast_scalar(-0.6753743890_f32, shape![1]) * t2;
        x = x + broadcast_scalar(0.3612259626_f32, shape![1]) * t3;
        x = x + broadcast_scalar(-0.2088488540_f32, shape![1]) * t4;
        x = x + broadcast_scalar(0.1177437085_f32, shape![1]) * t5;
        x = x + broadcast_scalar(-0.0535339114_f32, shape![1]) * t6;
        for _ in 0i32..4 {
            x = x + s * bitexact_exp_tile(negf(x)) - one;
        }
        // loss = (m − l_target) + ln(s)
        let lt: Tile<f32, { [1] }> = part_lt.load([i]);
        loss.store((m - lt) + x);
    }

    /// The bit-exact softmax-CE row-stats producer (dashi #4, the CE-bwd
    /// form round): one program per row, the companion's OWN m/s chains
    /// (`softmax_ce_stats_companion` — the same op sequences the
    /// per-element backward recomputed per element) computed ONCE per
    /// row and stashed for the apply kernel. The recompute form's
    /// per-launch cost (534 μs at the arm shape) was the [1]-grid
    /// recompute itself — O(V²) work per row where the spec is O(V);
    /// this split is scheduling-only vs the companion (the same values
    /// through the same fixed op sequences, ~65× less total compute).
    /// `logits` is `[rows, V]` row-major; `m_out`/`s_out` are `[rows]`.
    #[cutile::entry()]
    pub fn softmax_ce_stats_bitexact(
        m_out: &mut Tensor<f32, { [1] }>,
        s_out: &mut Tensor<f32, { [1] }>,
        logits: &Tensor<f32, { [-1] }>,
        v: i32,
    ) {
        let i = program_id(0);
        let part_l = logits.partition(shape![1]);
        let base = i * v;
        // m = max(logits) — the ascending max chain (the companion's own)
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let mut m = ninf;
        for j in 0i32..v {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            m = maxf(m, lj, nan::Disabled, ftz::Disabled);
        }
        // s = Σ exp(l_j − m), j-ascending (the companion's own)
        let mut s: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..v {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            s = s + bitexact_exp_tile(lj - m);
        }
        m_out.store(m);
        s_out.store(s);
    }

    /// The bit-exact softmax-CE BACKWARD, the apply form (dashi #4, the
    /// CE-bwd form round): one program per element over the `[rows·v]`
    /// grid (the [1]-tile Exact partition — unchanged; the DSL requires
    /// power-of-two tile dims and the production vocab (98) is not
    /// one), the production backward's op sequence with exp swapped —
    /// `d_logits[r·v + c] = d_loss·(p_c − δ_c)` with `p_c =
    /// exp(l_c − m_r)/s_r` — reading the row's m/s from the STASH the
    /// stats kernel ([`softmax_ce_stats_bitexact`]) computed once per
    /// row (the same chains the per-element form recomputed per
    /// element; bit-identical by construction, the recompute argument
    /// the attention class proved — same op sequence per value, only
    /// compute count differs). `logits`/`delta` are `[rows, V]`
    /// row-major; `m_stats`/`s_stats` are `[rows]`; `d_logits` is
    /// `[rows, V]`.
    #[cutile::entry()]
    pub fn softmax_ce_backward_bitexact(
        d_logits: &mut Tensor<f32, { [1] }>,
        logits: &Tensor<f32, { [-1] }>,
        delta: &Tensor<f32, { [-1] }>,
        m_stats: &Tensor<f32, { [-1] }>,
        s_stats: &Tensor<f32, { [-1] }>,
        d_loss: f32,
        v: i32,
    ) {
        let pid = program_id(0);
        let r = pid / v;
        let part_l = logits.partition(shape![1]);
        let part_d = delta.partition(shape![1]);
        let part_m = m_stats.partition(shape![1]);
        let part_s = s_stats.partition(shape![1]);
        let lc: Tile<f32, { [1] }> = part_l.load([pid]);
        let dc: Tile<f32, { [1] }> = part_d.load([pid]);
        let m: Tile<f32, { [1] }> = part_m.load([r]);
        let s: Tile<f32, { [1] }> = part_s.load([r]);
        let dl: Tile<f32, { [1] }> = broadcast_scalar(d_loss, shape![1]);
        let p = divf(
            bitexact_exp_tile(lc - m),
            s,
            rounding::NearestEven,
            ftz::Disabled,
        );
        d_logits.store(dl * (p - dc));
    }

    /// The bit-exact attention forward over the FULL BATCHED multi-head
    /// layout (dashi #4 wiring class 2): `[seqs·seq][heads][hd]` with the
    /// causal block-diagonal structure — one program per (sequence,
    /// head, query row), the SAME per-element op sequence as the
    /// strided CPU companion core (dot e-ascending, max/sum
    /// j-ascending, the per-j nearest-even divide, the P·V row built
    /// j-ascending in [HD] lanes). `out`/`q`/`k`/`v` are
    /// `[seqs·seq, heads·hd]` row-major; program id == the out tile
    /// index `(s·seq + i)·heads + h`.
    #[cutile::entry()]
    pub fn attention_forward_batched<const HD: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        scale: f32,
        seq: i32,
        heads: i32,
        d_all: i32,
    ) {
        let pid = program_id(0);
        let s = pid / (seq * heads);
        let rem = pid % (seq * heads);
        let i = rem / heads;
        let h = rem % heads;
        let part_q = q.partition(shape![1]);
        let part_k = k.partition(shape![1]);
        let part_v = v.partition(shape![HD]);
        let scale_t: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let j_end = i + 1;
        // the (s, ·, h) rows: flat base (s·seq + row)·d_all + h·HD — for
        // the [HD]-tile loads the row index is (s·seq + row)·heads + h
        let q_row = (s * seq + i) * heads + h;

        // pass 1: the row max over the causal keys (j-ascending)
        let mut m = ninf;
        for j in 0i32..j_end {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = part_q.load([q_row * HD + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([((s * seq + j) * heads + h) * HD + e]);
                acc = acc + qe * ke;
            }
            m = maxf(m, acc * scale_t, nan::Disabled, ftz::Disabled);
        }

        // pass 2: exp + denom (the j-ascending sum)
        let mut denom: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..j_end {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = part_q.load([q_row * HD + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([((s * seq + j) * heads + h) * HD + e]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            denom = denom + e_j;
        }

        // pass 3: the P·V accumulation — p_j = e_j/denom, the out row
        // built j-ascending in [HD] lanes (each lane: 0 + p_0·v_0 + …)
        let mut out_acc: Tile<f32, { [HD] }> = broadcast_scalar(0.0_f32, shape![HD]);
        for j in 0i32..j_end {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = part_q.load([q_row * HD + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([((s * seq + j) * heads + h) * HD + e]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            let p_j = divf(e_j, denom, rounding::NearestEven, ftz::Disabled);
            let vt: Tile<f32, { [HD] }> = part_v.load([(s * seq + j) * heads + h]);
            let pb = p_j.broadcast(shape![HD]);
            out_acc = out_acc + pb * vt;
        }
        out.store(out_acc);
    }

    /// The bit-exact attention BACKWARD — the per-row STATS producer
    /// (dashi #4, the [W]-lane grammar round): one program per
    /// (sequence, head, query row), the row's softmax stats — `m`
    /// (j-ascending max over the causal scaled dots), `denom`
    /// (j-ascending exp sum), `rowdot` (j-ascending Σ p_j·dp_j, the
    /// companion's probs·dp operand order, dp e-ascending) — computed
    /// ONCE and STASHED (3 scalars per row) for the dq/dkv consumers:
    /// the spike-B kernels RECOMPUTED these per (i, j) pair at the
    /// [1]-load serial-chain grammar — the dkv's 485 μs/launch O(seq²)
    /// blowup per column — where this pass is O(seq·HD) per row. The
    /// [W]-lane form: the q/d_out rows loaded ONCE as [HD] tiles
    /// (loop-invariant — the spike-B form reloaded them per (j, e)
    /// pair), k/v rows wide per j, the dots extract-serial e-ascending
    /// (the lm_head L1-pinned extract×generic pattern — the SAME
    /// per-value op sequence as the [1]-load form, order preserved;
    /// the AB6 zero-delta gates are the live FMA-contraction tripwire).
    /// `m_out`/`denom_out`/`rowdot_out` are `[tokens·heads]`;
    /// `q`/`k`/`v`/`d_out` are `[seqs·seq, heads·hd]` row-major;
    /// program id == the stats row index `(s·seq + i)·heads + h`.
    #[cutile::entry()]
    pub fn attention_backward_stats_batched<const HD: i32>(
        m_out: &mut Tensor<f32, { [1] }>,
        denom_out: &mut Tensor<f32, { [1] }>,
        rowdot_out: &mut Tensor<f32, { [1] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        d_out: &Tensor<f32, { [-1] }>,
        scale: f32,
        seq: i32,
        heads: i32,
    ) {
        let pid = program_id(0);
        let s = pid / (seq * heads);
        let rem = pid % (seq * heads);
        let i = rem / heads;
        let h = rem % heads;
        let part_q_wide = q.partition(shape![HD]);
        let part_k_wide = k.partition(shape![HD]);
        let part_v_wide = v.partition(shape![HD]);
        let part_do_wide = d_out.partition(shape![HD]);
        let scale_t: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let j_end = i + 1;
        let q_row = (s * seq + i) * heads + h;
        // the [W]-lane hoist: the row-invariant operands loaded ONCE
        let q_t: Tile<f32, { [HD] }> = part_q_wide.load([q_row]);
        let do_t: Tile<f32, { [HD] }> = part_do_wide.load([q_row]);

        // pass 1: the row max over the causal keys (j-ascending)
        let mut m = ninf;
        for j in 0i32..j_end {
            let kt: Tile<f32, { [HD] }> = part_k_wide.load([(s * seq + j) * heads + h]);
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = extract(q_t, [scalar_to_tile(e)]);
                let ke: Tile<f32, { [1] }> = extract(kt, [scalar_to_tile(e)]);
                acc = acc + qe * ke;
            }
            m = maxf(m, acc * scale_t, nan::Disabled, ftz::Disabled);
        }

        // pass 2: exp + denom (the j-ascending sum)
        let mut denom: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..j_end {
            let kt: Tile<f32, { [HD] }> = part_k_wide.load([(s * seq + j) * heads + h]);
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = extract(q_t, [scalar_to_tile(e)]);
                let ke: Tile<f32, { [1] }> = extract(kt, [scalar_to_tile(e)]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            denom = denom + e_j;
        }

        // pass 3: rowdot = Σ_j p_j·dp_j — dp = ⟨d_out_i, v_j⟩
        // e-ascending, probs·dp operand order, j-ascending
        let mut rowdot: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..j_end {
            let kt: Tile<f32, { [HD] }> = part_k_wide.load([(s * seq + j) * heads + h]);
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = extract(q_t, [scalar_to_tile(e)]);
                let ke: Tile<f32, { [1] }> = extract(kt, [scalar_to_tile(e)]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            let p_j = divf(e_j, denom, rounding::NearestEven, ftz::Disabled);
            let vt: Tile<f32, { [HD] }> = part_v_wide.load([(s * seq + j) * heads + h]);
            let mut dp: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let doe: Tile<f32, { [1] }> = extract(do_t, [scalar_to_tile(e)]);
                let ve: Tile<f32, { [1] }> = extract(vt, [scalar_to_tile(e)]);
                dp = dp + doe * ve;
            }
            rowdot = rowdot + p_j * dp;
        }
        m_out.store(m);
        denom_out.store(denom);
        rowdot_out.store(rowdot);
    }

    /// The bit-exact attention BACKWARD — the `d_q` half, the
    /// stash-reading [W]-lane form (dashi #4, the [W]-lane grammar
    /// round): one program per (sequence, head, query row), reading the
    /// row's m/denom/rowdot from the STATS STASH
    /// ([`attention_backward_stats_batched`] computed them once per
    /// row — the same chains this kernel's spike-B form recomputed in
    /// its passes 1-3; bit-identical by construction) and running ONLY
    /// the companion's per-row dq chain: `ds[j] = p_j·(dp[j] −
    /// rowdot)` with `p_j = exp(⟨q_i,k_j⟩·scale − m)/denom`,
    /// `dp[j] = ⟨d_out_i, v_j⟩` (both dots extract-serial e-ascending
    /// over [HD]-wide loads, the q/d_out rows hoisted ONCE), and per
    /// [HD] lane `dq[e] = scale·Σ_j ds[j]·k[j,e]` — j-ascending, the
    /// scale ONCE at the end (the companion's per-e chain verbatim).
    /// The products are GENERIC f32 — the FMA-contraction seam class;
    /// the extract×generic combination is the lm_head L1 pin and the
    /// AB6 zero-delta gates are the live tripwire, FAIL CLOSED on a
    /// tileiras contraction change. `q`/`k`/`v`/`d_out`/`dq` are
    /// `[seqs·seq, heads·hd]` row-major; `m_stats`/`denom_stats`/
    /// `rowdot_stats` are `[tokens·heads]`; program id == the out tile
    /// index `(s·seq + i)·heads + h`.
    #[cutile::entry()]
    pub fn attention_backward_dq_batched<const HD: i32>(
        dq: &mut Tensor<f32, { [HD] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        d_out: &Tensor<f32, { [-1] }>,
        m_stats: &Tensor<f32, { [-1] }>,
        denom_stats: &Tensor<f32, { [-1] }>,
        rowdot_stats: &Tensor<f32, { [-1] }>,
        scale: f32,
        seq: i32,
        heads: i32,
    ) {
        let pid = program_id(0);
        let s = pid / (seq * heads);
        let rem = pid % (seq * heads);
        let i = rem / heads;
        let h = rem % heads;
        let part_k_wide = k.partition(shape![HD]);
        let part_v_wide = v.partition(shape![HD]);
        let part_m = m_stats.partition(shape![1]);
        let part_denom = denom_stats.partition(shape![1]);
        let part_rowdot = rowdot_stats.partition(shape![1]);
        let part_q_wide = q.partition(shape![HD]);
        let part_do_wide = d_out.partition(shape![HD]);
        let scale_t: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        let j_end = i + 1;
        let q_row = (s * seq + i) * heads + h;
        // the stash: the row's stats, computed once by the stats kernel
        let m: Tile<f32, { [1] }> = part_m.load([pid]);
        let denom: Tile<f32, { [1] }> = part_denom.load([pid]);
        let rowdot: Tile<f32, { [1] }> = part_rowdot.load([pid]);
        // the [W]-lane hoist: the row-invariant operands loaded ONCE
        let q_t: Tile<f32, { [HD] }> = part_q_wide.load([q_row]);
        let do_t: Tile<f32, { [HD] }> = part_do_wide.load([q_row]);

        // the companion's dq chain: per [HD] lane dq[e] = scale·Σ_j
        // ds[j]·k[j,e] — j-ascending per lane, the scale ONCE at the end
        let mut dq_acc: Tile<f32, { [HD] }> = broadcast_scalar(0.0_f32, shape![HD]);
        for j in 0i32..j_end {
            let kt: Tile<f32, { [HD] }> = part_k_wide.load([(s * seq + j) * heads + h]);
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = extract(q_t, [scalar_to_tile(e)]);
                let ke: Tile<f32, { [1] }> = extract(kt, [scalar_to_tile(e)]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            let p_j = divf(e_j, denom, rounding::NearestEven, ftz::Disabled);
            let vt: Tile<f32, { [HD] }> = part_v_wide.load([(s * seq + j) * heads + h]);
            let mut dp: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let doe: Tile<f32, { [1] }> = extract(do_t, [scalar_to_tile(e)]);
                let ve: Tile<f32, { [1] }> = extract(vt, [scalar_to_tile(e)]);
                dp = dp + doe * ve;
            }
            let ds_j = p_j * (dp - rowdot);
            let dsb = ds_j.broadcast(shape![HD]);
            dq_acc = dq_acc + dsb * kt;
        }
        let s_b: Tile<f32, { [HD] }> = scale_t.broadcast(shape![HD]);
        dq.store(s_b * dq_acc);
    }

    /// The bit-exact attention BACKWARD — the `d_k`/`d_v` half, the
    /// stash-reading [W]-lane form (dashi #4, the [W]-lane grammar
    /// round): one program per (sequence, head, KEY column), the
    /// companion's cross-row accumulation order verbatim — for fixed
    /// column `j`, `dv[kb+e] += p_ij·d_out[i,e]` and `dk[kb+e] +=
    /// ds_ij·q[i,e]`, i-ASCENDING over the rows that attend `j` (`i =
    /// j..seq`), with the per-pair `p_ij = exp(⟨q_i,k_j⟩·scale −
    /// m_i)/denom_i` and `ds_ij = p_ij·(dp_ij − rowdot_i)` reading the
    /// row stats from the STASH ([`attention_backward_stats_batched`] —
    /// the same chains the spike-B form recomputed per (i, j) pair at
    /// [1]-loads, the 485 μs/launch O(seq²) blowup; bit-identical by
    /// construction) — ONE score dot + ONE dp dot per pair, both
    /// extract-serial e-ascending over [HD]-wide loads (the column's
    /// k/v rows hoisted ONCE, the row's q/d_out loaded wide per i),
    /// and the final `dk *= scale` applied ONCE after all accumulation
    /// (the companion's separate closing pass). The products are
    /// GENERIC f32 — the extract×generic FMA-contraction seam class,
    /// the AB6 gates the live tripwire. `q`/`k`/`v`/`d_out`/`dk`/`dv`
    /// are `[seqs·seq, heads·hd]` row-major; `m_stats`/`denom_stats`/
    /// `rowdot_stats` are `[tokens·heads]` indexed `(s·seq + i)·heads
    /// + h`; program id == the out tile index `(s·seq + j)·heads + h`.
    #[cutile::entry()]
    pub fn attention_backward_dkv_batched<const HD: i32>(
        dk: &mut Tensor<f32, { [HD] }>,
        dv: &mut Tensor<f32, { [HD] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        d_out: &Tensor<f32, { [-1] }>,
        m_stats: &Tensor<f32, { [-1] }>,
        denom_stats: &Tensor<f32, { [-1] }>,
        rowdot_stats: &Tensor<f32, { [-1] }>,
        scale: f32,
        seq: i32,
        heads: i32,
    ) {
        let pid = program_id(0);
        let s = pid / (seq * heads);
        let rem = pid % (seq * heads);
        let j = rem / heads;
        let h = rem % heads;
        let part_q_wide = q.partition(shape![HD]);
        let part_k_wide = k.partition(shape![HD]);
        let part_v_wide = v.partition(shape![HD]);
        let part_do_wide = d_out.partition(shape![HD]);
        let part_m = m_stats.partition(shape![1]);
        let part_denom = denom_stats.partition(shape![1]);
        let part_rowdot = rowdot_stats.partition(shape![1]);
        let scale_t: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        let k_row = (s * seq + j) * heads + h;
        // the [W]-lane hoist: the column's k/v rows loaded ONCE
        let kt: Tile<f32, { [HD] }> = part_k_wide.load([k_row]);
        let vt: Tile<f32, { [HD] }> = part_v_wide.load([k_row]);

        let mut dv_acc: Tile<f32, { [HD] }> = broadcast_scalar(0.0_f32, shape![HD]);
        let mut dk_acc: Tile<f32, { [HD] }> = broadcast_scalar(0.0_f32, shape![HD]);

        // the i-ascending accumulation over the rows attending column j
        for i in j..seq {
            let i_row = (s * seq + i) * heads + h;
            let stats_idx = i_row;
            // the row's stats, stashed once by the stats kernel
            let m: Tile<f32, { [1] }> = part_m.load([stats_idx]);
            let denom: Tile<f32, { [1] }> = part_denom.load([stats_idx]);
            let rowdot: Tile<f32, { [1] }> = part_rowdot.load([stats_idx]);
            let q_t: Tile<f32, { [HD] }> = part_q_wide.load([i_row]);
            let do_t: Tile<f32, { [HD] }> = part_do_wide.load([i_row]);
            // p_ij: the score dot e-ascending, exp, the nearest-even
            // divide onto the stashed denom
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let qe: Tile<f32, { [1] }> = extract(q_t, [scalar_to_tile(e)]);
                let ke: Tile<f32, { [1] }> = extract(kt, [scalar_to_tile(e)]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
            let e_j = bitexact_exp_tile(x);
            let p_ij = divf(e_j, denom, rounding::NearestEven, ftz::Disabled);
            // dp_ij = ⟨d_out_i, v_j⟩ e-ascending (the fixed column's v)
            let mut dp: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..HD {
                let doe: Tile<f32, { [1] }> = extract(do_t, [scalar_to_tile(e)]);
                let ve: Tile<f32, { [1] }> = extract(vt, [scalar_to_tile(e)]);
                dp = dp + doe * ve;
            }
            let ds_ij = p_ij * (dp - rowdot);
            // the accumulation: dv[k_row+e] += p_ij·d_out[i,e];
            // dk[k_row+e] += ds_ij·q[i,e] (the companion's order)
            let pb = p_ij.broadcast(shape![HD]);
            dv_acc = dv_acc + pb * do_t;
            let dsb = ds_ij.broadcast(shape![HD]);
            dk_acc = dk_acc + dsb * q_t;
        }
        // the companion's closing pass: dk *= scale ONCE after all
        // accumulation; dv stored as accumulated
        let s_b: Tile<f32, { [HD] }> = scale_t.broadcast(shape![HD]);
        dk.store(dk_acc * s_b);
        dv.store(dv_acc);
    }

    /// The lm_head forward GEMV (dashi #4, the lm_head rung): for token
    /// `t` and vocab row `i`, `logits[t·v + i] = Σ_l w[i·k + l]·x[t·k +
    /// l]` — the CPU reference's ([`crate::linear::linear_forward`])
    /// l-ascending serial chain, one program per output element (the
    /// rung-1 grid), operands loaded as W-wide tiles consumed serially
    /// via `extract` (the ternary accumulate's wide form). GENERIC f32
    /// products — the FMA-contraction seam is live (the STE-class
    /// argument: the rung-2 gates measured the toolchain uncontracted
    /// at [1] and [W]; THIS extract×generic combination is the rung's
    /// one new pin, gate L1, fail-closed). `x` is `[m, K]` row-major,
    /// `w` is `[n, K]` row-major, `logits` is `[m, n]` row-major.
    /// Requires `K % W == 0` (host-enforced).
    #[cutile::entry()]
    pub fn lm_head_forward_wide<const K: i32, const W: i32>(
        logits: &mut Tensor<f32, { [1] }>,
        x: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        n: i32,
    ) {
        let pid = program_id(0);
        let t = pid / n;
        let i = pid % n;
        let blocks = K / W;
        let part_x = x.partition(shape![W]);
        let part_w = w.partition(shape![W]);
        let x_base = t * blocks;
        let w_base = i * blocks;
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for b in 0i32..blocks {
            let xt: Tile<f32, { [W] }> = part_x.load([x_base + b]);
            let wt: Tile<f32, { [W] }> = part_w.load([w_base + b]);
            for e in 0i32..W {
                let wj: Tile<f32, { [1] }> = extract(wt, [scalar_to_tile(e)]);
                let xj: Tile<f32, { [1] }> = extract(xt, [scalar_to_tile(e)]);
                acc = acc + wj * xj;
            }
        }
        logits.store(acc);
    }

    /// The lm_head input adjoint (the `d_x` half of the production
    /// backward): for token `t` and column `l`,
    /// `d_x[t·K + l] = Σ_i w[i·K + l]·d_y[t·n + i]` — the CPU
    /// reference's i-ascending serial chain, W LANES = W adjacent
    /// output columns (the transpose lane form: the [W] w-tile per row
    /// `i` is CONTIGUOUS, `d_y` read once per row and broadcast;
    /// element-wise tile ops never reorder within a lane — the C1/C2
    /// proven property; generic products, the C2-pinned combination).
    /// The position-(SEQ−1) rows are computed but UNREAD downstream —
    /// the CE kernels' own position-3 class (production's backward
    /// never visits them; the offload's accumulation loops read only
    /// `t in 0..positions`), pinned anyway by L2's per-row compare
    /// (the per-row chain is identical math). `d_y` is `[m, n]`
    /// row-major, `w` is `[n, K]` row-major, `d_x` is `[m, K]`
    /// row-major. Requires `K % W == 0`.
    #[cutile::entry()]
    pub fn lm_head_dx_wide<const K: i32, const W: i32>(
        d_x: &mut Tensor<f32, { [W] }>,
        w: &Tensor<f32, { [-1] }>,
        d_y: &Tensor<f32, { [-1] }>,
        n: i32,
    ) {
        let pid = program_id(0);
        let blocks = K / W;
        let t = pid / blocks;
        let jb = pid % blocks;
        let part_w = w.partition(shape![W]);
        let part_dy = d_y.partition(shape![1]);
        let dy_base = t * n;
        let mut acc: Tile<f32, { [W] }> = broadcast_scalar(0.0_f32, shape![W]);
        for i in 0i32..n {
            let wt: Tile<f32, { [W] }> = part_w.load([i * blocks + jb]);
            let dyi: Tile<f32, { [1] }> = part_dy.load([dy_base + i]);
            let dyb: Tile<f32, { [W] }> = dyi.broadcast(shape![W]);
            acc = acc + wt * dyb;
        }
        d_x.store(acc);
    }

    /// The lm_head weight gradient — the SEGMENTED outer product (the
    /// rung-3 segmented STE's harness-faithful accumulation, minus the
    /// codes/scale): per output element
    /// `acc = 0; for s { S_s = 0; for t in 0..SEQ−1 { S_s += d_y[s·SEQ+t]·x[s·SEQ+t] }; acc += S_s }`
    /// — the two-level (s, t) grouping the production harness performs
    /// (per-sequence scratch accumulated t-ascending from 0, then added
    /// s-ascending into the batch), NOT the flat token chain (B8d's
    /// proven distinction). The inner bound is SEQ−1 EXACTLY: the
    /// position-(SEQ−1) rows have no target — production's backward
    /// never accumulates them (unlike the segmented STE, whose
    /// position-3 d_y rows are exactly zero, the CE backward's d_logits
    /// rows there are `d_loss·p` — nonzero — so the bound must match
    /// production, gated by L3). GENERIC f32 products (the STE-class
    /// seam, C2/B8-pinned combination). `d_y` is `[m, n]` row-major
    /// with `m % SEQ == 0` and sequences contiguous, `x` is `[m, K]`
    /// row-major, `d_w` is `[n, K]` row-major. Requires `K % W == 0`.
    #[cutile::entry()]
    pub fn lm_head_dw_segmented_wide<const K: i32, const W: i32, const SEQ: i32>(
        d_w: &mut Tensor<f32, { [W] }>,
        d_y: &Tensor<f32, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
        m: i32,
        n: i32,
    ) {
        let pid = program_id(0);
        let blocks = K / W;
        let i = pid / blocks;
        let jb = pid % blocks;
        let part_dy = d_y.partition(shape![1]);
        let part_x = x.partition(shape![W]);
        let mut acc: Tile<f32, { [W] }> = broadcast_scalar(0.0_f32, shape![W]);
        let seqs = m / SEQ;
        for s in 0i32..seqs {
            let mut seq_sum: Tile<f32, { [W] }> = broadcast_scalar(0.0_f32, shape![W]);
            for t in 0i32..(SEQ - 1) {
                let xt: Tile<f32, { [W] }> = part_x.load([(s * SEQ + t) * blocks + jb]);
                let dyt: Tile<f32, { [1] }> = part_dy.load([(s * SEQ + t) * n + i]);
                let dyb: Tile<f32, { [W] }> = dyt.broadcast(shape![W]);
                seq_sum = seq_sum + dyb * xt;
            }
            acc = acc + seq_sum;
        }
        d_w.store(acc);
    }

    /// The bitexact-exp construction on a `[W]` lane tile (the silu-glu
    /// class's elementwise form): the IDENTICAL literals and op order
    /// as [`bitexact_exp_tile`], shape-generic — the [1] form stays
    /// untouched for the CE/attention kernels, and the GL gates pin
    /// the [W] form's bit-identity against the CPU construction per W
    /// (fail-closed on a cutile update).
    fn bitexact_exp_tile_w<const W: i32>(x: Tile<f32, { [W] }>) -> Tile<f32, { [W] }> {
        let neg87: Tile<f32, { [W] }> = broadcast_scalar(-87.0_f32, shape![W]);
        let zero: Tile<f32, { [W] }> = broadcast_scalar(0.0_f32, shape![W]);
        let escale: Tile<f32, { [W] }> = broadcast_scalar(0.00390625_f32, shape![W]);
        let r = x * escale;
        let mut p = broadcast_scalar(0.000024801587_f32, shape![W]);
        p = p * r + broadcast_scalar(0.0001984127_f32, shape![W]);
        p = p * r + broadcast_scalar(0.0013888889_f32, shape![W]);
        p = p * r + broadcast_scalar(0.008333333_f32, shape![W]);
        p = p * r + broadcast_scalar(0.041666668_f32, shape![W]);
        p = p * r + broadcast_scalar(0.16666667_f32, shape![W]);
        p = p * r + broadcast_scalar(0.5_f32, shape![W]);
        p = p * r + broadcast_scalar(1.0_f32, shape![W]);
        p = p * r + broadcast_scalar(1.0_f32, shape![W]);
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        p = p * p;
        select(lt_tile(x, neg87), zero, p)
    }

    /// The silu-glu forward, the W-LANE elementwise form (dashi #4,
    /// the silu-glu rung): per element the CPU companion
    /// [`silu_glu_forward_bitexact`]'s op sequence verbatim —
    /// `s = 1/(1+exp(−g))` (exp = the [W] bitexact construction; the
    /// div at IEEE nearest-even, denormals unflushed — the rmsnorm/
    /// CE-class pins), `out = (g·s)·u` (silu then the up product, the
    /// companion's left-associative forms). ELEMENTWISE: element-wise
    /// tile ops never reorder within a lane (C1), so each element runs
    /// the companion's own serial chain — no cross-program reduction
    /// anywhere. The mul+add pairs ride the STE-class
    /// uncontracted-toolchain pin (GL1/GL2 gate them per W,
    /// fail-closed). `gu` is `[2n]` (g at 0, u at n) read via
    /// explicitly-indexed tile loads; `h` is `[n]`. Requires
    /// `n % W == 0` (host-enforced).
    #[cutile::entry()]
    pub fn silu_glu_forward_wide<const W: i32>(
        h: &mut Tensor<f32, { [W] }>,
        gu: &Tensor<f32, { [-1] }>,
        n: i32,
    ) {
        let pid = program_id(0);
        let blocks = n / W;
        let part_gu = gu.partition(shape![W]);
        let gt: Tile<f32, { [W] }> = part_gu.load([pid]);
        let ut: Tile<f32, { [W] }> = part_gu.load([blocks + pid]);
        let one: Tile<f32, { [W] }> = broadcast_scalar(1.0_f32, shape![W]);
        let s = divf(
            one,
            one + bitexact_exp_tile_w(negf(gt)),
            rounding::NearestEven,
            ftz::Disabled,
        );
        let sil = gt * s;
        h.store(sil * ut);
    }

    /// The silu-glu backward, the W-LANE elementwise form: per element
    /// the CPU companion [`silu_glu_backward_bitexact`]'s op sequence
    /// verbatim — `s = 1/(1+exp(−g))`, then
    /// `silu' = s·(1 + g·(1−s))` (the one definition the GLU and MLGRU
    /// backwards share, exp swapped), `d_g = (d_out·u)·silu'` and
    /// `d_u = d_out·(g·s)` (the companion's left-associative forms).
    /// ELEMENTWISE — no ordering constraint, no segmentation, no
    /// t-bound (unlike the lm_head d_w: every element is visited in
    /// both arms). `gu` is `[2n]` (g at 0, u at n), `d_out` is `[n]`;
    /// `d_g`/`d_u` are the two `[n]` slot views of the `[2n]` dgu
    /// buffer (host-side slot views, the gate/up-forward pattern).
    /// Requires `n % W == 0` (host-enforced).
    #[cutile::entry()]
    pub fn silu_glu_backward_wide<const W: i32>(
        d_g: &mut Tensor<f32, { [W] }>,
        d_u: &mut Tensor<f32, { [W] }>,
        gu: &Tensor<f32, { [-1] }>,
        d_out: &Tensor<f32, { [-1] }>,
        n: i32,
    ) {
        let pid = program_id(0);
        let blocks = n / W;
        let part_gu = gu.partition(shape![W]);
        let part_do = d_out.partition(shape![W]);
        let gt: Tile<f32, { [W] }> = part_gu.load([pid]);
        let ut: Tile<f32, { [W] }> = part_gu.load([blocks + pid]);
        let dot: Tile<f32, { [W] }> = part_do.load([pid]);
        let one: Tile<f32, { [W] }> = broadcast_scalar(1.0_f32, shape![W]);
        let s = divf(
            one,
            one + bitexact_exp_tile_w(negf(gt)),
            rounding::NearestEven,
            ftz::Disabled,
        );
        let sp = s * (one + gt * (one - s));
        d_g.store(dot * ut * sp);
        d_u.store(dot * (gt * s));
    }
}

/// Host-side dispatcher for the rung-4 kernel family (the
/// `CutileTernary` pattern): one stream, shape validation,
/// const-generic launches. Construct from the SAME stream the offload
/// owns when the kernels join the offloaded step.
pub struct CutileRung4 {
    stream: Arc<Stream>,
}

unsafe impl Send for CutileRung4 {}
unsafe impl Sync for CutileRung4 {}

impl CutileRung4 {
    pub fn from_stream(stream: Arc<Stream>) -> Self {
        CutileRung4 { stream }
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// `rmsnorm_forward` over `rows` rows of width `d` (one program per
    /// row). Fails closed on shape mismatch or launch error.
    pub fn rmsnorm_forward_into(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        if d == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < rows * d || x.size() < rows * d || w.size() < d {
            return Err(KernelError::Shape {
                expected: rows * d,
                got: out.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(rows * d) as i32],
                vec![1],
            )
        };
        kernels::rmsnorm_forward(
            out_view.partition([d]),
            Arc::clone(x),
            Arc::clone(w),
            eps,
            d as f32,
        )
        .generics(vec![d.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::rmsnorm_forward_into`] enqueued WITHOUT
    /// blocking the host — [`DeviceOp::async_on`] just enqueues while
    /// [`DeviceOp::sync_on`] executes-and-blocks (its trait contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `out`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn rmsnorm_forward_async_on(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        if d == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < rows * d || x.size() < rows * d || w.size() < d {
            return Err(KernelError::Shape {
                expected: rows * d,
                got: out.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(rows * d) as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::rmsnorm_forward(
                out_view.partition([d]),
                Arc::clone(x),
                Arc::clone(w),
                eps,
                d as f32,
            )
            .generics(vec![d.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The batched multi-head attention BACKWARD, the [W]-lane grammar
    /// form (dashi #4, the [W]-lane grammar round): THREE launches —
    /// [`kernels::attention_backward_stats_batched`] (one program per
    /// (sequence, head, query row): the row's m/denom/rowdot computed
    /// ONCE and stashed), then
    /// [`kernels::attention_backward_dq_batched`] (the stash-reading
    /// dq chain), then
    /// [`kernels::attention_backward_dkv_batched`] (the stash-reading
    /// per-column accumulation) — bit-identical to the per-sequence CPU
    /// companion ([`attention_backward_bitexact`], the FD-gated
    /// reference) by the op-sequence construction; the probe battery's
    /// AB6 arms gate the ZERO delta, the G19 fingerprint records the
    /// new stats surface, and G17 stays IDENTICAL (the family's
    /// dq/dk/dv outputs unchanged). `dq`/`dk`/`dv` are caller-owned
    /// `[tokens, d_all]` buffers (the offload passes `dqv` slot views);
    /// `stats` is a caller-owned `[3·tokens·heads]` scratch (m at
    /// `[0..th)`, denom at `[th..2·th)`, rowdot at `[2·th..3·th)`,
    /// th = tokens·heads — reusable per layer: single-stream FIFO
    /// order means each layer's stats launch overwrites before its
    /// consumers read); the dkv launch reads no output of the dq
    /// launch, both read only the stats launch's outputs.
    pub fn attention_backward_batched_into(
        &self,
        dq: &Tensor<f32>,
        dk: &Tensor<f32>,
        dv: &Tensor<f32>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        d_out: &Arc<Tensor<f32>>,
        stats: &Tensor<f32>,
        seqs: usize,
        seq: usize,
        heads: usize,
        hd: usize,
        d_all: usize,
    ) -> Result<(), KernelError> {
        let tokens = seqs * seq;
        let th = tokens * heads;
        if hd == 0 || tokens == 0 || heads == 0 || d_all != heads * hd {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if dq.size() < tokens * d_all
            || dk.size() < tokens * d_all
            || dv.size() < tokens * d_all
            || q.size() < tokens * d_all
            || k.size() < tokens * d_all
            || v.size() < tokens * d_all
            || d_out.size() < tokens * d_all
            || stats.size() < 3 * th
        {
            return Err(KernelError::Shape {
                expected: tokens * d_all,
                got: dq.size(),
            });
        }
        let stream = &self.stream;
        let mk_view = |t: &Tensor<f32>| -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    t.context().clone(),
                    vec![(tokens * d_all) as i32],
                    vec![1],
                )
            }
        };
        // the production kernel's OWN host-side scale form — identical
        // bits on both sides by construction (the forward wrapper's rule)
        let scale = 1.0f32 / (hd as f32).sqrt();
        let stats_view =
            |off: usize| -> Tensor<f32> { crate::cutile_ternary::slot_view_f32(stats, off, th) };
        kernels::attention_backward_stats_batched(
            stats_view(0).partition([1]),
            stats_view(th).partition([1]),
            stats_view(2 * th).partition([1]),
            Arc::clone(q),
            Arc::clone(k),
            Arc::clone(v),
            Arc::clone(d_out),
            scale,
            seq as i32,
            heads as i32,
        )
        .generics(vec![hd.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        kernels::attention_backward_dq_batched(
            mk_view(dq).partition([hd]),
            Arc::clone(q),
            Arc::clone(k),
            Arc::clone(v),
            Arc::clone(d_out),
            Arc::new(stats_view(0)),
            Arc::new(stats_view(th)),
            Arc::new(stats_view(2 * th)),
            scale,
            seq as i32,
            heads as i32,
        )
        .generics(vec![hd.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        kernels::attention_backward_dkv_batched(
            mk_view(dk).partition([hd]),
            mk_view(dv).partition([hd]),
            Arc::clone(q),
            Arc::clone(k),
            Arc::clone(v),
            Arc::clone(d_out),
            Arc::new(stats_view(0)),
            Arc::new(stats_view(th)),
            Arc::new(stats_view(2 * th)),
            scale,
            seq as i32,
            heads as i32,
        )
        .generics(vec![hd.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the [W]-lane grammar round):
    /// the same THREE-launch chain as
    /// [`Self::attention_backward_batched_into`] (stats → dq → dkv)
    /// enqueued WITHOUT blocking the host.
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `dq`/`dk`/`dv`/`stats`,
    /// keep every submitted resource alive until then, and order
    /// conflicting accesses (the offload's whole-step dependency
    /// analysis: FIFO single-stream order, struct-owned buffers, d2h
    /// joins at every host-consumption site).
    pub unsafe fn attention_backward_batched_async_on(
        &self,
        dq: &Tensor<f32>,
        dk: &Tensor<f32>,
        dv: &Tensor<f32>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        d_out: &Arc<Tensor<f32>>,
        stats: &Tensor<f32>,
        seqs: usize,
        seq: usize,
        heads: usize,
        hd: usize,
        d_all: usize,
    ) -> Result<(), KernelError> {
        let tokens = seqs * seq;
        let th = tokens * heads;
        if hd == 0 || tokens == 0 || heads == 0 || d_all != heads * hd {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if dq.size() < tokens * d_all
            || dk.size() < tokens * d_all
            || dv.size() < tokens * d_all
            || q.size() < tokens * d_all
            || k.size() < tokens * d_all
            || v.size() < tokens * d_all
            || d_out.size() < tokens * d_all
            || stats.size() < 3 * th
        {
            return Err(KernelError::Shape {
                expected: tokens * d_all,
                got: dq.size(),
            });
        }
        let stream = &self.stream;
        let mk_view = |t: &Tensor<f32>| -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    t.context().clone(),
                    vec![(tokens * d_all) as i32],
                    vec![1],
                )
            }
        };
        // the production kernel's OWN host-side scale form — identical
        // bits on both sides by construction (the forward wrapper's rule)
        let scale = 1.0f32 / (hd as f32).sqrt();
        let stats_view =
            |off: usize| -> Tensor<f32> { crate::cutile_ternary::slot_view_f32(stats, off, th) };
        // the three launches enqueued async, FIFO same-stream — the
        // consumers read only the stats launch's outputs (the async_on
        // contract's single-stream clause)
        unsafe {
            kernels::attention_backward_stats_batched(
                stats_view(0).partition([1]),
                stats_view(th).partition([1]),
                stats_view(2 * th).partition([1]),
                Arc::clone(q),
                Arc::clone(k),
                Arc::clone(v),
                Arc::clone(d_out),
                scale,
                seq as i32,
                heads as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        unsafe {
            kernels::attention_backward_dq_batched(
                mk_view(dq).partition([hd]),
                Arc::clone(q),
                Arc::clone(k),
                Arc::clone(v),
                Arc::clone(d_out),
                Arc::new(stats_view(0)),
                Arc::new(stats_view(th)),
                Arc::new(stats_view(2 * th)),
                scale,
                seq as i32,
                heads as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        unsafe {
            kernels::attention_backward_dkv_batched(
                mk_view(dk).partition([hd]),
                mk_view(dv).partition([hd]),
                Arc::clone(q),
                Arc::clone(k),
                Arc::clone(v),
                Arc::clone(d_out),
                Arc::new(stats_view(0)),
                Arc::new(stats_view(th)),
                Arc::new(stats_view(2 * th)),
                scale,
                seq as i32,
                heads as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// `rmsnorm_backward` over `rows` rows of width `d` (one program per
    /// row; both `d_x` and `d_w` written). Fails closed on shape
    /// mismatch or launch error.
    pub fn rmsnorm_backward_into(
        &self,
        d_x: &Tensor<f32>,
        d_w: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        d_out: &Arc<Tensor<f32>>,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        if d == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < rows * d || d_w.size() < rows * d {
            return Err(KernelError::Shape {
                expected: rows * d,
                got: d_x.size(),
            });
        }
        let stream = &self.stream;
        let mk_view = |t: &Tensor<f32>| -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    t.context().clone(),
                    vec![(rows * d) as i32],
                    vec![1],
                )
            }
        };
        kernels::rmsnorm_backward(
            mk_view(d_x).partition([d]),
            mk_view(d_w).partition([d]),
            Arc::clone(x),
            Arc::clone(w),
            Arc::clone(d_out),
            eps,
            d as f32,
        )
        .generics(vec![d.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::rmsnorm_backward_into`] enqueued WITHOUT
    /// blocking the host — [`DeviceOp::async_on`] just enqueues while
    /// [`DeviceOp::sync_on`] executes-and-blocks (its trait contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_x`/`d_w`, keep every
    /// submitted resource alive until then, and order conflicting
    /// accesses. The offload's whole-step dependency analysis (dashi #4,
    /// the sweep's design note) establishes all three by construction:
    /// single-stream FIFO order, struct-owned buffers, the d2h joins at
    /// every host-consumption site.
    pub unsafe fn rmsnorm_backward_async_on(
        &self,
        d_x: &Tensor<f32>,
        d_w: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        d_out: &Arc<Tensor<f32>>,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        if d == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < rows * d || d_w.size() < rows * d {
            return Err(KernelError::Shape {
                expected: rows * d,
                got: d_x.size(),
            });
        }
        let stream = &self.stream;
        let mk_view = |t: &Tensor<f32>| -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    t.context().clone(),
                    vec![(rows * d) as i32],
                    vec![1],
                )
            }
        };
        unsafe {
            kernels::rmsnorm_backward(
                mk_view(d_x).partition([d]),
                mk_view(d_w).partition([d]),
                Arc::clone(x),
                Arc::clone(w),
                Arc::clone(d_out),
                eps,
                d as f32,
            )
            .generics(vec![d.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The bit-exact attention head forward over `t` query rows of head
    /// dim `d` (one program per row). Fails closed on shape mismatch or
    /// launch error.
    pub fn attention_forward_bitexact_into(
        &self,
        out: &Tensor<f32>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        t: usize,
        d: usize,
    ) -> Result<(), KernelError> {
        if d == 0 || t == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < t * d || q.size() < t * d || k.size() < t * d || v.size() < t * d {
            return Err(KernelError::Shape {
                expected: t * d,
                got: out.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(t * d) as i32],
                vec![1],
            )
        };
        // the production kernel's OWN host-side scale form — identical
        // bits on both sides by construction
        let scale = 1.0f32 / (d as f32).sqrt();
        kernels::attention_forward_bitexact(
            out_view.partition([d]),
            Arc::clone(q),
            Arc::clone(k),
            Arc::clone(v),
            scale,
        )
        .generics(vec![d.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The bit-exact attention forward over the FULL batched multi-head
    /// layout: `seqs` sequences of `seq` tokens, `heads` heads of dim
    /// `hd` (`d_all = heads·hd`), one program per (sequence, head,
    /// query row) — the causal block-diagonal form, gated vs the
    /// multi-head companion at ZERO delta by the probe battery's AB
    /// arms. Fails closed on shape mismatch or launch error.
    pub fn attention_forward_batched_into(
        &self,
        out: &Tensor<f32>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        seqs: usize,
        seq: usize,
        heads: usize,
        hd: usize,
        d_all: usize,
    ) -> Result<(), KernelError> {
        let tokens = seqs * seq;
        if hd == 0 || tokens == 0 || heads == 0 || d_all != heads * hd {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < tokens * d_all
            || q.size() < tokens * d_all
            || k.size() < tokens * d_all
            || v.size() < tokens * d_all
        {
            return Err(KernelError::Shape {
                expected: tokens * d_all,
                got: out.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(tokens * d_all) as i32],
                vec![1],
            )
        };
        // the production kernel's OWN host-side scale form — identical
        // bits on both sides by construction
        let scale = 1.0f32 / (hd as f32).sqrt();
        kernels::attention_forward_batched(
            out_view.partition([hd]),
            Arc::clone(q),
            Arc::clone(k),
            Arc::clone(v),
            scale,
            seq as i32,
            heads as i32,
            d_all as i32,
        )
        .generics(vec![hd.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::attention_forward_batched_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `out`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn attention_forward_batched_async_on(
        &self,
        out: &Tensor<f32>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        seqs: usize,
        seq: usize,
        heads: usize,
        hd: usize,
        d_all: usize,
    ) -> Result<(), KernelError> {
        let tokens = seqs * seq;
        if hd == 0 || tokens == 0 || heads == 0 || d_all != heads * hd {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < tokens * d_all
            || q.size() < tokens * d_all
            || k.size() < tokens * d_all
            || v.size() < tokens * d_all
        {
            return Err(KernelError::Shape {
                expected: tokens * d_all,
                got: out.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(tokens * d_all) as i32],
                vec![1],
            )
        };
        // the production kernel's OWN host-side scale form — identical
        // bits on both sides by construction
        let scale = 1.0f32 / (hd as f32).sqrt();
        unsafe {
            kernels::attention_forward_batched(
                out_view.partition([hd]),
                Arc::clone(q),
                Arc::clone(k),
                Arc::clone(v),
                scale,
                seq as i32,
                heads as i32,
                d_all as i32,
            )
            .generics(vec![hd.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The bit-exact softmax-CE forward over `rows` rows of vocab `v`
    /// (one program per row). Fails closed on shape mismatch or launch
    /// error.
    pub fn softmax_ce_forward_bitexact_into(
        &self,
        loss: &Tensor<f32>,
        logits: &Arc<Tensor<f32>>,
        target_logits: &Arc<Tensor<f32>>,
        rows: usize,
        v: usize,
    ) -> Result<(), KernelError> {
        if v == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if logits.size() < rows * v || target_logits.size() < rows || loss.size() < rows {
            return Err(KernelError::Shape {
                expected: rows,
                got: loss.size(),
            });
        }
        let stream = &self.stream;
        let loss_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                loss.device_pointer().cu_deviceptr(),
                loss.context().clone(),
                vec![rows as i32],
                vec![1],
            )
        };
        kernels::softmax_ce_forward_bitexact(
            loss_view.partition([1]),
            Arc::clone(logits),
            Arc::clone(target_logits),
            v as i32,
        )
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::softmax_ce_forward_bitexact_into`]
    /// enqueued WITHOUT blocking the host — [`DeviceOp::async_on`] just
    /// enqueues while [`DeviceOp::sync_on`] executes-and-blocks (its
    /// trait contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `loss`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn softmax_ce_forward_bitexact_async_on(
        &self,
        loss: &Tensor<f32>,
        logits: &Arc<Tensor<f32>>,
        target_logits: &Arc<Tensor<f32>>,
        rows: usize,
        v: usize,
    ) -> Result<(), KernelError> {
        if v == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if logits.size() < rows * v || target_logits.size() < rows || loss.size() < rows {
            return Err(KernelError::Shape {
                expected: rows,
                got: loss.size(),
            });
        }
        let stream = &self.stream;
        let loss_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                loss.device_pointer().cu_deviceptr(),
                loss.context().clone(),
                vec![rows as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::softmax_ce_forward_bitexact(
                loss_view.partition([1]),
                Arc::clone(logits),
                Arc::clone(target_logits),
                v as i32,
            )
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The bit-exact softmax-CE backward over `rows` rows of vocab `v`
    /// (one program per row; `delta` is the host-staged one-hot target
    /// rows, `[rows, v]`). Fails closed on shape mismatch or launch
    /// error.
    pub fn softmax_ce_backward_bitexact_into(
        &self,
        d_logits: &Tensor<f32>,
        logits: &Arc<Tensor<f32>>,
        delta: &Arc<Tensor<f32>>,
        stats: &Tensor<f32>,
        d_loss: f32,
        rows: usize,
        v: usize,
    ) -> Result<(), KernelError> {
        if v == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_logits.size() < rows * v
            || logits.size() < rows * v
            || delta.size() < rows * v
            || stats.size() < 2 * rows
        {
            return Err(KernelError::Shape {
                expected: rows * v,
                got: d_logits.size(),
            });
        }
        let stream = &self.stream;
        let dl_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_logits.device_pointer().cu_deviceptr(),
                d_logits.context().clone(),
                vec![(rows * v) as i32],
                vec![1],
            )
        };
        // the stats split (dashi #4, the CE-bwd form round): the m/s
        // chains computed ONCE per row (grid = rows), then the apply
        // kernel reads the stash — FIFO same-stream order
        kernels::softmax_ce_stats_bitexact(
            crate::cutile_ternary::slot_view_f32(stats, 0, rows).partition([1]),
            crate::cutile_ternary::slot_view_f32(stats, rows, rows).partition([1]),
            Arc::clone(logits),
            v as i32,
        )
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        kernels::softmax_ce_backward_bitexact(
            dl_view.partition([1]),
            Arc::clone(logits),
            Arc::clone(delta),
            Arc::new(crate::cutile_ternary::slot_view_f32(stats, 0, rows)),
            Arc::new(crate::cutile_ternary::slot_view_f32(stats, rows, rows)),
            d_loss,
            v as i32,
        )
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::softmax_ce_backward_bitexact_into`]
    /// enqueued WITHOUT blocking the host — [`DeviceOp::async_on`] just
    /// enqueues while [`DeviceOp::sync_on`] executes-and-blocks (its
    /// trait contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_logits`, keep every
    /// submitted resource alive until then, and order conflicting
    /// accesses. The offload's whole-step dependency analysis (dashi #4,
    /// the sweep's design note) establishes all three by construction:
    /// single-stream FIFO order, struct-owned buffers, the d2h joins at
    /// every host-consumption site.
    pub unsafe fn softmax_ce_backward_bitexact_async_on(
        &self,
        d_logits: &Tensor<f32>,
        logits: &Arc<Tensor<f32>>,
        delta: &Arc<Tensor<f32>>,
        stats: &Tensor<f32>,
        d_loss: f32,
        rows: usize,
        v: usize,
    ) -> Result<(), KernelError> {
        if v == 0 || rows == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_logits.size() < rows * v
            || logits.size() < rows * v
            || delta.size() < rows * v
            || stats.size() < 2 * rows
        {
            return Err(KernelError::Shape {
                expected: rows * v,
                got: d_logits.size(),
            });
        }
        let stream = &self.stream;
        let dl_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_logits.device_pointer().cu_deviceptr(),
                d_logits.context().clone(),
                vec![(rows * v) as i32],
                vec![1],
            )
        };
        // the stats split (dashi #4, the CE-bwd form round): BOTH
        // launches enqueued async — FIFO same-stream order is the
        // apply kernel's stash dependency (the async_on contract's
        // single-stream clause)
        unsafe {
            kernels::softmax_ce_stats_bitexact(
                crate::cutile_ternary::slot_view_f32(stats, 0, rows).partition([1]),
                crate::cutile_ternary::slot_view_f32(stats, rows, rows).partition([1]),
                Arc::clone(logits),
                v as i32,
            )
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        unsafe {
            kernels::softmax_ce_backward_bitexact(
                dl_view.partition([1]),
                Arc::clone(logits),
                Arc::clone(delta),
                Arc::new(crate::cutile_ternary::slot_view_f32(stats, 0, rows)),
                Arc::new(crate::cutile_ternary::slot_view_f32(stats, rows, rows)),
                d_loss,
                v as i32,
            )
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The lm_head forward GEMV over `m` tokens of `n` vocab rows and
    /// `k` reduction depth (one program per output element, the
    /// extract-wide form). Fails closed on shape mismatch, `k % w !=
    /// 0`, or launch error.
    pub fn lm_head_forward_wide_into(
        &self,
        logits: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w_lane == 0 || k % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if logits.size() < m * n || x.size() < m * k || w.size() < n * k {
            return Err(KernelError::Shape {
                expected: m * n,
                got: logits.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                logits.device_pointer().cu_deviceptr(),
                logits.context().clone(),
                vec![(m * n) as i32],
                vec![1],
            )
        };
        kernels::lm_head_forward_wide(
            out_view.partition([1]),
            Arc::clone(x),
            Arc::clone(w),
            n as i32,
        )
        .generics(vec![k.to_string(), w_lane.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::lm_head_forward_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `logits`, keep every
    /// submitted resource alive until then, and order conflicting
    /// accesses. The offload's whole-step dependency analysis (dashi #4,
    /// the sweep's design note) establishes all three by construction:
    /// single-stream FIFO order, struct-owned buffers, the d2h joins at
    /// every host-consumption site.
    pub unsafe fn lm_head_forward_wide_async_on(
        &self,
        logits: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        w: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w_lane == 0 || k % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if logits.size() < m * n || x.size() < m * k || w.size() < n * k {
            return Err(KernelError::Shape {
                expected: m * n,
                got: logits.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                logits.device_pointer().cu_deviceptr(),
                logits.context().clone(),
                vec![(m * n) as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::lm_head_forward_wide(
                out_view.partition([1]),
                Arc::clone(x),
                Arc::clone(w),
                n as i32,
            )
            .generics(vec![k.to_string(), w_lane.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The lm_head input adjoint over `m` tokens (the lane form, W
    /// adjacent columns per program; the position-(seq−1) rows are
    /// computed but unread — the CE kernels' own class). Fails closed
    /// on shape mismatch, `k % w != 0`, or launch error.
    pub fn lm_head_dx_wide_into(
        &self,
        d_x: &Tensor<f32>,
        w: &Arc<Tensor<f32>>,
        d_y: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w_lane == 0 || k % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < m * k || w.size() < n * k || d_y.size() < m * n {
            return Err(KernelError::Shape {
                expected: m * k,
                got: d_x.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_x.device_pointer().cu_deviceptr(),
                d_x.context().clone(),
                vec![(m * k) as i32],
                vec![1],
            )
        };
        kernels::lm_head_dx_wide(
            out_view.partition([w_lane]),
            Arc::clone(w),
            Arc::clone(d_y),
            n as i32,
        )
        .generics(vec![k.to_string(), w_lane.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::lm_head_dx_wide_into`] enqueued WITHOUT
    /// blocking the host — [`DeviceOp::async_on`] just enqueues while
    /// [`DeviceOp::sync_on`] executes-and-blocks (its trait contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_x`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn lm_head_dx_wide_async_on(
        &self,
        d_x: &Tensor<f32>,
        w: &Arc<Tensor<f32>>,
        d_y: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w_lane == 0 || k % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < m * k || w.size() < n * k || d_y.size() < m * n {
            return Err(KernelError::Shape {
                expected: m * k,
                got: d_x.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_x.device_pointer().cu_deviceptr(),
                d_x.context().clone(),
                vec![(m * k) as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::lm_head_dx_wide(
                out_view.partition([w_lane]),
                Arc::clone(w),
                Arc::clone(d_y),
                n as i32,
            )
            .generics(vec![k.to_string(), w_lane.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The lm_head SEGMENTED weight gradient over `m` tokens in
    /// `m/seq` sequences (the two-level (s, t) accumulation the
    /// harness performs; the inner bound is `seq − 1` exactly — the
    /// position-(SEQ−1) rows have no target). Fails closed on shape
    /// mismatch, `k % w != 0`, `m % seq != 0`, or launch error.
    pub fn lm_head_dw_segmented_wide_into(
        &self,
        d_w: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        seq: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w_lane == 0 || seq == 0 || k % w_lane != 0 || m % seq != 0
        {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_w.size() < n * k || d_y.size() < m * n || x.size() < m * k {
            return Err(KernelError::Shape {
                expected: n * k,
                got: d_w.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_w.device_pointer().cu_deviceptr(),
                d_w.context().clone(),
                vec![(n * k) as i32],
                vec![1],
            )
        };
        kernels::lm_head_dw_segmented_wide(
            out_view.partition([w_lane]),
            Arc::clone(d_y),
            Arc::clone(x),
            m as i32,
            n as i32,
        )
        .generics(vec![k.to_string(), w_lane.to_string(), seq.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::lm_head_dw_segmented_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_w`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn lm_head_dw_segmented_wide_async_on(
        &self,
        d_w: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        seq: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w_lane == 0 || seq == 0 || k % w_lane != 0 || m % seq != 0
        {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_w.size() < n * k || d_y.size() < m * n || x.size() < m * k {
            return Err(KernelError::Shape {
                expected: n * k,
                got: d_w.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_w.device_pointer().cu_deviceptr(),
                d_w.context().clone(),
                vec![(n * k) as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::lm_head_dw_segmented_wide(
                out_view.partition([w_lane]),
                Arc::clone(d_y),
                Arc::clone(x),
                m as i32,
                n as i32,
            )
            .generics(vec![k.to_string(), w_lane.to_string(), seq.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The silu-glu forward over `n` elements (the W-lane elementwise
    /// form; `gu` is `[2n]`: g at 0, u at n; `h` is `[n]`). Fails
    /// closed on shape mismatch, `n % w != 0`, or launch error.
    pub fn silu_glu_forward_wide_into(
        &self,
        h: &Tensor<f32>,
        gu: &Arc<Tensor<f32>>,
        n: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if n == 0 || w_lane == 0 || n % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if h.size() < n || gu.size() < 2 * n {
            return Err(KernelError::Shape {
                expected: n,
                got: h.size(),
            });
        }
        let stream = &self.stream;
        let h_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                h.device_pointer().cu_deviceptr(),
                h.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        kernels::silu_glu_forward_wide(h_view.partition([w_lane]), Arc::clone(gu), n as i32)
            .generics(vec![w_lane.to_string()])
            .sync_on(stream)
            .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::silu_glu_forward_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `h`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn silu_glu_forward_wide_async_on(
        &self,
        h: &Tensor<f32>,
        gu: &Arc<Tensor<f32>>,
        n: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if n == 0 || w_lane == 0 || n % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if h.size() < n || gu.size() < 2 * n {
            return Err(KernelError::Shape {
                expected: n,
                got: h.size(),
            });
        }
        let stream = &self.stream;
        let h_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                h.device_pointer().cu_deviceptr(),
                h.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::silu_glu_forward_wide(h_view.partition([w_lane]), Arc::clone(gu), n as i32)
                .generics(vec![w_lane.to_string()])
                .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The silu-glu backward over `n` elements (the W-lane elementwise
    /// form; `dgu` is the `[2n]` output — d_g at 0, d_u at n — written
    /// through the two slot views; `gu` is `[2n]`, `d_out` is `[n]`).
    /// Fails closed on shape mismatch, `n % w != 0`, or launch error.
    pub fn silu_glu_backward_wide_into(
        &self,
        dgu: &Tensor<f32>,
        gu: &Arc<Tensor<f32>>,
        d_out: &Arc<Tensor<f32>>,
        n: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if n == 0 || w_lane == 0 || n % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if dgu.size() < 2 * n || gu.size() < 2 * n || d_out.size() < n {
            return Err(KernelError::Shape {
                expected: 2 * n,
                got: dgu.size(),
            });
        }
        let stream = &self.stream;
        let dg_view = crate::cutile_ternary::slot_view_f32(dgu, 0, n);
        let du_view = crate::cutile_ternary::slot_view_f32(dgu, n, n);
        kernels::silu_glu_backward_wide(
            dg_view.partition([w_lane]),
            du_view.partition([w_lane]),
            Arc::clone(gu),
            Arc::clone(d_out),
            n as i32,
        )
        .generics(vec![w_lane.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::silu_glu_backward_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `dgu`, keep every submitted
    /// resource alive until then, and order conflicting accesses. The
    /// offload's whole-step dependency analysis (dashi #4, the sweep's
    /// design note) establishes all three by construction: single-stream
    /// FIFO order, struct-owned buffers, the d2h joins at every
    /// host-consumption site.
    pub unsafe fn silu_glu_backward_wide_async_on(
        &self,
        dgu: &Tensor<f32>,
        gu: &Arc<Tensor<f32>>,
        d_out: &Arc<Tensor<f32>>,
        n: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        if n == 0 || w_lane == 0 || n % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if dgu.size() < 2 * n || gu.size() < 2 * n || d_out.size() < n {
            return Err(KernelError::Shape {
                expected: 2 * n,
                got: dgu.size(),
            });
        }
        let stream = &self.stream;
        let dg_view = crate::cutile_ternary::slot_view_f32(dgu, 0, n);
        let du_view = crate::cutile_ternary::slot_view_f32(dgu, n, n);
        unsafe {
            kernels::silu_glu_backward_wide(
                dg_view.partition([w_lane]),
                du_view.partition([w_lane]),
                Arc::clone(gu),
                Arc::clone(d_out),
                n as i32,
            )
            .generics(vec![w_lane.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }
}

/// The bit-exact attention companion (dashi #4 rung 4 class 2, behind
/// `cutile`): the PRODUCTION single-head attention forward's op
/// sequence verbatim (the row-softmax pipeline of
/// [`crate::attention::attention_row_probs`]) with the ONE
/// transcendental swapped — exp is
/// [`crate::cutile_ternary::bitexact_exp`] (the shared fixed-order
/// polynomial). The production CPU paths are untouched; the gate
/// proves the GPU kernel ≡ this companion at ZERO delta, and the
/// accuracy arm records the companion-vs-production seam (the exp
/// construction's ~1.4e-5 relative). `probs_out` is `[t*t]` row-major
/// (row `i` at `i*t..`, entries `j > i` zeroed).
pub fn attention_head_forward_bitexact(
    t: usize,
    d: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    probs_out: &mut [f32],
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
    assert_eq!(
        probs_out.len(),
        t * t,
        "probs: {} elements, expected {}x{}",
        probs_out.len(),
        t,
        t
    );
    assert!(t >= 1, "attention needs at least one token");
    assert!(d >= 1, "head dim must be >= 1");
    let scale = 1.0f32 / (d as f32).sqrt();
    for i in 0..t {
        for j in 0..t {
            probs_out[i * t + j] = 0.0;
        }
        for j in 0..=i {
            let mut acc = 0.0f32;
            for e in 0..d {
                acc += q[i * d + e] * k[j * d + e];
            }
            probs_out[i * t + j] = acc * scale;
        }
        let mut m = f32::NEG_INFINITY;
        for j in 0..=i {
            m = m.max(probs_out[i * t + j]);
        }
        let mut denom = 0.0f32;
        for j in 0..=i {
            probs_out[i * t + j] = crate::cutile_ternary::bitexact_exp(probs_out[i * t + j] - m);
            denom += probs_out[i * t + j];
        }
        for j in 0..=i {
            probs_out[i * t + j] /= denom;
        }
        for e in 0..d {
            out[i * d + e] = 0.0;
        }
        for j in 0..=i {
            let p = probs_out[i * t + j];
            for e in 0..d {
                out[i * d + e] += p * v[j * d + e];
            }
        }
    }
}

/// The Newton-log construction (dashi #4 rung 4 class 3, behind
/// `cutile`): the shared fixed-order sequence the CE kernel evaluates
/// verbatim — a degree-6 Chebyshev seed of ln on s ∈ [1, 128] (the CE
/// sum's exact range: s ≥ 1 because the max term contributes
/// bitexact_exp(0) = 1; s ≤ n because every term ≤ 1) evaluated by the
/// T-recurrence and summed n-ascending, then FOUR Newton steps
/// `x ← x + s·bitexact_exp(−x) − 1`. Bit-exact by construction on both
/// sides (the identical literal/op sequence); the accuracy seam is the
/// exp construction's own (~1.4e-5 relative — the Newton fixed point
/// inherits it), recorded by the CE4 gate.
pub fn bitexact_ln(s: f32) -> f32 {
    let u = (s - 64.5f32) / 63.5f32;
    let t0 = 1.0f32;
    let t1 = u;
    let t2 = 2.0f32 * u * t1 - t0;
    let t3 = 2.0f32 * u * t2 - t1;
    let t4 = 2.0f32 * u * t3 - t2;
    let t5 = 2.0f32 * u * t4 - t3;
    let t6 = 2.0f32 * u * t5 - t4;
    let mut x = 3.6466057774f32;
    x = x + 1.6514270384f32 * t1;
    x = x + -0.6753743890f32 * t2;
    x = x + 0.3612259626f32 * t3;
    x = x + -0.2088488540f32 * t4;
    x = x + 0.1177437085f32 * t5;
    x = x + -0.0535339114f32 * t6;
    for _ in 0..4 {
        x = x + s * crate::cutile_ternary::bitexact_exp(-x) - 1.0f32;
    }
    x
}

/// The bit-exact softmax-CE companion, forward (behind `cutile`): the
/// PRODUCTION [`crate::loss::softmax_ce_forward`] op sequence verbatim
/// with both transcendentals swapped (exp → bitexact_exp, ln →
/// bitexact_ln). Production CPU paths untouched; the gate proves the
/// GPU kernel ≡ this companion at ZERO delta.
pub fn softmax_ce_forward_bitexact(logits: &[f32], target: usize, loss: &mut f32) {
    assert!(!logits.is_empty(), "softmax_ce of empty logits");
    assert!(
        target < logits.len(),
        "target {target} out of range {}",
        logits.len()
    );
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for &l in logits {
        s += crate::cutile_ternary::bitexact_exp(l - m);
    }
    *loss = (m - logits[target]) + bitexact_ln(s);
}

/// The bit-exact softmax-CE row-stats companion (dashi #4, the CE-bwd
/// form round): the m/s chains the per-element backward recomputed per
/// element — now the GPU stats kernel
/// ([`kernels::softmax_ce_stats_bitexact`])'s own op sequence, exposed
/// as the probe's direct zero-delta reference (the single-definition
/// discipline: one definition of the chains, both sides read it).
pub fn softmax_ce_stats_companion(logits: &[f32]) -> (f32, f32) {
    assert!(!logits.is_empty(), "softmax-ce stats of empty logits");
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for &l in logits {
        s += crate::cutile_ternary::bitexact_exp(l - m);
    }
    (m, s)
}

/// The bit-exact softmax-CE companion, backward: the production
/// [`crate::loss::softmax_ce_backward`] op sequence verbatim with exp
/// swapped — `d_logits[i] = d_loss·(p_i − (i == target))` with
/// `p_i = bitexact_exp(l_i − m)/s`, both m and s recomputed through
/// the same chains as the forward.
pub fn softmax_ce_backward_bitexact(
    logits: &[f32],
    target: usize,
    d_loss: f32,
    d_logits: &mut [f32],
) {
    assert!(!logits.is_empty(), "softmax_ce of empty logits");
    assert!(
        target < logits.len(),
        "target {target} out of range {}",
        logits.len()
    );
    assert_eq!(
        d_logits.len(),
        logits.len(),
        "d_logits: {} elements, expected {}",
        d_logits.len(),
        logits.len()
    );
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for &l in logits {
        s += crate::cutile_ternary::bitexact_exp(l - m);
    }
    for i in 0..logits.len() {
        let p = crate::cutile_ternary::bitexact_exp(logits[i] - m) / s;
        d_logits[i] = d_loss * (p - if i == target { 1.0 } else { 0.0 });
    }
}

/// The bit-exact sigmoid (dashi #4, the silu-glu rung, behind
/// `cutile`): [`crate::glu::sigmoid_f32`]'s op sequence verbatim with
/// the ONE transcendental swapped — exp is
/// [`crate::cutile_ternary::bitexact_exp`]. THE single definition the
/// silu-glu companions share (the glu.rs single-definition discipline,
/// carried across the seam): forward and backward both route through
/// it, so the FFN's silu values cannot drift between passes.
pub fn sigmoid_bitexact(z: f32) -> f32 {
    1.0 / (1.0 + crate::cutile_ternary::bitexact_exp(-z))
}

/// The bit-exact silu: [`crate::glu::silu_f32`]'s form —
/// `z·σ(z)` through [`sigmoid_bitexact`].
pub fn silu_bitexact(z: f32) -> f32 {
    let s = sigmoid_bitexact(z);
    z * s
}

/// The bit-exact silu-glu companion, forward (behind `cutile`): the
/// PRODUCTION [`crate::glu::silu_glu_forward`] op sequence verbatim
/// with the exp swapped — `out[i] = silu(g[i])·u[i]`, silu through
/// [`sigmoid_bitexact`]. The gate's reference for the GPU kernel
/// [`kernels::silu_glu_forward_wide`] (zero delta), and the CPU arm's
/// own computation under the tiny-ternary seam. The production libm
/// kernels stay untouched — the f32 path, feature-off builds, and
/// MLGRU keep them verbatim.
pub fn silu_glu_forward_bitexact(g: &[f32], u: &[f32], out: &mut [f32]) {
    assert_eq!(g.len(), u.len(), "g.len {} != u.len {}", g.len(), u.len());
    assert_eq!(
        g.len(),
        out.len(),
        "g.len {} != out.len {}",
        g.len(),
        out.len()
    );
    for i in 0..g.len() {
        out[i] = silu_bitexact(g[i]) * u[i];
    }
}

/// The bit-exact silu-glu companion, backward: the PRODUCTION
/// [`crate::glu::silu_glu_backward`] op sequence verbatim with the exp
/// swapped — `silu'(z) = s·(1 + z·(1−s))` through
/// [`sigmoid_bitexact`], `d_g[i] = d_out[i]·u[i]·silu'(g[i])` and
/// `d_u[i] = d_out[i]·silu(g[i])` (the reference's
/// left-associative forms). The gate's reference for the GPU kernel
/// [`kernels::silu_glu_backward_wide`].
pub fn silu_glu_backward_bitexact(
    g: &[f32],
    u: &[f32],
    d_out: &[f32],
    d_g: &mut [f32],
    d_u: &mut [f32],
) {
    assert_eq!(g.len(), u.len(), "g.len {} != u.len {}", g.len(), u.len());
    assert_eq!(
        g.len(),
        d_out.len(),
        "g.len {} != d_out.len {}",
        g.len(),
        d_out.len()
    );
    assert_eq!(
        g.len(),
        d_g.len(),
        "g.len {} != d_g.len {}",
        g.len(),
        d_g.len()
    );
    assert_eq!(
        g.len(),
        d_u.len(),
        "g.len {} != d_u.len {}",
        g.len(),
        d_u.len()
    );
    for i in 0..g.len() {
        let s = sigmoid_bitexact(g[i]);
        let silu_prime = s * (1.0 + g[i] * (1.0 - s));
        d_g[i] = d_out[i] * u[i] * silu_prime;
        d_u[i] = d_out[i] * (g[i] * s);
    }
}

/// The bit-exact row-softmax (dashi #4 wiring class 2, behind `cutile`):
/// [`crate::attention::attention_row_probs`]'s op sequence verbatim with
/// the ONE transcendental swapped — exp is
/// [`crate::cutile_ternary::bitexact_exp`]. THE single op sequence for
/// the bitexact attention class: forward and backward both call this,
/// so the exp values cannot drift between passes. Row `i` of one head
/// lives at `i·row_stride + offset`.
pub fn attention_row_probs_bitexact(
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
        probs[j] = crate::cutile_ternary::bitexact_exp(probs[j] - m);
        denom += probs[j];
    }
    for j in 0..=i {
        probs[j] /= denom;
    }
}

fn attention_core_forward_bitexact(
    t: usize,
    d: usize,
    row_stride: usize,
    offset: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) {
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut probs = vec![0.0f32; t];
    for i in 0..t {
        attention_row_probs_bitexact(d, row_stride, offset, q, k, i, scale, &mut probs);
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

fn attention_core_backward_bitexact(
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
        attention_row_probs_bitexact(d, row_stride, offset, q, k, i, scale, &mut probs);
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
        for j in 0..=i {
            let kb = j * row_stride + offset;
            for e in 0..d {
                dv[kb + e] += probs[j] * d_out[qb + e];
                dk[kb + e] += ds[j] * q[qb + e];
            }
        }
    }
    for i in 0..t {
        let row = i * row_stride + offset;
        for e in 0..d {
            dk[row + e] *= scale;
        }
    }
}

/// The bit-exact multi-head attention FORWARD (dashi #4 wiring class 2,
/// behind `cutile`): [`crate::attention::attention_forward`]'s
/// head-ascending strided-core structure verbatim with the row-softmax
/// swapped for [`attention_row_probs_bitexact`] — bit-identical to
/// running the single-head companion on gathered per-head slices (the
/// production multi-head wrapper's own gated property). Layout
/// `[t][n_heads][hd]`. This is the CPU COMPANION the batched GPU kernel
/// gates against, and the production tiny-ternary path's forward under
/// `cutile` — the NEW experiment identity.
pub fn attention_forward_bitexact(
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
        attention_core_forward_bitexact(t, hd, row_stride, h * hd, q, k, v, out);
    }
}

/// The bit-exact multi-head attention BACKWARD: the exact adjoint of
/// [`attention_forward_bitexact`] — the production backward's op
/// sequence with the row-softmax swapped, so the backward's P values
/// are bit-identical to the forward's (the two passes share
/// [`attention_row_probs_bitexact`]). FD-gated by the probe battery's
/// AB arms against the f64 true function.
pub fn attention_backward_bitexact(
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
        attention_core_backward_bitexact(t, hd, row_stride, h * hd, q, k, v, d_out, dq, dk, dv);
    }
}
