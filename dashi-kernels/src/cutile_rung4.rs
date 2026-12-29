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

    /// The row-lane form of the shared exp construction — the identical
    /// fixed-order formula, element-wise over a `[V]` tile (the lane
    /// property: element-wise tile ops never reorder within a lane).
    fn bitexact_exp_row<const V: i32>(x: Tile<f32, { [V] }>) -> Tile<f32, { [V] }> {
        let neg87: Tile<f32, { [V] }> = broadcast_scalar(-87.0_f32, shape![V]);
        let zero: Tile<f32, { [V] }> = broadcast_scalar(0.0_f32, shape![V]);
        let escale: Tile<f32, { [V] }> = broadcast_scalar(0.00390625_f32, shape![V]);
        let r = x * escale;
        let mut p = broadcast_scalar(0.000024801587_f32, shape![V]);
        p = p * r + broadcast_scalar(0.0001984127_f32, shape![V]);
        p = p * r + broadcast_scalar(0.0013888889_f32, shape![V]);
        p = p * r + broadcast_scalar(0.008333333_f32, shape![V]);
        p = p * r + broadcast_scalar(0.041666668_f32, shape![V]);
        p = p * r + broadcast_scalar(0.16666667_f32, shape![V]);
        p = p * r + broadcast_scalar(0.5_f32, shape![V]);
        p = p * r + broadcast_scalar(1.0_f32, shape![V]);
        p = p * r + broadcast_scalar(1.0_f32, shape![V]);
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
    pub fn softmax_ce_forward_bitexact<const V: i32>(
        loss: &mut Tensor<f32, { [1] }>,
        logits: &Tensor<f32, { [-1] }>,
        target_logits: &Tensor<f32, { [-1] }>,
    ) {
        let i = program_id(0);
        let part_l = logits.partition(shape![1]);
        let part_lt = target_logits.partition(shape![1]);
        let base = i * V;
        // m = max(logits) — the ascending max chain
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let mut m = ninf;
        for j in 0i32..V {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            m = maxf(m, lj, nan::Disabled, ftz::Disabled);
        }
        // s = Σ exp(l_j − m), j-ascending
        let mut s: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..V {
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

    /// The bit-exact softmax-CE BACKWARD: one program per row, the
    /// production backward's op sequence with exp swapped — recompute
    /// `m`/`s` (the same chains as the forward), then
    /// `d_logits[j] = d_loss·(p_j − δ_j)` with `p_j = exp(l_j − m)/s`
    /// (nearest-even division), element-wise over the `[V]` row.
    /// `delta` is `[rows, V]` (the host-staged one-hot target row —
    /// integer indexing stays host-side); `d_logits` is `[rows, V]`.
    #[cutile::entry()]
    pub fn softmax_ce_backward_bitexact<const V: i32>(
        d_logits: &mut Tensor<f32, { [V] }>,
        logits: &Tensor<f32, { [-1] }>,
        delta: &Tensor<f32, { [-1] }>,
        d_loss: f32,
    ) {
        let i = program_id(0);
        let part_l = logits.partition(shape![1]);
        let base = i * V;
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(-3.4028235e38_f32, shape![1]);
        let mut m = ninf;
        for j in 0i32..V {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            m = maxf(m, lj, nan::Disabled, ftz::Disabled);
        }
        let mut s: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..V {
            let lj: Tile<f32, { [1] }> = part_l.load([base + j]);
            s = s + bitexact_exp_tile(lj - m);
        }
        let part_lr = logits.partition(shape![V]);
        let part_d = delta.partition(shape![V]);
        let l_row: Tile<f32, { [V] }> = part_lr.load([i]);
        let d_row: Tile<f32, { [V] }> = part_d.load([i]);
        let sb = s.broadcast(shape![V]);
        let mb = m.broadcast(shape![V]);
        let dl: Tile<f32, { [V] }> = broadcast_scalar(d_loss, shape![V]);
        // p = exp(l − m)/s elementwise; d = d_loss·(p − δ)
        let e_row = bitexact_exp_row(l_row - mb);
        let p_row = divf(e_row, sb, rounding::NearestEven, ftz::Disabled);
        d_logits.store(dl * (p_row - d_row));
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
            return Err(KernelError::Shape { expected: 1, got: 0 });
        }
        if out.size() < rows * d || x.size() < rows * d || w.size() < d {
            return Err(KernelError::Shape { expected: rows * d, got: out.size() });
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
            return Err(KernelError::Shape { expected: 1, got: 0 });
        }
        if d_x.size() < rows * d || d_w.size() < rows * d {
            return Err(KernelError::Shape { expected: rows * d, got: d_x.size() });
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
            return Err(KernelError::Shape { expected: 1, got: 0 });
        }
        if out.size() < t * d || q.size() < t * d || k.size() < t * d || v.size() < t * d {
            return Err(KernelError::Shape { expected: t * d, got: out.size() });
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
            return Err(KernelError::Shape { expected: 1, got: 0 });
        }
        if logits.size() < rows * v || target_logits.size() < rows || loss.size() < rows {
            return Err(KernelError::Shape { expected: rows, got: loss.size() });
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
        )
        .generics(vec![v.to_string()])
        .sync_on(stream)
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
        d_loss: f32,
        rows: usize,
        v: usize,
    ) -> Result<(), KernelError> {
        if v == 0 || rows == 0 {
            return Err(KernelError::Shape { expected: 1, got: 0 });
        }
        if d_logits.size() < rows * v || logits.size() < rows * v || delta.size() < rows * v {
            return Err(KernelError::Shape { expected: rows * v, got: d_logits.size() });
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
        kernels::softmax_ce_backward_bitexact(
            dl_view.partition([v]),
            Arc::clone(logits),
            Arc::clone(delta),
            d_loss,
        )
        .generics(vec![v.to_string()])
        .sync_on(stream)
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
    assert_eq!(q.len(), t * d, "q: {} elements, expected {}x{}", q.len(), t, d);
    assert_eq!(k.len(), t * d, "k: {} elements, expected {}x{}", k.len(), t, d);
    assert_eq!(v.len(), t * d, "v: {} elements, expected {}x{}", v.len(), t, d);
    assert_eq!(out.len(), t * d, "out: {} elements, expected {}x{}", out.len(), t, d);
    assert_eq!(probs_out.len(), t * t, "probs: {} elements, expected {}x{}", probs_out.len(), t, t);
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
            probs_out[i * t + j] =
                crate::cutile_ternary::bitexact_exp(probs_out[i * t + j] - m);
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
    assert!(target < logits.len(), "target {target} out of range {}", logits.len());
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for &l in logits {
        s += crate::cutile_ternary::bitexact_exp(l - m);
    }
    *loss = (m - logits[target]) + bitexact_ln(s);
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
    assert!(target < logits.len(), "target {target} out of range {}", logits.len());
    assert_eq!(d_logits.len(), logits.len(), "d_logits: {} elements, expected {}", d_logits.len(), logits.len());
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
