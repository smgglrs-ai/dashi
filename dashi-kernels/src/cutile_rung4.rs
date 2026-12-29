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
        let part_xr = x.partition(shape![D]);
        let part_wr = w.partition(shape![D]);
        let xt: Tile<f32, { [D] }> = part_xr.load([pid]);
        let wt: Tile<f32, { [D] }> = part_wr.load([pid]);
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
            let wj: Tile<f32, { [1] }> = part_w.load([base + j]);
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
        let wt: Tile<f32, { [D] }> = part_wr.load([pid]);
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
        let ninf: Tile<f32, { [1] }> = broadcast_scalar(f32::NEG_INFINITY, shape![1]);

        // pass 1: the row max over the scores (the j-ascending max
        // chain of the production row-softmax)
        let mut m = ninf;
        for j in 0i32..=i {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..D {
                let qe: Tile<f32, { [1] }> = part_q.load([i * D + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([j * D + e]);
                acc = acc + qe * ke;
            }
            m = maxf(m, acc * scale_t);
        }

        // pass 2: exp + denom (the j-ascending sum)
        let neg87: Tile<f32, { [1] }> = broadcast_scalar(-87.0_f32, shape![1]);
        let zero: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let escale: Tile<f32, { [1] }> = broadcast_scalar(0.00390625_f32, shape![1]);
        let mut denom: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..=i {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..D {
                let qe: Tile<f32, { [1] }> = part_q.load([i * D + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([j * D + e]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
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
            let e_j = select(lt_tile(x, neg87), zero, p);
            denom = denom + e_j;
        }

        // pass 3: the P·V accumulation — p_j = e_j/denom (nearest-even
        // division, the production's per-j divide), out row built
        // j-ascending in [D] lanes (each lane: 0 + p_0·v_0 + p_1·v_1 …)
        let part_v = v.partition(shape![D]);
        let mut out_acc: Tile<f32, { [D] }> = broadcast_scalar(0.0_f32, shape![D]);
        for j in 0i32..=i {
            let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
            for e in 0i32..D {
                let qe: Tile<f32, { [1] }> = part_q.load([i * D + e]);
                let ke: Tile<f32, { [1] }> = part_k.load([j * D + e]);
                acc = acc + qe * ke;
            }
            let x = acc * scale_t - m;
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
            let e_j = select(lt_tile(x, neg87), zero, p);
            let p_j = divf(e_j, denom, rounding::NearestEven, ftz::Disabled);
            let vt: Tile<f32, { [D] }> = part_v.load([j]);
            let pb = p_j.broadcast(shape![D]);
            out_acc = out_acc + pb * vt;
        }
        out.store(out_acc);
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
