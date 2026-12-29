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
}
