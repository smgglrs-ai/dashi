//! cuTile-JIT ternary kernels (dashi #4 rung 1): the batched forward
//! accumulate for the GB10s' sm_121 GPU, BIT-IDENTICAL to the f32 CPU
//! reference ([`crate::ternary`]) by construction — the generalization of
//! tempura's `cutile_mxfp4` pattern (merge 835d0832) to dashi's training
//! kernels.
//!
//! **The bit-exactness argument** (why this kernel first): the CPU spec is
//! a single j-ascending chain of IEEE f32 adds per output element,
//! `acc += (code as f32) * x[j]`, with `scale` applied once at the end.
//! `code ∈ {-1, 0, +1}` makes every product EXACT (a sign flip or ±0), so
//! a fused FMA's unrounded product equals the separately-rounded product:
//! fused and unfused forms agree BIT-FOR-BIT — the Tile compiler's
//! contraction choice is irrelevant for this kernel. One program per
//! output element, serial j-loop, no cross-program reduction, no atomics,
//! no split-k: the same chain of IEEE ops in the same order as the CPU
//! reference ⇒ the same bits. The gate
//! (`examples/ternary_gpu_probe.rs`, G1) pins this empirically, fail
//! closed.
//!
//! Honest seams (recorded, never silently relaxed): device f32 ops may
//! flush denormal inputs where Rust's CPU arithmetic does not — the
//! training-class activations are O(1) post-rmsnorm values, denormal-free
//! by construction, and the gate draws from that class; a denormal-carrying
//! input would surface as a recorded gate delta, not a silent one.

use std::sync::Arc;

use cuda_core::Stream;
use cutile::prelude::{DeviceOp, IntoPartition, TileKernel};
use cutile::tensor::Tensor;
use dashi_kernel_api::KernelError;

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Batched ternary accumulate: for token `t` and row `i`,
    /// `out[t*n + i] = scale · Σ_j code[i,j]·x[t,j]`.
    ///
    /// `out` is partitioned `[1]` so the grid is `m·n` programs, one per
    /// output element; `x` is `[m, K]` row-major, `codes` is `[n, K]`
    /// row-major. The inner loop is the CPU reference's j-ascending chain
    /// verbatim (product form — `ternary_accumulate`'s own spec), the
    /// scale multiplies the accumulated sum ONCE (the factored form the
    /// CPU kernel pins). Bit-identical to looping the CPU kernel over the
    /// `m` tokens.
    #[cutile::entry()]
    pub fn ternary_accumulate_batched<const K: i32>(
        out: &mut Tensor<f32, { [1] }>,
        x: &Tensor<f32, { [-1] }>,
        codes: &Tensor<i8, { [-1] }>,
        scale: f32,
        n: i32,
    ) {
        let pid = program_id(0);
        let t = pid / n;
        let i = pid % n;
        let part_x = x.partition(shape![1]);
        let part_c = codes.partition(shape![1]);
        let x_base = t * K;
        let c_base = i * K;
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for j in 0i32..K {
            let c: Tile<i8, { [1] }> = part_c.load([c_base + j]);
            let cf: Tile<f32, { [1] }> = convert_tile(c);
            let xj: Tile<f32, { [1] }> = part_x.load([x_base + j]);
            acc = acc + cf * xj;
        }
        let s: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        out.store(acc * s);
    }
}

/// Host-side dispatcher (the `CutileMxfp4Gemm` pattern): wraps the stream,
/// validates shapes, launches with the const-generic `K`.
pub struct CutileTernary {
    stream: Arc<Stream>,
}

unsafe impl Send for CutileTernary {}
unsafe impl Sync for CutileTernary {}

impl CutileTernary {
    pub fn from_stream(stream: Arc<Stream>) -> Self {
        Self { stream }
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// `out[t·n + i] = scale · Σ_j codes[i·k + j] · x[t·k + j]` for all
    /// `m` tokens — ONE launch, grid `m·n`. `out` is a caller-owned device
    /// buffer of `m·n` f32; launches on a single stream are ordered, so
    /// relaunching into the same buffer is safe (the `relu_clamp_sq`
    /// precedent). `k` must be > 0; it reaches the kernel as the
    /// const-generic `K` (one JIT instantiation per distinct value).
    ///
    /// Bit-identical to looping [`crate::ternary::ternary_accumulate`]
    /// over the `m` tokens (the CPU reference — the production call form).
    pub fn accumulate_batched_into(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 {
            return Err(KernelError::Shape { expected: 1, got: 0 });
        }
        if out.size() < m * n || x.size() < m * k || codes.size() < n * k {
            return Err(KernelError::Shape { expected: m * n, got: out.size() });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![(m * n) as i32],
                vec![1],
            )
        };
        kernels::ternary_accumulate_batched(
            out_view.partition([1]),
            Arc::clone(x),
            Arc::clone(codes),
            scale,
            n as i32,
        )
        .generics(vec![k.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }
}
