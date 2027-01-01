//! cuTile-JIT ternary kernels (dashi #4 rung 1 + rung 2): the batched
//! forward accumulate, its backward class (the transpose input adjoint +
//! the STE outer-product weight gradient), and the absmean quantization —
//! all for the GB10s' sm_121 GPU, BIT-IDENTICAL to the f32 CPU reference
//! ([`crate::ternary`]) by construction — the generalization of tempura's
//! `cutile_mxfp4` pattern (merge 835d0832) to dashi's training kernels.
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
//! **Rung 2 — the backward class, and where bit-exactness SPLITS:**
//!
//! - `ternary_transpose_batched` keeps the exact-product argument verbatim
//!   (codes ∈ {-1,0,+1} → every `code·d_y` product is exact → FMA fusion
//!   cannot change bits): one program per (token, column), i-ascending
//!   serial chain, scale applied once at the end — the CPU reference's own
//!   op sequence. Zero-delta claim, gate-pinned.
//! - `ternary_ste_grad_batched` accumulates GENERIC f32 products
//!   (`d_y·x`) — the exact-product argument does NOT apply. The kernel
//!   reproduces the production accumulation order (t-ascending chain of
//!   separately-rounded mul-then-add, one program per output element, no
//!   cross-program reduction), and the IR's per-op `NearestEven` rounding
//!   pins the op sequence — but backend FMA contraction is an EMPIRICAL
//!   seam: the gate records the bit verdict, and a nonzero delta is
//!   recorded with decomposition, never relaxed. FD/band gates are the
//!   correctness bar per dashi law (the STE is a surrogate, not the
//!   derivative; latents are pinned by the reference gates).
//! - `ternarize` (two launches): the absmean is ONE program's serial
//!   ascending chain (bit-exact by construction — the CPU spec's own
//!   chain; a parallel tree would NOT be); the codes are one program per
//!   element. `round` (half away from zero — Rust `f32::round` = CUDA
//!   `roundf`) is composed EXACTLY from `floor`/Sterbenz-exact fraction/
//!   exact comparisons (the IR's `ftof` rejects f32→f32): see the
//!   `ternary_codes` docs for the argument. The i8 result avoids `ftoi`
//!   (the cutile-0.3.1 signedness bug, tempura's quantized_gemm lesson):
//!   the clamped value ∈ {-1, 0, +1} exactly, so a comparison
//!   select-chain produces the identical bytes — including the
//!   unreachable NaN case (all comparisons false → 0, matching Rust's
//!   `NaN as i8`).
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
use cutile::tile_kernel::CompileOptions;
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

    /// Batched transpose accumulate (the input adjoint of the forward):
    /// for token `t` and column `j`, `d_x[t·k + j] = scale · Σ_i
    /// code[i,j]·d_y[t·n + i]` — one program per output element, the
    /// i-ascending serial chain of the CPU reference
    /// ([`crate::ternary::ternary_accumulate_transpose`]'s per-column
    /// order), the scale multiplied ONCE at the end (the CPU kernel's
    /// factored form). Ternary products are exact → FMA-immune, same
    /// argument as the forward. `d_y` is `[m, n]` row-major, `codes` is
    /// `[n, K]` row-major, `d_x` is `[m, K]` row-major.
    #[cutile::entry()]
    pub fn ternary_transpose_batched<const K: i32>(
        d_x: &mut Tensor<f32, { [1] }>,
        d_y: &Tensor<f32, { [-1] }>,
        codes: &Tensor<i8, { [-1] }>,
        scale: f32,
        n: i32,
    ) {
        let pid = program_id(0);
        let t = pid / K;
        let j = pid % K;
        let part_dy = d_y.partition(shape![1]);
        let part_c = codes.partition(shape![1]);
        let dy_base = t * n;
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for i in 0i32..n {
            let c: Tile<i8, { [1] }> = part_c.load([i * K + j]);
            let cf: Tile<f32, { [1] }> = convert_tile(c);
            let dyi: Tile<f32, { [1] }> = part_dy.load([dy_base + i]);
            acc = acc + cf * dyi;
        }
        let s: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        d_x.store(acc * s);
    }

    /// Batched STE weight gradient: for row `i` and column `j`,
    /// `d_latent[i·k + j] = Σ_t d_y[t·n + i] · x[t·k + j]` — the
    /// t-ascending accumulation the production backward performs
    /// (per-position [`crate::ternary::ternary_weight_grad`] scratch write
    /// + the caller's ascending `add_into`), fused into ONE serial chain
    /// per output element. GENERIC f32 products — the FMA-contraction seam
    /// is live here (see the module docs); the gate records the bit
    /// verdict against the fixed-order reference. `d_y` is `[m, n]`
    /// row-major, `x` is `[m, k]` row-major, `d_latent` is `[n, k]`
    /// row-major.
    #[cutile::entry()]
    pub fn ternary_ste_grad_batched<const K: i32>(
        d_latent: &mut Tensor<f32, { [1] }>,
        d_y: &Tensor<f32, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
        m: i32,
        n: i32,
    ) {
        let pid = program_id(0);
        let i = pid / K;
        let j = pid % K;
        let part_dy = d_y.partition(shape![1]);
        let part_x = x.partition(shape![1]);
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for t in 0i32..m {
            let dyt: Tile<f32, { [1] }> = part_dy.load([t * n + i]);
            let xt: Tile<f32, { [1] }> = part_x.load([t * K + j]);
            acc = acc + dyt * xt;
        }
        d_latent.store(acc);
    }

    /// Batched transpose accumulate, WIDE (order-preserving coalescing):
    /// one program per (token, W-column block), W LANES = W adjacent
    /// output columns. Each lane runs the CPU reference's own i-ascending
    /// serial chain (element-wise tile ops never reorder within a lane),
    /// the codes tile per row is CONTIGUOUS ([W] i8), d_y is read ONCE
    /// per row and broadcast, the scale multiplies once at the end, and
    /// the [W] store is coalesced — the same op sequence per output
    /// element as [`ternary_accumulate_batched`], so bit-exactness is
    /// preserved under coalescing (the rung-1 gate's proven property).
    /// Requires `K % W == 0` (host-enforced).
    #[cutile::entry()]
    pub fn ternary_transpose_batched_wide<const K: i32, const W: i32>(
        d_x: &mut Tensor<f32, { [W] }>,
        d_y: &Tensor<f32, { [-1] }>,
        codes: &Tensor<i8, { [-1] }>,
        scale: f32,
        n: i32,
    ) {
        let pid = program_id(0);
        let blocks = K / W;
        let t = pid / blocks;
        let jb = pid % blocks;
        let part_dy = d_y.partition(shape![1]);
        let part_c = codes.partition(shape![W]);
        let dy_base = t * n;
        let mut acc: Tile<f32, { [W] }> = broadcast_scalar(0.0_f32, shape![W]);
        for i in 0i32..n {
            let c: Tile<i8, { [W] }> = part_c.load([i * blocks + jb]);
            let cf: Tile<f32, { [W] }> = convert_tile(c);
            let dyi: Tile<f32, { [1] }> = part_dy.load([dy_base + i]);
            let dyb: Tile<f32, { [W] }> = dyi.broadcast(shape![W]);
            acc = acc + cf * dyb;
        }
        let s: Tile<f32, { [W] }> = broadcast_scalar(scale, shape![W]);
        d_x.store(acc * s);
    }

    /// Batched transpose accumulate, WIDE + SOFTWARE-PIPELINED (the
    /// rung-3 latency SPIKE — its question is ANSWERED NEGATIVE, kept as
    /// the re-runnable record): identical math and op order to
    /// [`ternary_transpose_batched_wide`] — each lane's i-ascending
    /// serial chain verbatim — chunk i+1's loads issue before chunk i's
    /// consume (double buffering), the prefetch wraps modulo at the last
    /// iteration (an in-bounds re-read, never consumed). **Measured
    /// verdict (9b99, C5b): 0.61-0.68× — a 1.5× REGRESSION vs the
    /// natural loop at every class shape: the Tile compiler already
    /// extracts more ILP from the natural form, and the second live tile
    /// pair adds register pressure. Manual double-buffering does NOT
    /// break the serial-chain latency floor on this toolchain; do not
    /// re-try without a cutile-compiler change.** Bit-exact at zero
    /// delta (C5a PASS) — the negative is purely a scheduling one.
    #[cutile::entry()]
    pub fn ternary_transpose_batched_wide_pipe<const K: i32, const W: i32>(
        d_x: &mut Tensor<f32, { [W] }>,
        d_y: &Tensor<f32, { [-1] }>,
        codes: &Tensor<i8, { [-1] }>,
        scale: f32,
        n: i32,
    ) {
        let pid = program_id(0);
        let blocks = K / W;
        let t = pid / blocks;
        let jb = pid % blocks;
        let part_dy = d_y.partition(shape![1]);
        let part_c = codes.partition(shape![W]);
        let dy_base = t * n;
        let mut acc: Tile<f32, { [W] }> = broadcast_scalar(0.0_f32, shape![W]);
        let mut ct: Tile<i8, { [W] }> = part_c.load([jb]);
        let mut dyv: Tile<f32, { [1] }> = part_dy.load([dy_base]);
        for i in 0i32..n {
            let cn: Tile<i8, { [W] }> = part_c.load([((i + 1) % n) * blocks + jb]);
            let dn: Tile<f32, { [1] }> = part_dy.load([dy_base + ((i + 1) % n)]);
            let cf: Tile<f32, { [W] }> = convert_tile(ct);
            let dyb: Tile<f32, { [W] }> = dyv.broadcast(shape![W]);
            acc = acc + cf * dyb;
            ct = cn;
            dyv = dn;
        }
        let s: Tile<f32, { [W] }> = broadcast_scalar(scale, shape![W]);
        d_x.store(acc * s);
    }

    /// Batched STE weight gradient, WIDE (order-preserving coalescing):
    /// one program per (row, W-column block), W LANES = W adjacent
    /// columns. Each lane runs the production t-ascending accumulation
    /// chain (the per-position scratch-write + `add_into` order); the x
    /// tile per token is CONTIGUOUS, d_y is read once per token and
    /// broadcast. GENERIC f32 products — the same empirical FMA seam as
    /// the scalar form (wave A measured no contraction at [1]; the gate
    /// re-pins at [W]).
    #[cutile::entry()]
    pub fn ternary_ste_grad_batched_wide<const K: i32, const W: i32>(
        d_latent: &mut Tensor<f32, { [W] }>,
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
        for t in 0i32..m {
            let xt: Tile<f32, { [W] }> = part_x.load([t * blocks + jb]);
            let dyt: Tile<f32, { [1] }> = part_dy.load([t * n + i]);
            let dyb: Tile<f32, { [W] }> = dyt.broadcast(shape![W]);
            acc = acc + dyb * xt;
        }
        d_latent.store(acc);
    }

    /// The SEGMENTED STE weight gradient — the rung-3 offload's
    /// harness-faithful accumulation form. The production harness
    /// accumulates gradients PER SEQUENCE: each sequence's
    /// `loss_and_backward` builds a per-sequence grads buffer (the
    /// STE's per-token outer products added t-ascending from 0), and
    /// the caller adds the whole per-sequence buffer into the batch
    /// accumulator, sequences ascending. Per output element that is
    /// `acc = 0; for s { S_s = 0; for t { S_s += d_y[s·SEQ+t]·x[s·SEQ+t] }; acc += S_s }`
    /// — NOT the flat t-ascending chain (`(0+S_0)+S_1 ≠ 0+t_0+…+t_4+t_5+…`
    /// in general: the inner sums round independently). This kernel
    /// reproduces the two-level grouping BIT-EXACTLY by construction:
    /// each program computes its output element's per-sequence sums from
    /// 0 and adds them s-ascending — the exact op sequence the harness
    /// performs. `d_y` is `[m, n]` row-major with `m % SEQ == 0` and
    /// sequences contiguous (token `(s·SEQ+t)`), `x` is `[m, K]`
    /// row-major, `d_latent` is `[n, K]` row-major. W lanes = W adjacent
    /// columns (the lane form; element-wise tile ops never reorder
    /// within a lane — the C1 gate's proven property).
    #[cutile::entry()]
    pub fn ternary_ste_grad_segmented_wide<const K: i32, const W: i32, const SEQ: i32>(
        d_latent: &mut Tensor<f32, { [W] }>,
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
            for t in 0i32..SEQ {
                let xt: Tile<f32, { [W] }> = part_x.load([(s * SEQ + t) * blocks + jb]);
                let dyt: Tile<f32, { [1] }> = part_dy.load([(s * SEQ + t) * n + i]);
                let dyb: Tile<f32, { [W] }> = dyt.broadcast(shape![W]);
                seq_sum = seq_sum + dyb * xt;
            }
            acc = acc + seq_sum;
        }
        d_latent.store(acc);
    }

    /// Batched ternary accumulate, WIDE (order-preserving coalescing, the
    /// extract form): one program per output element (the rung-1 grid),
    /// but the operands load as W-wide tiles and the serial j-ascending
    /// chain consumes them via `extract` — the op sequence per output is
    /// the CPU reference's own, the transactions are W× fewer and W×
    /// wider. Across the warp the codes rows remain K-strided (the
    /// codes^T-layout variant is the further lever, rung 3).
    /// Requires `K % W == 0` (host-enforced).
    #[cutile::entry()]
    pub fn ternary_accumulate_batched_wide<const K: i32, const W: i32>(
        out: &mut Tensor<f32, { [1] }>,
        x: &Tensor<f32, { [-1] }>,
        codes: &Tensor<i8, { [-1] }>,
        scale: f32,
        n: i32,
    ) {
        let pid = program_id(0);
        let t = pid / n;
        let i = pid % n;
        let blocks = K / W;
        let part_x = x.partition(shape![W]);
        let part_c = codes.partition(shape![W]);
        let x_base = t * blocks;
        let c_base = i * blocks;
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for b in 0i32..blocks {
            let xt: Tile<f32, { [W] }> = part_x.load([x_base + b]);
            let ct: Tile<i8, { [W] }> = part_c.load([c_base + b]);
            for w in 0i32..W {
                let c: Tile<i8, { [1] }> = extract(ct, [scalar_to_tile(w)]);
                let cf: Tile<f32, { [1] }> = convert_tile(c);
                let xj: Tile<f32, { [1] }> = extract(xt, [scalar_to_tile(w)]);
                acc = acc + cf * xj;
            }
        }
        let s: Tile<f32, { [1] }> = broadcast_scalar(scale, shape![1]);
        out.store(acc * s);
    }

    /// Ternarize phase 1, WIDE (order-preserving coalescing, the extract
    /// form): ONE program, W-wide tile loads consumed serially via
    /// `extract` — the CPU reference's ascending `acc += |w|` chain
    /// verbatim (bit-exact by construction), the transactions W× fewer.
    /// Requires `len % W == 0` (host-enforced; the scalar phase-1 covers
    /// every other length).
    #[cutile::entry()]
    pub fn ternary_absmean_wide<const W: i32>(
        scale_out: &mut Tensor<f32, { [1] }>,
        latent: &Tensor<f32, { [-1] }>,
        len: i32,
        len_f32: f32,
    ) {
        let part_w = latent.partition(shape![W]);
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for b in 0i32..(len / W) {
            let wt: Tile<f32, { [W] }> = part_w.load([b]);
            for w in 0i32..W {
                let wv: Tile<f32, { [1] }> = extract(wt, [scalar_to_tile(w)]);
                acc = acc + absf(wv);
            }
        }
        let lenf: Tile<f32, { [1] }> = broadcast_scalar(len_f32, shape![1]);
        let mean = acc / lenf;
        let floor: Tile<f32, { [1] }> = broadcast_scalar(1e-5_f32, shape![1]);
        let clamped = select(lt_tile(mean, floor), floor, mean);
        scale_out.store(clamped);
    }

    /// Ternarize phase 1 — the absmean scale: ONE program, the CPU
    /// reference's serial ascending chain (`acc += |w|`), the division by
    /// the length once, and the 1e-5 clamp —
    /// [`crate::ternary::ternarize`]'s own op sequence, bit-identical by
    /// construction (no product exists to fuse). `scale_out` is a
    /// 1-element output; the launch grid is 1.
    #[cutile::entry()]
    pub fn ternary_absmean(
        scale_out: &mut Tensor<f32, { [1] }>,
        latent: &Tensor<f32, { [-1] }>,
        len: i32,
        len_f32: f32,
    ) {
        let part_w = latent.partition(shape![1]);
        let mut acc: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        for i in 0i32..len {
            let w: Tile<f32, { [1] }> = part_w.load([i]);
            acc = acc + absf(w);
        }
        let lenf: Tile<f32, { [1] }> = broadcast_scalar(len_f32, shape![1]);
        let mean = acc / lenf;
        let floor: Tile<f32, { [1] }> = broadcast_scalar(1e-5_f32, shape![1]);
        let clamped = select(lt_tile(mean, floor), floor, mean);
        scale_out.store(clamped);
    }

    /// Ternarize phase 2 — the codes: one program per element,
    /// `code[e] = clamp(round(latent[e] / scale))`. `round` (half away
    /// from zero — Rust `f32::round` / CUDA `roundf` semantics) is
    /// composed EXACTLY from exact ops (the IR's `ftof` is width-changing
    /// only, f32→f32 is rejected): `frac = |q| − floor(|q|)` is exact by
    /// Sterbenz for every finite f32, the `frac ≥ 0.5` test is exact, so
    /// `round(|q|) = floor(|q|) + (frac ≥ 0.5)` and the sign restores
    /// half-away — bit-equal to `f32::round` for every finite input
    /// (the unsound `floor(x+0.5)` composition is NOT used: it
    /// double-rounds just below the .5 boundary). The sign-of-zero at
    /// q = −0.0 collapses (both zeros code to 0); NaN is
    /// unreachable-by-construction. The clamp mirrors the CPU branch
    /// structure; the i8 result comes from a comparison select-chain
    /// (the clamped value is exactly {-1, 0, +1}, so no `ftoi` is needed
    /// — the cutile-0.3.1 signedness bug never loads). `scale` is phase
    /// 1's 1-element output, read on the same stream (launch order
    /// guarantees visibility).
    #[cutile::entry()]
    pub fn ternary_codes(
        codes: &mut Tensor<i8, { [1] }>,
        latent: &Tensor<f32, { [-1] }>,
        scale: &Tensor<f32, { [-1] }>,
    ) {
        let e = program_id(0);
        let part_w = latent.partition(shape![1]);
        let part_s = scale.partition(shape![1]);
        let w: Tile<f32, { [1] }> = part_w.load([e]);
        let s: Tile<f32, { [1] }> = part_s.load([0]);
        let q = w / s;
        let zero: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let half: Tile<f32, { [1] }> = broadcast_scalar(0.5_f32, shape![1]);
        let one: Tile<f32, { [1] }> = broadcast_scalar(1.0_f32, shape![1]);
        let mone: Tile<f32, { [1] }> = broadcast_scalar(-1.0_f32, shape![1]);
        let a = absf(q);
        let fl = floor(a);
        let frac = a - fl;
        let rp = select(ge_tile(frac, half), fl + one, fl);
        let r = select(ge_tile(q, zero), rp, negf(rp));
        let c = select(gt_tile(r, one), one, select(lt_tile(r, mone), mone, r));
        let mhalf: Tile<f32, { [1] }> = broadcast_scalar(-0.5_f32, shape![1]);
        let halfp: Tile<f32, { [1] }> = broadcast_scalar(0.5_f32, shape![1]);
        let c1: Tile<i8, { [1] }> = broadcast_scalar(1_i8, shape![1]);
        let cm1: Tile<i8, { [1] }> = broadcast_scalar(-1_i8, shape![1]);
        let c0: Tile<i8, { [1] }> = broadcast_scalar(0_i8, shape![1]);
        let code = select(gt_tile(c, halfp), c1, select(lt_tile(c, mhalf), cm1, c0));
        codes.store(code);
    }
    /// The rung-4 spike's proof-of-concept kernel: exp as a FIXED-ORDER
    /// f32 polynomial — the IDENTICAL formula as the CPU companion
    /// [`crate::cutile_ternary::bitexact_exp`] (the same literals, the
    /// same op order), so CPU and GPU round the same way BY
    /// CONSTRUCTION. The transcendental is eliminated, not approximated
    /// differently per side. Design (the fixed-j squaring route — zero
    /// IR gaps: no bit reinterpretation, no data-dependent loops):
    /// `exp(x) = (P(x·2^-8))^256` — the 2^-8 scaling is EXACT (a power
    /// of two), P is the degree-8 Taylor round of e^r on r ∈
    /// [-0.40625, 0] evaluated Horner-style, then 8 squarings. The
    /// clamp at -87 keeps every result and intermediate normal
    /// (e^-87 ≈ 1.6e-38 > min-normal) — the subnormal/FTZ seam is
    /// defined away on BOTH sides. The ACCURACY seam (vs libm exp, ~1e-4
    /// relative — the Horner rounding amplified 256× by the squarings)
    /// is a recorded property of the construction, gated E4.
    #[cutile::entry()]
    pub fn bitexact_exp_poc(out: &mut Tensor<f32, { [1] }>, x: &Tensor<f32, { [-1] }>) {
        let pid = program_id(0);
        let part_x = x.partition(shape![1]);
        let xi: Tile<f32, { [1] }> = part_x.load([pid]);
        let neg87: Tile<f32, { [1] }> = broadcast_scalar(-87.0_f32, shape![1]);
        let zero: Tile<f32, { [1] }> = broadcast_scalar(0.0_f32, shape![1]);
        let scale: Tile<f32, { [1] }> = broadcast_scalar(0.00390625_f32, shape![1]);
        let r = xi * scale;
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
        let clamped = select(lt_tile(xi, neg87), zero, p);
        out.store(clamped);
    }
}

/// Host-side dispatcher (the `CutileMxfp4Gemm` pattern): wraps the stream,
/// validates shapes, launches with the const-generic `K`.
pub struct CutileTernary {
    stream: Arc<Stream>,
}

unsafe impl Send for CutileTernary {}
unsafe impl Sync for CutileTernary {}

/// The fwd-accumulate's CTA-structure override (dashi #4 spike A, the
/// plateau round's recorded exception): the fork's `v2027.01-ww1` default
/// (`num_worker_warps_per_cta: Some(1)`, `CompileOptions::default`) won
/// 54-69% on every [W]-lane kernel but REGRESSED this kernel's extract
/// form +14% (3.240 → 3.692 ms/step GPU exec, the nsys attribution) —
/// the [1]-grid wide form preferred tileiras's own 4-warp CTA packing.
/// This per-kernel override restores that packing for the forward
/// accumulate ALONE (the launch-site `TileKernel::compile_options` — the
/// fork's live per-kernel surface; entry-level DSL hints are inert here:
/// `CompileOptions::default` overrides them at `_function.rs:558`); the
/// transpose/STE/absmean family keeps the fork default. The options are
/// part of the kernel's cache key, so this compiles a distinct cubin for
/// the same source — CTA structure is scheduling, never arithmetic (the
/// ww1 round's gate evidence), so the fingerprints must reproduce
/// EXACTLY through this override (G5 the tripwire, fail-closed).
const FWD_ACCUMULATE_WORKER_WARPS: i32 = 4;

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
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < m * n || x.size() < m * k || codes.size() < n * k {
            return Err(KernelError::Shape {
                expected: m * n,
                got: out.size(),
            });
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

    /// `d_x[t·k + j] = scale · Σ_i codes[i·k + j] · d_y[t·n + i]` for all
    /// `m` tokens — ONE launch, grid `m·k`. Bit-identical to looping
    /// [`crate::ternary::ternary_accumulate_transpose`] over the `m`
    /// tokens (the CPU reference — the production per-token call form):
    /// ternary products are exact, the i-ascending chain is the CPU
    /// kernel's own order, the scale multiplies once at the end.
    pub fn transpose_batched_into(
        &self,
        d_x: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < m * k || d_y.size() < m * n || codes.size() < n * k {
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
        kernels::ternary_transpose_batched(
            out_view.partition([1]),
            Arc::clone(d_y),
            Arc::clone(codes),
            scale,
            n as i32,
        )
        .generics(vec![k.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// `d_latent[i·k + j] = Σ_t d_y[t·n + i] · x[t·k + j]` — ONE launch,
    /// grid `n·k`, each program the t-ascending accumulation chain the
    /// production backward performs (scratch write + ascending `add_into`
    /// fused into one serial chain). GENERIC f32 products — the
    /// FMA-contraction seam; the gate records the bit verdict vs the
    /// fixed-order CPU reference, FD/band-gated per dashi law.
    pub fn ste_grad_batched_into(
        &self,
        d_latent: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_latent.size() < n * k || d_y.size() < m * n || x.size() < m * k {
            return Err(KernelError::Shape {
                expected: n * k,
                got: d_latent.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_latent.device_pointer().cu_deviceptr(),
                d_latent.context().clone(),
                vec![(n * k) as i32],
                vec![1],
            )
        };
        kernels::ternary_ste_grad_batched(
            out_view.partition([1]),
            Arc::clone(d_y),
            Arc::clone(x),
            m as i32,
            n as i32,
        )
        .generics(vec![k.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The absmean quantization as TWO launches (the bridge's
    /// codes-once-per-step primitive): phase 1 computes the scale in ONE
    /// program's serial ascending chain (the CPU reference's own op
    /// sequence — bit-identical by construction), phase 2 computes the
    /// codes one program per element (the `round`/`NearestAway` seam,
    /// gate-verified). `scale_out` is a caller-owned 1-element buffer;
    /// `codes` a caller-owned `len`-element buffer; launches are
    /// stream-ordered so phase 2 reads phase 1's scale.
    pub fn ternarize_into(
        &self,
        scale_out: &Tensor<f32>,
        codes: &Tensor<i8>,
        latent: &Arc<Tensor<f32>>,
        len: usize,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if scale_out.size() < 1 || codes.size() < len || latent.size() < len {
            return Err(KernelError::Shape {
                expected: len,
                got: codes.size(),
            });
        }
        let stream = &self.stream;
        let mk_scale_view = || -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    scale_out.device_pointer().cu_deviceptr(),
                    scale_out.context().clone(),
                    vec![1],
                    vec![1],
                )
            }
        };
        kernels::ternary_absmean(
            mk_scale_view().partition([1]),
            Arc::clone(latent),
            len as i32,
            len as f32,
        )
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        let codes_view: Tensor<i8> = unsafe {
            Tensor::borrow_raw_parts(
                codes.device_pointer().cu_deviceptr(),
                codes.context().clone(),
                vec![len as i32],
                vec![1],
            )
        };
        kernels::ternary_codes(
            codes_view.partition([1]),
            Arc::clone(latent),
            Arc::new(mk_scale_view()),
        )
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The WIDE ternarize (P1 extract-form + P2, codes quantized ONCE per
    /// step): bit-identical to [`crate::ternary::ternarize`] — phase 1's
    /// serial ascending chain consumes W-wide tile loads via `extract`,
    /// phase 2 unchanged (already elementwise-parallel). Requires
    /// `len % w == 0`.
    pub fn ternarize_wide_into(
        &self,
        scale_out: &Tensor<f32>,
        codes: &Tensor<i8>,
        latent: &Arc<Tensor<f32>>,
        len: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if len == 0 || w == 0 || len % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if scale_out.size() < 1 || codes.size() < len || latent.size() < len {
            return Err(KernelError::Shape {
                expected: len,
                got: codes.size(),
            });
        }
        let stream = &self.stream;
        let mk_scale_view = || -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    scale_out.device_pointer().cu_deviceptr(),
                    scale_out.context().clone(),
                    vec![1],
                    vec![1],
                )
            }
        };
        kernels::ternary_absmean_wide(
            mk_scale_view().partition([1]),
            Arc::clone(latent),
            len as i32,
            len as f32,
        )
        .generics(vec![w.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        let codes_view: Tensor<i8> = unsafe {
            Tensor::borrow_raw_parts(
                codes.device_pointer().cu_deviceptr(),
                codes.context().clone(),
                vec![len as i32],
                vec![1],
            )
        };
        kernels::ternary_codes(
            codes_view.partition([1]),
            Arc::clone(latent),
            Arc::new(mk_scale_view()),
        )
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The OVERLAPPED wide ternarize (the absmean overlap round, dashi
    /// #4): the SAME two launches as [`Self::ternarize_wide_into`], on
    /// the caller's `stream`, issued WITHOUT blocking the host —
    /// [`DeviceOp::sync_on`] executes-and-synchronizes (its contract:
    /// "block until the GPU finishes"), so a multi-stream phase would
    /// serialize at the HOST even with every chain on its own stream;
    /// [`DeviceOp::async_on`] just enqueues, letting the independent
    /// grid=1 P1 bodies run CONCURRENTLY.
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `scale_out`/`codes`, keep
    /// every submitted resource alive until then (the views here are
    /// raw borrows — the base tensors must outlive the in-flight
    /// launches), and order conflicting accesses. The offload's
    /// phase-0 structure establishes all three by construction:
    /// per-slot stream affinity, struct-owned buffers, and the single
    /// context sync that joins before the scales are read.
    pub unsafe fn ternarize_wide_async_on(
        &self,
        stream: &Arc<Stream>,
        scale_out: &Tensor<f32>,
        codes: &Tensor<i8>,
        latent: &Arc<Tensor<f32>>,
        len: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if len == 0 || w == 0 || len % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if scale_out.size() < 1 || codes.size() < len || latent.size() < len {
            return Err(KernelError::Shape {
                expected: len,
                got: codes.size(),
            });
        }
        let mk_scale_view = || -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    scale_out.device_pointer().cu_deviceptr(),
                    scale_out.context().clone(),
                    vec![1],
                    vec![1],
                )
            }
        };
        unsafe {
            kernels::ternary_absmean_wide(
                mk_scale_view().partition([1]),
                Arc::clone(latent),
                len as i32,
                len as f32,
            )
            .generics(vec![w.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        let codes_view: Tensor<i8> = unsafe {
            Tensor::borrow_raw_parts(
                codes.device_pointer().cu_deviceptr(),
                codes.context().clone(),
                vec![len as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::ternary_codes(
                codes_view.partition([1]),
                Arc::clone(latent),
                Arc::new(mk_scale_view()),
            )
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The WIDE transpose (order-preserving coalescing, W lanes = W
    /// adjacent columns per program): bit-identical to looping
    /// [`crate::ternary::ternary_accumulate_transpose`] over the `m`
    /// tokens — each lane runs the CPU reference's own i-ascending chain.
    /// Requires `k % w == 0`; `w` reaches the kernel as the const-generic
    /// `W` (one JIT instantiation per `(k, w)` pair).
    pub fn transpose_batched_wide_into(
        &self,
        d_x: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || k % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < m * k || d_y.size() < m * n || codes.size() < n * k {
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
        kernels::ternary_transpose_batched_wide(
            out_view.partition([w]),
            Arc::clone(d_y),
            Arc::clone(codes),
            scale,
            n as i32,
        )
        .generics(vec![k.to_string(), w.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::transpose_batched_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_x`, keep every submitted
    /// resource alive until then (the views here are raw borrows — the
    /// base tensors must outlive the in-flight launch), and order
    /// conflicting accesses. The offload's whole-step dependency
    /// analysis (dashi #4, the sweep's design note) establishes all
    /// three by construction: single-stream FIFO order, struct-owned
    /// buffers, and the d2h joins at every host-consumption site.
    pub unsafe fn transpose_batched_wide_async_on(
        &self,
        d_x: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || k % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < m * k || d_y.size() < m * n || codes.size() < n * k {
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
            kernels::ternary_transpose_batched_wide(
                out_view.partition([w]),
                Arc::clone(d_y),
                Arc::clone(codes),
                scale,
                n as i32,
            )
            .generics(vec![k.to_string(), w.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The WIDE + PIPELINED transpose (the rung-3 latency SPIKE, answered
    /// NEGATIVE — see the kernel docs for the measured verdict; kept as
    /// the re-runnable record): bit-identical math to
    /// [`Self::transpose_batched_wide_into`], double-buffered loads.
    /// Requires `k % w == 0`.
    pub fn transpose_batched_wide_pipe_into(
        &self,
        d_x: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || k % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_x.size() < m * k || d_y.size() < m * n || codes.size() < n * k {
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
        kernels::ternary_transpose_batched_wide_pipe(
            out_view.partition([w]),
            Arc::clone(d_y),
            Arc::clone(codes),
            scale,
            n as i32,
        )
        .generics(vec![k.to_string(), w.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The WIDE STE gradient (order-preserving coalescing, W lanes = W
    /// adjacent columns per program): the production t-ascending
    /// accumulation per lane; generic products, the FMA seam re-pinned by
    /// the gate at each W. Requires `k % w == 0`.
    pub fn ste_grad_batched_wide_into(
        &self,
        d_latent: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || k % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_latent.size() < n * k || d_y.size() < m * n || x.size() < m * k {
            return Err(KernelError::Shape {
                expected: n * k,
                got: d_latent.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_latent.device_pointer().cu_deviceptr(),
                d_latent.context().clone(),
                vec![(n * k) as i32],
                vec![1],
            )
        };
        kernels::ternary_ste_grad_batched_wide(
            out_view.partition([w]),
            Arc::clone(d_y),
            Arc::clone(x),
            m as i32,
            n as i32,
        )
        .generics(vec![k.to_string(), w.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The SEGMENTED STE (the rung-3 offload's harness-faithful form):
    /// `d_latent[i·k + j] = Σ_s (Σ_t d_y[s·seq + t, i] · x[s·seq + t, j])`
    /// — per-sequence inner sums from 0, sequence sums added s-ascending.
    /// BIT-IDENTICAL to the production two-level accumulation (the
    /// per-sequence grads buffer + the caller's element-wise adds) BY
    /// CONSTRUCTION — see the kernel docs for the argument (the flat
    /// t-ascending chain is NOT bit-identical to it in general).
    /// Requires `k % w == 0` and `m % seq == 0`.
    pub fn ste_grad_segmented_wide_into(
        &self,
        d_latent: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        seq: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || seq == 0 || k % w != 0 || m % seq != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_latent.size() < n * k || d_y.size() < m * n || x.size() < m * k {
            return Err(KernelError::Shape {
                expected: n * k,
                got: d_latent.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_latent.device_pointer().cu_deviceptr(),
                d_latent.context().clone(),
                vec![(n * k) as i32],
                vec![1],
            )
        };
        kernels::ternary_ste_grad_segmented_wide(
            out_view.partition([w]),
            Arc::clone(d_y),
            Arc::clone(x),
            m as i32,
            n as i32,
        )
        .generics(vec![k.to_string(), w.to_string(), seq.to_string()])
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::ste_grad_segmented_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_latent`, keep every
    /// submitted resource alive until then (the views here are raw
    /// borrows — the base tensors must outlive the in-flight launch),
    /// and order conflicting accesses. The offload's whole-step
    /// dependency analysis (dashi #4, the sweep's design note)
    /// establishes all three by construction: single-stream FIFO order,
    /// struct-owned buffers, and the d2h joins at every
    /// host-consumption site.
    pub unsafe fn ste_grad_segmented_wide_async_on(
        &self,
        d_latent: &Tensor<f32>,
        d_y: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
        seq: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || seq == 0 || k % w != 0 || m % seq != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if d_latent.size() < n * k || d_y.size() < m * n || x.size() < m * k {
            return Err(KernelError::Shape {
                expected: n * k,
                got: d_latent.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                d_latent.device_pointer().cu_deviceptr(),
                d_latent.context().clone(),
                vec![(n * k) as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::ternary_ste_grad_segmented_wide(
                out_view.partition([w]),
                Arc::clone(d_y),
                Arc::clone(x),
                m as i32,
                n as i32,
            )
            .generics(vec![k.to_string(), w.to_string(), seq.to_string()])
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The rung-4 POC launch: elementwise [`bitexact_exp`] over `n`
    /// inputs (one program per element). Gates E1-E4 in the probe.
    pub fn bitexact_exp_poc_into(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        n: usize,
    ) -> Result<(), KernelError> {
        if n == 0 || out.size() < n || x.size() < n {
            return Err(KernelError::Shape {
                expected: n,
                got: out.size(),
            });
        }
        let stream = &self.stream;
        let out_view: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                out.device_pointer().cu_deviceptr(),
                out.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        kernels::bitexact_exp_poc(out_view.partition([1]), Arc::clone(x))
            .sync_on(stream)
            .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The WIDE forward accumulate (order-preserving coalescing, the
    /// extract form): bit-identical to looping
    /// [`crate::ternary::ternary_accumulate`] over the `m` tokens; the
    /// serial j-ascending chain consumes W-wide tile loads via `extract`.
    /// Requires `k % w == 0`.
    pub fn accumulate_batched_wide_into(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || k % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < m * n || x.size() < m * k || codes.size() < n * k {
            return Err(KernelError::Shape {
                expected: m * n,
                got: out.size(),
            });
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
        kernels::ternary_accumulate_batched_wide(
            out_view.partition([1]),
            Arc::clone(x),
            Arc::clone(codes),
            scale,
            n as i32,
        )
        .generics(vec![k.to_string(), w.to_string()])
        .compile_options(CompileOptions {
            num_worker_warps_per_cta: Some(FWD_ACCUMULATE_WORKER_WARPS),
            ..CompileOptions::default()
        })
        .sync_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (dashi #4, the whole-step L-B round): the
    /// same launch as [`Self::accumulate_batched_wide_into`] enqueued
    /// WITHOUT blocking the host — [`DeviceOp::async_on`] just enqueues
    /// while [`DeviceOp::sync_on`] executes-and-blocks (its trait
    /// contract).
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `out`, keep every submitted
    /// resource alive until then (the views here are raw borrows — the
    /// base tensors must outlive the in-flight launch), and order
    /// conflicting accesses. The offload's whole-step dependency
    /// analysis (dashi #4, the sweep's design note) establishes all
    /// three by construction: single-stream FIFO order, struct-owned
    /// buffers, and the d2h joins at every host-consumption site.
    pub unsafe fn accumulate_batched_wide_async_on(
        &self,
        out: &Tensor<f32>,
        x: &Arc<Tensor<f32>>,
        codes: &Arc<Tensor<i8>>,
        scale: f32,
        m: usize,
        n: usize,
        k: usize,
        w: usize,
    ) -> Result<(), KernelError> {
        if k == 0 || m == 0 || n == 0 || w == 0 || k % w != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if out.size() < m * n || x.size() < m * k || codes.size() < n * k {
            return Err(KernelError::Shape {
                expected: m * n,
                got: out.size(),
            });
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
        unsafe {
            kernels::ternary_accumulate_batched_wide(
                out_view.partition([1]),
                Arc::clone(x),
                Arc::clone(codes),
                scale,
                n as i32,
            )
            .generics(vec![k.to_string(), w.to_string()])
            .compile_options(CompileOptions {
                num_worker_warps_per_cta: Some(FWD_ACCUMULATE_WORKER_WARPS),
                ..CompileOptions::default()
            })
            .async_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }
}

/// A borrowed 1-D view into `buf` at `elem_offset` — the rung-3
/// batched-buffer primitive: ONE device allocation per data class
/// (latents, codes, activations, scales), slot views per tensor. This is
/// what turns the rung-2 bridge's per-tensor crossing copies (42 unbatched
/// H2D/D2H, 1.2 ms aggregate) into one copy per direction, and the 14
/// separate 4-byte scale reads into one batched read. The view borrows
/// `buf`'s memory (no allocation, no copy): `buf` must outlive the view
/// and every launch consuming it, and `elem_offset + len` must lie within
/// `buf`'s extent — the wrapper-side size checks assert the latter the
/// same way every kernel wrapper does.
pub fn slot_view_f32(buf: &Tensor<f32>, elem_offset: usize, len: usize) -> Tensor<f32> {
    let base = buf.device_pointer().cu_deviceptr();
    let off_bytes = (elem_offset * std::mem::size_of::<f32>()) as u64;
    unsafe {
        Tensor::borrow_raw_parts(
            base + off_bytes,
            buf.context().clone(),
            vec![len as i32],
            vec![1],
        )
    }
}

/// The i8 codes-buffer slot view (see [`slot_view_f32`]).
pub fn slot_view_i8(buf: &Tensor<i8>, elem_offset: usize, len: usize) -> Tensor<i8> {
    let base = buf.device_pointer().cu_deviceptr();
    unsafe {
        Tensor::borrow_raw_parts(
            base + elem_offset as u64,
            buf.context().clone(),
            vec![len as i32],
            vec![1],
        )
    }
}
/// The rung-4 spike's CPU companion: exp as a FIXED-ORDER f32
/// polynomial — the IDENTICAL formula as the GPU kernel
/// [`kernels::bitexact_exp_poc`] (the same literals, the same op
/// order). This is the bit-exactness-by-construction answer to the
/// rung-4 question ("can the transcendental classes be made bit-exact?
/// — yes: ELIMINATE the transcendental, share the formula, let both
/// sides round identically"). NOT a production kernel: the production
/// softmax-CE/attention keep libm (their trajectories are the recorded
/// record); this companion exists behind the `cutile` feature as the
/// PoC's reference side. The construction (see the kernel docs): exact
/// 2^-8 scaling, degree-8 Taylor Horner, 8 squarings, the -87 clamp
/// (everything stays normal — no subnormal/FTZ seam). The ACCURACY
/// seam vs libm (~1e-4 relative, the Horner rounding amplified 256×)
/// is a recorded property, gated E4 in the probe.
pub fn bitexact_exp(x: f32) -> f32 {
    if x < -87.0 {
        return 0.0;
    }
    let r = x * 0.00390625_f32;
    let mut p = 0.000024801_587_f32;
    p = p * r + 0.000198412_7_f32;
    p = p * r + 0.001388888_9_f32;
    p = p * r + 0.008333333_f32;
    p = p * r + 0.041666668_f32;
    p = p * r + 0.16666667_f32;
    p = p * r + 0.5_f32;
    p = p * r + 1.0_f32;
    p = p * r + 1.0_f32;
    p = p * p;
    p = p * p;
    p = p * p;
    p = p * p;
    p = p * p;
    p = p * p;
    p = p * p;
    p = p * p;
    p
}
