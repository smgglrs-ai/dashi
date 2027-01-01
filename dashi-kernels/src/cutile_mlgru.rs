//! The MLGRU recurrence on the GPU (dashi #4, the TinyMLM bridge's M1a
//! spike, behind `cutile`): the matched-companion twins of
//! [`crate::mlgru`] plus the t-scan kernels — the ONE genuinely new
//! kernel grammar the bridge needs (dashi #4's design record, the
//! 2027-01-01 groom: gate math = the silu-glu transcendental class,
//! BitLinears = the batched ternary class, the t-scan = the new surface).
//!
//! # The class mapping (recorded before code, per the groom)
//!
//! - **Gate math** (σ twice, SiLU once per (t,e) fwd; σ three times,
//!   SiLU once bwd): the silu-glu class verbatim — `bitexact_exp_tile_w`
//!   is [`crate::cutile_rung4`]'s shape-generic construction (the same
//!   literals/op order as [`crate::cutile_ternary::bitexact_exp`]), σ is
//!   `divf(one, one + exp(negf(x)))` at NearestEven/no-FTZ (the GL pins).
//! - **The state update** (h = f·h_prev + (1−f)·c fwd; the BPTT carry
//!   bwd): the t-scan — grid over (seq, d/W-block), serial t-loop inside
//!   one program (ascending fwd, descending bwd — the mathematically
//!   forced direction), the state CARRIED IN A REGISTER TILE. Precedent:
//!   tempura's GDN row-parallel recurrence (probe-gated vs CPU on this
//!   toolchain) proves the scan class compiles + runs bit-exact.
//! - **Loads/stores**: inputs via computed-index `[W]` partition loads
//!   (the STE class); outputs via `GatherScatterView`/`store_view_raw`
//!   scatter stores (the tempura flash-attn epilogue class — first dashi
//!   use; keeps the `[T][d]` layout NATIVE: no transposes, no M-padding,
//!   T stays a runtime loop bound, W the only const generic).
//!
//! # Bit-exactness (the matched-companion grammar)
//!
//! The CPU companions below are [`crate::mlgru`]'s op sequences VERBATIM
//! with the ONE transcendental swapped (exp →
//! [`crate::cutile_ternary::bitexact_exp`], the silu-glu rule); the GPU
//! kernels replicate the companions' per-element op sequences on `[W]`
//! lanes. Elementwise tile ops never reorder within a lane, every value
//! is a pure function of the program's own loads, and there is no
//! cross-program reduction anywhere — zero-delta by construction, the
//! ternary-kernel argument. The mul+add pairs (`f·h_prev + (1−f)·c`,
//! `carry + d_op·a_g·σ'(h)`) ride the STE-class measured-uncontracted
//! toolchain pin: the MG gates trip FAIL-CLOSED if a tileiras update
//! starts contracting them. The identity grammar: a cutile-built
//! TinyMLM run is a NEW experiment identity (the seam set extends to
//! +MLGRU-recurrence); feature-off builds keep libm verbatim.
//!
//! # The [1]-load lesson, applied
//!
//! The recurrence's per-t inputs are `[W]`-wide computed-index loads
//! (NOT per-element `[1]` serial chains — the dkv 485 µs/launch
//! attribution class), the state never round-trips through memory
//! inside the scan, and the whole window is MEASURED (probe bench +
//! nsys) before any recovery claim — a negative recovery at science
//! scale is a recorded finding, not a failure.

use std::sync::Arc;

use cuda_core::Stream;
use cutile::prelude::{DeviceOp, TileKernel};
use cutile::tensor::Tensor;
use dashi_kernel_api::KernelError;

/// The bit-exact MLGRU forward companion (behind `cutile`): the
/// PRODUCTION [`crate::mlgru::mlgru_forward`] op sequence verbatim with
/// the exp swapped — σ through [`crate::cutile_rung4::sigmoid_bitexact`],
/// SiLU through [`crate::cutile_rung4::silu_bitexact`]. The gate's
/// reference for [`kernels::mlgru_forward_wide`] (zero delta), and the
/// cutile CPU arm's own computation (the attn_fwd rule: f32/feature-off
/// keeps libm verbatim, a cutile tinymlm run is a NEW identity).
pub fn mlgru_forward_bitexact(
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h_out: &mut [f32],
    op_out: &mut [f32],
) {
    use crate::cutile_rung4::{sigmoid_bitexact, silu_bitexact};
    assert!(t_len >= 1, "MLGRU needs at least one timestep");
    assert!(d >= 1, "MLGRU needs d >= 1");
    assert_eq!(
        a_f.len(),
        t_len * d,
        "a_f: {} elements, expected {}x{}",
        a_f.len(),
        t_len,
        d
    );
    assert_eq!(
        a_f.len(),
        a_c.len(),
        "a_f {} != a_c {}",
        a_f.len(),
        a_c.len()
    );
    assert_eq!(
        a_f.len(),
        a_g.len(),
        "a_f {} != a_g {}",
        a_f.len(),
        a_g.len()
    );
    assert_eq!(
        a_f.len(),
        h_out.len(),
        "a_f {} != h_out {}",
        a_f.len(),
        h_out.len()
    );
    assert_eq!(
        a_f.len(),
        op_out.len(),
        "a_f {} != op_out {}",
        a_f.len(),
        op_out.len()
    );
    let mut h_prev = vec![0.0f32; d];
    for t in 0..t_len {
        for e in 0..d {
            let f = sigmoid_bitexact(a_f[t * d + e]);
            let c = silu_bitexact(a_c[t * d + e]);
            let h = f * h_prev[e] + (1.0 - f) * c;
            h_out[t * d + e] = h;
            op_out[t * d + e] = a_g[t * d + e] * sigmoid_bitexact(h);
            h_prev[e] = h;
        }
    }
}

/// The bit-exact MLGRU backward companion: the PRODUCTION
/// [`crate::mlgru::mlgru_backward`] op sequence verbatim with the exp
/// swapped (the three per-t e-loops keep the production's structure).
/// The gate's reference for [`kernels::mlgru_backward_wide`].
pub fn mlgru_backward_bitexact(
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h: &[f32],
    d_op: &[f32],
    d_a_f: &mut [f32],
    d_a_c: &mut [f32],
    d_a_g: &mut [f32],
) {
    use crate::cutile_rung4::sigmoid_bitexact;
    assert_eq!(
        d_op.len(),
        a_f.len(),
        "d_op {} != a_f {}",
        d_op.len(),
        a_f.len()
    );
    assert_eq!(
        d_a_f.len(),
        a_f.len(),
        "d_a_f {} != a_f {}",
        d_a_f.len(),
        a_f.len()
    );
    assert_eq!(
        d_a_c.len(),
        a_c.len(),
        "d_a_c {} != a_c {}",
        d_a_c.len(),
        a_c.len()
    );
    assert_eq!(
        d_a_g.len(),
        a_g.len(),
        "d_a_g {} != a_g {}",
        d_a_g.len(),
        a_g.len()
    );
    assert!(t_len >= 1, "MLGRU needs at least one timestep");
    assert!(d >= 1, "MLGRU needs d >= 1");
    assert_eq!(
        a_f.len(),
        t_len * d,
        "a_f: {} elements, expected {}x{}",
        a_f.len(),
        t_len,
        d
    );
    assert_eq!(
        a_f.len(),
        a_c.len(),
        "a_f {} != a_c {}",
        a_f.len(),
        a_c.len()
    );
    assert_eq!(
        a_f.len(),
        a_g.len(),
        "a_f {} != a_g {}",
        a_f.len(),
        a_g.len()
    );
    assert_eq!(a_f.len(), h.len(), "a_f {} != h {}", a_f.len(), h.len());
    let mut dh = vec![0.0f32; d];
    let mut carry = vec![0.0f32; d];
    for t in (0..t_len).rev() {
        for e in 0..d {
            let sig_h = sigmoid_bitexact(h[t * d + e]);
            let sig_h_prime = sig_h * (1.0 - sig_h);
            dh[e] = carry[e] + d_op[t * d + e] * a_g[t * d + e] * sig_h_prime;
        }
        for e in 0..d {
            let f = sigmoid_bitexact(a_f[t * d + e]);
            let f_prime = f * (1.0 - f);
            let s_c = sigmoid_bitexact(a_c[t * d + e]);
            let c = a_c[t * d + e] * s_c;
            let h_prev = if t == 0 { 0.0 } else { h[(t - 1) * d + e] };
            d_a_f[t * d + e] = dh[e] * (h_prev - c) * f_prime;
            let silu_prime = s_c * (1.0 + a_c[t * d + e] * (1.0 - s_c));
            d_a_c[t * d + e] = dh[e] * (1.0 - f) * silu_prime;
            carry[e] = dh[e] * f;
        }
        for e in 0..d {
            d_a_g[t * d + e] = d_op[t * d + e] * sigmoid_bitexact(h[t * d + e]);
        }
    }
}

#[cutile::module]
pub mod kernels {
    use cutile::core::*;
    use cutile::tileir::*;

    /// The bitexact-exp construction on a `[W]` lane tile — the IDENTICAL
    /// literals and op order as [`crate::cutile_ternary::bitexact_exp`]
    /// and rung-4's `[W]` form (the silu-glu class's own; the MG gates
    /// pin this copy's bit-identity per W, fail-closed on a cutile
    /// update).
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

    /// σ on a `[W]` lane tile — [`crate::cutile_rung4::sigmoid_bitexact`]'s
    /// op sequence verbatim: `1/(1 + exp(−x))`, the divide at IEEE
    /// nearest-even with denormals unflushed (the silu-glu pins).
    fn sigmoid_tile_w<const W: i32>(x: Tile<f32, { [W] }>) -> Tile<f32, { [W] }> {
        let one: Tile<f32, { [W] }> = broadcast_scalar(1.0_f32, shape![W]);
        divf(
            one,
            one + bitexact_exp_tile_w(negf(x)),
            rounding::NearestEven,
            ftz::Disabled,
        )
    }

    /// The MLGRU forward t-scan (M1a): grid over (seq, d/W-block), the
    /// serial t-loop ASCENDING inside one program, the state `h` CARRIED
    /// IN A REGISTER TILE (the GDN row-parallel precedent). Per (t, lane)
    /// the companion [`super::mlgru_forward_bitexact`]'s op sequence
    /// verbatim: `f = σ(a_f)`, `c = a_c·σ(a_c)`, `h = f·h_prev +
    /// (1−f)·c`, `op = a_g·σ(h)`. Inputs are `[seqs·T·d]` row-major
    /// ([T][d] per sequence), read as `[W]`-wide computed-index partition
    /// loads (the STE class — no [1]-load serial chains); `h_out`/`op_out`
    /// are `[seqs·T·d, 1]` rank-2 scatter targets written through
    /// `GatherScatterView`/`store_view_raw` at computed per-lane indices
    /// (the tempura flash-attn epilogue class) — the [T][d] layout stays
    /// NATIVE (no transposes, no M-padding). Requires `d % W == 0`
    /// (host-enforced). The mul+add pairs ride the STE-class
    /// uncontracted-toolchain pin (the MG gates trip fail-closed on a
    /// tileiras contraction change).
    #[cutile::entry()]
    pub unsafe fn mlgru_forward_wide<const W: i32>(
        a_f: &Tensor<f32, { [-1] }>,
        a_c: &Tensor<f32, { [-1] }>,
        a_g: &Tensor<f32, { [-1] }>,
        h_out: &Tensor<f32, { [-1, 1] }>,
        op_out: &Tensor<f32, { [-1, 1] }>,
        t_len: i32,
        d: i32,
        seqs: i32,
    ) {
        let p = program_id(0);
        let blocks = d / W;
        let s = p / blocks;
        let jb = p % blocks;
        let part_f = a_f.partition(shape![W]);
        let part_c = a_c.partition(shape![W]);
        let part_g = a_g.partition(shape![W]);
        let h_view: GatherScatterView<f32, { [W, 1] }, 0> =
            make_gather_scatter_view(h_out, shape![W, 1], padding::None);
        let op_view: GatherScatterView<f32, { [W, 1] }, 0> =
            make_gather_scatter_view(op_out, shape![W, 1], padding::None);
        let one: Tile<f32, { [W] }> = broadcast_scalar(1.0_f32, shape![W]);
        // h_{-1} = 0 (the paper's convention, the production kernel's own)
        let mut hp: Tile<f32, { [W] }> = constant(0.0_f32, shape![W]);
        let mut t: i32 = 0;
        while t < t_len {
            let base: i32 = (s * t_len + t) * blocks + jb;
            let af: Tile<f32, { [W] }> = part_f.load([base]);
            let ac: Tile<f32, { [W] }> = part_c.load([base]);
            let ag: Tile<f32, { [W] }> = part_g.load([base]);
            let f = sigmoid_tile_w(af);
            let sc = sigmoid_tile_w(ac);
            let c = ac * sc;
            let h = f * hp + (one - f) * c;
            let sh = sigmoid_tile_w(h);
            let op = ag * sh;
            let eidx: Tile<i32, { [W] }> = iota(shape![W]) + broadcast_scalar(base * W, shape![W]);
            let _stored_h: Token = store_view_raw(
                &h_view,
                h.reshape(shape![W, 1]),
                (eidx, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
            );
            let _stored_op: Token = store_view_raw(
                &op_view,
                op.reshape(shape![W, 1]),
                (eidx, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
            );
            hp = h;
            t = t + 1;
        }
    }

    /// The MLGRU backward t-scan (M1a): the SAME kernel shape with the
    /// t-loop DESCENDING (the mathematically forced direction — `d_h_t`
    /// receives `f_{t+1}·d_h_{t+1}` from the future) and the CARRY
    /// (`f_{t+1}·d_h_{t+1}`) as the register-resident state. Per (t,
    /// lane) the companion [`super::mlgru_backward_bitexact`]'s op
    /// sequence verbatim: `dh = carry + d_op·a_g·σ'(h)`,
    /// `d_a_f = dh·(h_prev − c)·σ'(a_f)`, `d_a_c = dh·(1−f)·silu'(a_c)`,
    /// `carry = dh·f`, `d_a_g = d_op·σ(h)` (the σ(h) recomputes the
    /// companion's third loop's own value — same op, same bits). `h` is
    /// the forward's cached post-update state `[seqs·T·d]` read as
    /// `[W]`-wide computed-index loads; at `t == 0` the `h_prev` select
    /// pins the 0 (the production kernel's own `if t == 0` — the dummy
    /// clamped load at `t == 0` reads `h[0]`, in bounds, discarded).
    /// `d_a_f`/`d_a_c`/`d_a_g` are `[seqs·T·d, 1]` scatter targets.
    #[cutile::entry()]
    pub unsafe fn mlgru_backward_wide<const W: i32>(
        a_f: &Tensor<f32, { [-1] }>,
        a_c: &Tensor<f32, { [-1] }>,
        a_g: &Tensor<f32, { [-1] }>,
        h: &Tensor<f32, { [-1] }>,
        d_op: &Tensor<f32, { [-1] }>,
        d_a_f: &Tensor<f32, { [-1, 1] }>,
        d_a_c: &Tensor<f32, { [-1, 1] }>,
        d_a_g: &Tensor<f32, { [-1, 1] }>,
        t_len: i32,
        d: i32,
        seqs: i32,
    ) {
        let p = program_id(0);
        let blocks = d / W;
        let s = p / blocks;
        let jb = p % blocks;
        let part_f = a_f.partition(shape![W]);
        let part_c = a_c.partition(shape![W]);
        let part_g = a_g.partition(shape![W]);
        let part_h = h.partition(shape![W]);
        let part_o = d_op.partition(shape![W]);
        let daf_view: GatherScatterView<f32, { [W, 1] }, 0> =
            make_gather_scatter_view(d_a_f, shape![W, 1], padding::None);
        let dac_view: GatherScatterView<f32, { [W, 1] }, 0> =
            make_gather_scatter_view(d_a_c, shape![W, 1], padding::None);
        let dag_view: GatherScatterView<f32, { [W, 1] }, 0> =
            make_gather_scatter_view(d_a_g, shape![W, 1], padding::None);
        let one: Tile<f32, { [W] }> = broadcast_scalar(1.0_f32, shape![W]);
        let zero: Tile<f32, { [W] }> = constant(0.0_f32, shape![W]);
        // t−1 clamped at 0 (the dummy h[0] read at t == 0 is discarded by
        // the select below) — computed on a [1] tile + tile_to_scalar,
        // the flash-attn kv_len pattern (no scalar if-expressions)
        let one_i: Tile<i32, { [1] }> = broadcast_scalar(1_i32, shape![1]);
        let zero_i: Tile<i32, { [1] }> = broadcast_scalar(0_i32, shape![1]);
        // d_h_T's carry starts at 0 (no future past the sequence)
        let mut carry: Tile<f32, { [W] }> = constant(0.0_f32, shape![W]);
        let mut t: i32 = t_len - 1;
        while t >= 0 {
            let tt: Tile<i32, { [1] }> = broadcast_scalar(t, shape![1]);
            let tm1: Tile<i32, { [1] }> = select(ge_tile(tt, one_i), tt - one_i, zero_i);
            let t_prev: i32 = tile_to_scalar(tm1.reshape(shape![]));
            let base: i32 = (s * t_len + t) * blocks + jb;
            let prev: i32 = (s * t_len + t_prev) * blocks + jb;
            let af: Tile<f32, { [W] }> = part_f.load([base]);
            let ac: Tile<f32, { [W] }> = part_c.load([base]);
            let ag: Tile<f32, { [W] }> = part_g.load([base]);
            let dop: Tile<f32, { [W] }> = part_o.load([base]);
            let ht: Tile<f32, { [W] }> = part_h.load([base]);
            let hp_raw: Tile<f32, { [W] }> = part_h.load([prev]);
            let is_first: Tile<bool, { [W] }> = eq_tile(
                broadcast_scalar(t, shape![W]),
                broadcast_scalar(0_i32, shape![W]),
            );
            let hp = select(is_first, zero, hp_raw);
            let sh = sigmoid_tile_w(ht);
            let shp = sh * (one - sh);
            let dh = carry + dop * ag * shp;
            let f = sigmoid_tile_w(af);
            let fp = f * (one - f);
            let sc = sigmoid_tile_w(ac);
            let c = ac * sc;
            let sp = sc * (one + ac * (one - sc));
            let daf = dh * (hp - c) * fp;
            let dac = dh * (one - f) * sp;
            let dag = dop * sh;
            let eidx: Tile<i32, { [W] }> = iota(shape![W]) + broadcast_scalar(base * W, shape![W]);
            let _s1: Token = store_view_raw(
                &daf_view,
                daf.reshape(shape![W, 1]),
                (eidx, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
            );
            let _s2: Token = store_view_raw(
                &dac_view,
                dac.reshape(shape![W, 1]),
                (eidx, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
            );
            let _s3: Token = store_view_raw(
                &dag_view,
                dag.reshape(shape![W, 1]),
                (eidx, 0i32),
                None,
                ordering::Weak,
                scope::Device,
                tma::Disabled,
                None,
                [false, false],
            );
            carry = dh * f;
            t = t - 1;
        }
    }
}

/// Host-side dispatcher for the MLGRU t-scan family (the
/// `CutileRung4` pattern): one stream, shape validation (fail closed),
/// const-generic-W launches. `seqs·t_len·d` is the per-tensor element
/// count; outputs are the RANK-2 `[n, 1]` scatter-target tensors the
/// kernels write through gather/scatter views.
pub struct CutileMlgru {
    stream: Arc<Stream>,
}

unsafe impl Send for CutileMlgru {}
unsafe impl Sync for CutileMlgru {}

impl CutileMlgru {
    pub fn from_stream(stream: Arc<Stream>) -> Self {
        CutileMlgru { stream }
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// `mlgru_forward` over `seqs` sequences of `t_len` steps at width
    /// `d` (one batched launch). `h_out`/`op_out` are `[seqs·t_len·d, 1]`
    /// rank-2 tensors. Fails closed on shape mismatch or launch error.
    pub fn forward_into(
        &self,
        a_f: &Arc<Tensor<f32>>,
        a_c: &Arc<Tensor<f32>>,
        a_g: &Arc<Tensor<f32>>,
        h_out: &Arc<Tensor<f32>>,
        op_out: &Arc<Tensor<f32>>,
        t_len: usize,
        d: usize,
        seqs: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        let n = seqs * t_len * d;
        if t_len == 0 || d == 0 || seqs == 0 || w_lane == 0 || d % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if a_f.size() < n
            || a_c.size() < n
            || a_g.size() < n
            || h_out.size() < n
            || op_out.size() < n
        {
            return Err(KernelError::Shape {
                expected: n,
                got: a_f.size(),
            });
        }
        let stream = &self.stream;
        unsafe {
            kernels::mlgru_forward_wide(
                Arc::clone(a_f),
                Arc::clone(a_c),
                Arc::clone(a_g),
                Arc::clone(h_out),
                Arc::clone(op_out),
                t_len as i32,
                d as i32,
                seqs as i32,
            )
            .generics(vec![w_lane.to_string()])
            .grid(((seqs * (d / w_lane)) as u32, 1, 1))
            .sync_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant (the offload's L-B discipline): the same
    /// launch as [`Self::forward_into`] enqueued WITHOUT blocking the
    /// host. Same-stream FIFO order + struct-owned buffers + the d2h
    /// join = the `async_on` contract.
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `h_out`/`op_out`, keep every
    /// submitted resource alive until then, and order conflicting
    /// accesses.
    pub unsafe fn forward_async_on(
        &self,
        a_f: &Arc<Tensor<f32>>,
        a_c: &Arc<Tensor<f32>>,
        a_g: &Arc<Tensor<f32>>,
        h_out: &Arc<Tensor<f32>>,
        op_out: &Arc<Tensor<f32>>,
        t_len: usize,
        d: usize,
        seqs: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        let n = seqs * t_len * d;
        if t_len == 0 || d == 0 || seqs == 0 || w_lane == 0 || d % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if a_f.size() < n
            || a_c.size() < n
            || a_g.size() < n
            || h_out.size() < n
            || op_out.size() < n
        {
            return Err(KernelError::Shape {
                expected: n,
                got: a_f.size(),
            });
        }
        let stream = &self.stream;
        kernels::mlgru_forward_wide(
            Arc::clone(a_f),
            Arc::clone(a_c),
            Arc::clone(a_g),
            Arc::clone(h_out),
            Arc::clone(op_out),
            t_len as i32,
            d as i32,
            seqs as i32,
        )
        .generics(vec![w_lane.to_string()])
        .grid(((seqs * (d / w_lane)) as u32, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// `mlgru_backward` over `seqs` sequences (one batched launch). `h`
    /// may be the forward's `[n, 1]` rank-2 output — the rank-1 load view
    /// is borrowed internally (the slot-view pattern).
    /// `d_a_f`/`d_a_c`/`d_a_g` are `[n, 1]` rank-2 scatter targets.
    /// Fails closed on shape mismatch or launch error.
    pub fn backward_into(
        &self,
        a_f: &Arc<Tensor<f32>>,
        a_c: &Arc<Tensor<f32>>,
        a_g: &Arc<Tensor<f32>>,
        h: &Arc<Tensor<f32>>,
        d_op: &Arc<Tensor<f32>>,
        d_a_f: &Arc<Tensor<f32>>,
        d_a_c: &Arc<Tensor<f32>>,
        d_a_g: &Arc<Tensor<f32>>,
        t_len: usize,
        d: usize,
        seqs: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        let n = seqs * t_len * d;
        if t_len == 0 || d == 0 || seqs == 0 || w_lane == 0 || d % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if a_f.size() < n
            || a_c.size() < n
            || a_g.size() < n
            || h.size() < n
            || d_op.size() < n
            || d_a_f.size() < n
            || d_a_c.size() < n
            || d_a_g.size() < n
        {
            return Err(KernelError::Shape {
                expected: n,
                got: a_f.size(),
            });
        }
        let stream = &self.stream;
        let h_flat: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                h.device_pointer().cu_deviceptr(),
                h.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        unsafe {
            kernels::mlgru_backward_wide(
                Arc::clone(a_f),
                Arc::clone(a_c),
                Arc::clone(a_g),
                Arc::new(h_flat),
                Arc::clone(d_op),
                Arc::clone(d_a_f),
                Arc::clone(d_a_c),
                Arc::clone(d_a_g),
                t_len as i32,
                d as i32,
                seqs as i32,
            )
            .generics(vec![w_lane.to_string()])
            .grid(((seqs * (d / w_lane)) as u32, 1, 1))
            .sync_on(stream)
        }
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }

    /// The ASYNC sweep variant: the same launch as [`Self::backward_into`]
    /// enqueued WITHOUT blocking the host.
    ///
    /// # Safety
    ///
    /// The caller owns the `async_on` contract verbatim: establish GPU
    /// completion before any host access to `d_a_f`/`d_a_c`/`d_a_g`,
    /// keep every submitted resource alive until then, and order
    /// conflicting accesses.
    pub unsafe fn backward_async_on(
        &self,
        a_f: &Arc<Tensor<f32>>,
        a_c: &Arc<Tensor<f32>>,
        a_g: &Arc<Tensor<f32>>,
        h: &Arc<Tensor<f32>>,
        d_op: &Arc<Tensor<f32>>,
        d_a_f: &Arc<Tensor<f32>>,
        d_a_c: &Arc<Tensor<f32>>,
        d_a_g: &Arc<Tensor<f32>>,
        t_len: usize,
        d: usize,
        seqs: usize,
        w_lane: usize,
    ) -> Result<(), KernelError> {
        let n = seqs * t_len * d;
        if t_len == 0 || d == 0 || seqs == 0 || w_lane == 0 || d % w_lane != 0 {
            return Err(KernelError::Shape {
                expected: 1,
                got: 0,
            });
        }
        if a_f.size() < n
            || a_c.size() < n
            || a_g.size() < n
            || h.size() < n
            || d_op.size() < n
            || d_a_f.size() < n
            || d_a_c.size() < n
            || d_a_g.size() < n
        {
            return Err(KernelError::Shape {
                expected: n,
                got: a_f.size(),
            });
        }
        let stream = &self.stream;
        let h_flat: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(
                h.device_pointer().cu_deviceptr(),
                h.context().clone(),
                vec![n as i32],
                vec![1],
            )
        };
        kernels::mlgru_backward_wide(
            Arc::clone(a_f),
            Arc::clone(a_c),
            Arc::clone(a_g),
            Arc::new(h_flat),
            Arc::clone(d_op),
            Arc::clone(d_a_f),
            Arc::clone(d_a_c),
            Arc::clone(d_a_g),
            t_len as i32,
            d as i32,
            seqs as i32,
        )
        .generics(vec![w_lane.to_string()])
        .grid(((seqs * (d / w_lane)) as u32, 1, 1))
        .async_on(stream)
        .map_err(|e| KernelError::Transport(e.to_string()))?;
        Ok(())
    }
}
