//! The TinyMLM mixer's GPU offload state (dashi #4, the TinyMLM bridge's
//! M1a spike + the M1b batched step, behind `cutile`): the MLGRU
//! recurrence fwd/bwd dispatched to the G20-gated t-scan kernels when a
//! GPU state is initialized, with the CPU bitexact companions as the
//! always-available fallback — the attn_fwd rule (under `cutile` BOTH
//! arms are the bitexact class, so ON≡OFF holds bit-for-bit; f32/
//! feature-off builds keep libm verbatim and the standing records
//! replay unchanged; a cutile tinymlm run is a NEW experiment identity
//! by declaration).
//!
//! # The M1a wiring shape (the per-seq dispatchers — the eval path)
//!
//! The production step is CPU-COMPOSED per sequence
//! (`loss_and_backward` per seq: fwd L0..Ln, bwd Ln..L0), so the mixer
//! runs on GPU PER SEQUENCE: per mixer call 3 async H2D + 1 async
//! launch + async D2H + ONE join (the whole-step L-B sweep's own
//! discipline — struct-owned pinned+device buffers, same-stream FIFO,
//! the dependency-forced sync). The per-layer device slots persist the
//! forward's `a_f/a_c/a_g/h` to the backward (no re-upload; `h` stays
//! device-resident — the host `LayerCache.h` slot is left ZERO in the
//! GPU arm and never read, the bwd dispatcher owning its device twin).
//! The per-seq dispatch twins stay the EVAL path's form (bit-identical
//! either way — M1a's own det-gate pair proved the composition).
//!
//! # The M1b batched bridge (the training step — one launch per layer
//! per step)
//!
//! `batch_step` runs the whole batch's forward+backward with the mixer
//! dispatched ONCE per layer per step (seqs=B) through the batched
//! t-scan launch — the loop interchange (per-seq × per-layer →
//! per-layer × per-seq) that amortizes the per-call host-API floor M1a
//! measured at 88% of the per-seq mixer cost (~27 μs/call × 21k
//! calls/step-class). The per-layer BATCHED device slots persist
//! `a_f/a_c/a_g/h` at `[seqs·n]` (seq-major: seq s at
//! `[s·n..(s+1)·n]` — the kernel's own flat layout), the batched
//! pinned staging is ONE copy per tensor per phase, and ONE stream
//! join closes each phase (the whole-step L-B sweep's discipline:
//! struct-owned buffers, single-stream FIFO, async_on
//! enqueue-then-join — the unsafe contract the design note carries).
//! Bit-invisible by construction: MG6 gates the batched kernel ≡ the
//! per-seq form at zero mismatches, and the batched composition
//! (tinymlm.rs) keeps every per-seq op chain verbatim — no cross-seq
//! reductions, the seq-order loss fold and gradient accumulation of
//! the OFF arm. The anti-vacuity counter (`batched_launches`) counts
//! ONLY actual batched GPU launches: a green gate whose ON arm
//! silently fell back to the per-seq companion is a VACUOUS PASS, and
//! the counter is what makes it detectable. Single-threaded by
//! contract (the training loop); the `Mutex` is borrow plumbing only,
//! never contention.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use cuda_core::{PinnedHostBuffer, Stream};
use cutile::api;
use cutile::prelude::DeviceOp;
use cutile::tensor::Tensor;
use dashi_kernels::cutile_mlgru::{mlgru_backward_bitexact, mlgru_forward_bitexact, CutileMlgru};
use dashi_kernels::cutile_rung4::CutileRung4;
use dashi_kernels::cutile_ternary::{slot_view_f32, slot_view_i8, CutileTernary};

/// The wiring's lane width (d=128 → 16 programs/seq; the probe gates
/// W ∈ {8,16,32} — this is the launched form's own pin).
const W_LANE: usize = 8;

/// The input-side kernels' lane width — the tiny-ternary offload's own
/// W pin (the same JIT instantiations the production offload launches,
/// the G5–G19 battery's gated form). The wide kernels require
/// `k % W == 0`; `input_side_ready` consults it.
const W_IN: usize = 32;

struct LayerSlots {
    a_f: Arc<Tensor<f32>>,
    a_c: Arc<Tensor<f32>>,
    a_g: Arc<Tensor<f32>>,
    /// The forward's cached state, DEVICE-RESIDENT to the backward.
    /// Rank-2 `[n, 1]` — the scatter-target form the kernel writes.
    h: Arc<Tensor<f32>>,
}

/// The M1b batched twins: the whole batch's mixer state per layer,
/// seq-major at `[seqs·n]` (the kernel's own flat layout).
struct BatchSlots {
    a_f: Arc<Tensor<f32>>,
    a_c: Arc<Tensor<f32>>,
    a_g: Arc<Tensor<f32>>,
    /// Rank-2 `[seqs·n, 1]` — the batched scatter-target form.
    h: Arc<Tensor<f32>>,
}

/// The M1b class-2 input side's per-layer state: the forward's
/// device-resident intermediates the backward's own sites re-read (the
/// STE x-operands `nf/nc/ng/no`, the rmsnorm-backward x-operands
/// `n1/x_in`), plus the step's gains (`attn_norm`, `gain_f/c/g/o` at
/// `[5·d]`) and the four code sets (`[4·d·d]` i8, row-major `[n,k]` —
/// the QuantW hoist's own values). All slots persist from the forward
/// phases to the backward phases of the SAME step (the optimizer
/// update happens after `batch_loss_and_backward` returns), so the
/// backward stages no gain/code crossings of its own.
struct InputSlots {
    x_in: Arc<Tensor<f32>>,
    n1: Arc<Tensor<f32>>,
    nf: Arc<Tensor<f32>>,
    nc: Arc<Tensor<f32>>,
    ng: Arc<Tensor<f32>>,
    no: Arc<Tensor<f32>>,
    gains: Arc<Tensor<f32>>,
    codes: Arc<Tensor<i8>>,
}

pub struct MlgruGpu {
    stream: Arc<Stream>,
    kern: CutileMlgru,
    t_len: usize,
    d: usize,
    /// The batched state's own batch size (the init-validated form).
    seqs: usize,
    slots: Vec<LayerSlots>,
    // shared scratch (per-call lifetime, seqs=1)
    op: Arc<Tensor<f32>>,
    d_op: Arc<Tensor<f32>>,
    d_a_f: Arc<Tensor<f32>>,
    d_a_c: Arc<Tensor<f32>>,
    d_a_g: Arc<Tensor<f32>>,
    // pinned staging (host-side, reused per call under the join)
    pin_a_f: PinnedHostBuffer<f32>,
    pin_a_c: PinnedHostBuffer<f32>,
    pin_a_g: PinnedHostBuffer<f32>,
    pin_d_op: PinnedHostBuffer<f32>,
    pin_op: PinnedHostBuffer<f32>,
    pin_d_a_f: PinnedHostBuffer<f32>,
    pin_d_a_c: PinnedHostBuffer<f32>,
    pin_d_a_g: PinnedHostBuffer<f32>,
    // the M1b batched state (per-layer slots + shared scratch + pins)
    bslots: Vec<BatchSlots>,
    bop: Arc<Tensor<f32>>,
    bd_op: Arc<Tensor<f32>>,
    bd_a_f: Arc<Tensor<f32>>,
    bd_a_c: Arc<Tensor<f32>>,
    bd_a_g: Arc<Tensor<f32>>,
    bpin_a_f: PinnedHostBuffer<f32>,
    bpin_a_c: PinnedHostBuffer<f32>,
    bpin_a_g: PinnedHostBuffer<f32>,
    bpin_d_op: PinnedHostBuffer<f32>,
    bpin_op: PinnedHostBuffer<f32>,
    bpin_d_a_f: PinnedHostBuffer<f32>,
    bpin_d_a_c: PinnedHostBuffer<f32>,
    bpin_d_a_g: PinnedHostBuffer<f32>,
    // the M1b class-2 input side: the kernel handles (SAME stream),
    // the per-layer persistent slots, the shared phase scratch, the
    // pinned staging (one packed crossing per phase)
    rung4: CutileRung4,
    tern: CutileTernary,
    islots: Vec<InputSlots>,
    // shared phase scratch (per-call lifetime under the phase join)
    a_out: Arc<Tensor<f32>>,
    o_acc: Arc<Tensor<f32>>,
    dy2: Arc<Tensor<f32>>,
    d_no: Arc<Tensor<f32>>,
    o_out: Arc<Tensor<f32>>,
    da3: Arc<Tensor<f32>>,
    nfg: Arc<Tensor<f32>>,
    fcg_out: Arc<Tensor<f32>>,
    d_n1: Arc<Tensor<f32>>,
    attn_out: Arc<Tensor<f32>>,
    ipin_x: PinnedHostBuffer<f32>,
    ipin_gains: PinnedHostBuffer<f32>,
    ipin_codes: PinnedHostBuffer<i8>,
    ipin_a: PinnedHostBuffer<f32>,
    ipin_oacc: PinnedHostBuffer<f32>,
    ipin_dy2: PinnedHostBuffer<f32>,
    ipin_oout: PinnedHostBuffer<f32>,
    ipin_da3: PinnedHostBuffer<f32>,
    ipin_fcg: PinnedHostBuffer<f32>,
    ipin_dn1: PinnedHostBuffer<f32>,
    ipin_attn: PinnedHostBuffer<f32>,
}

static GPU: OnceLock<Mutex<MlgruGpu>> = OnceLock::new();

/// The batched-launch counter (the anti-vacuity tripwire, dashi #4
/// M1b): incremented ONLY on actual batched GPU launches (fwd+bwd),
/// read by the det-gate to assert the ON arm's batched path executed
/// steps×layers×2 launches — a green gate where the arm silently fell
/// back to the per-seq companion is a VACUOUS PASS, and this counter
/// is what makes it detectable. Reset at init (after the warmup pays
/// the JIT), so a timed arm counts from zero.
static BATCHED_LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// The accumulated batched mixer-phase wall time in nanoseconds (the
/// window measurement: staging + H2D + launch + D2H + the join, per
/// phase). Reset at init alongside the counter.
static BATCHED_WINDOW_NANOS: AtomicU64 = AtomicU64::new(0);

/// The input-side batched-launch counter (the M1b class-2 anti-vacuity
/// tripwire): incremented ONLY on actual input-side GPU launches —
/// 9 per layer per step in the forward (7 in the input phase + 2 in
/// the output phase), 13 per layer per step in the backward (3 in the
/// o-site phase + 10 in the f/c/g+attn phase). Read by the det-gate
/// and the run path's ON arm to assert the input side actually
/// executed — a green gate whose ON arm silently fell back to the
/// per-seq loops is a VACUOUS PASS, and this counter is what makes it
/// detectable. Reset at init (after the warmup pays the JIT).
static INPUT_LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// The accumulated input-side phase wall time in nanoseconds (the
/// M1b class-2 window: staging + crossings + launches + the join, per
/// phase). Reset at init alongside the counter.
static INPUT_WINDOW_NANOS: AtomicU64 = AtomicU64::new(0);

/// Initialize the mixer's GPU state (idempotent). Pays the cutile JIT
/// for BOTH launched forms — the per-seq (seqs=1, the eval path) and
/// the batched (seqs, the training step) — with warmup launches so
/// timed arms see the steady state (the det-gate's warmup
/// discipline). Fails closed on any CUDA error — the caller decides
/// whether that is fatal (the det-gate: yes) or a
/// fall-back-to-CPU condition.
pub fn init(t_len: usize, d: usize, n_layers: usize, seqs: usize) -> Result<(), String> {
    if GPU.get().is_some() {
        return Ok(());
    }
    let device = cuda_core::Device::new(0).map_err(|e| format!("cuda device: {e}"))?;
    let ctx = device
        .primary_context()
        .map_err(|e| format!("primary ctx: {e}"))?;
    let stream = ctx.new_stream().map_err(|e| format!("stream: {e}"))?;
    let kern = CutileMlgru::from_stream(stream.clone());
    let n = t_len * d;
    let bn = seqs * n;
    if t_len == 0 || d == 0 || n_layers == 0 || seqs == 0 || d % W_LANE != 0 {
        return Err(format!(
            "bad mixer shape t_len={t_len} d={d} layers={n_layers} seqs={seqs}"
        ));
    }
    let mk_dev = |shape: &[usize]| -> Result<Arc<Tensor<f32>>, String> {
        Ok(Arc::new(
            api::zeros::<f32>(shape)
                .sync_on(&stream)
                .map_err(|e| format!("dev alloc: {e}"))?,
        ))
    };
    let mk_pin = |len: usize| -> Result<PinnedHostBuffer<f32>, String> {
        PinnedHostBuffer::<f32>::zeroed(&ctx, len).map_err(|e| format!("pinned: {e}"))
    };
    let mut slots = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        slots.push(LayerSlots {
            a_f: mk_dev(&[n])?,
            a_c: mk_dev(&[n])?,
            a_g: mk_dev(&[n])?,
            h: mk_dev(&[n, 1])?,
        });
    }
    let mut bslots = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        bslots.push(BatchSlots {
            a_f: mk_dev(&[bn])?,
            a_c: mk_dev(&[bn])?,
            a_g: mk_dev(&[bn])?,
            h: mk_dev(&[bn, 1])?,
        });
    }
    // the M1b class-2 input side: kernel handles from the SAME stream,
    // then the per-layer slots + shared scratch + pins (rows = the
    // batch's token rows, bm/dd the flat sizes)
    let rung4 = CutileRung4::from_stream(stream.clone());
    let tern = CutileTernary::from_stream(stream.clone());
    let rows = seqs * t_len;
    let bm = rows * d;
    let dd = d * d;
    let mk_dev_i8 = |shape: &[usize]| -> Result<Arc<Tensor<i8>>, String> {
        Ok(Arc::new(
            api::zeros::<i8>(shape)
                .sync_on(&stream)
                .map_err(|e| format!("dev alloc i8: {e}"))?,
        ))
    };
    let mut islots = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        islots.push(InputSlots {
            x_in: mk_dev(&[bm])?,
            n1: mk_dev(&[bm])?,
            nf: mk_dev(&[bm])?,
            nc: mk_dev(&[bm])?,
            ng: mk_dev(&[bm])?,
            no: mk_dev(&[bm])?,
            gains: mk_dev(&[5 * d])?,
            codes: mk_dev_i8(&[4 * dd])?,
        });
    }
    let a_out_buf = mk_dev(&[3 * bm])?;
    let o_acc_buf = mk_dev(&[bm])?;
    let dy2_buf = mk_dev(&[2 * bm])?;
    let d_no_buf = mk_dev(&[bm])?;
    let o_out_buf = mk_dev(&[2 * bm + dd])?;
    let da3_buf = mk_dev(&[3 * bm])?;
    let nfg_buf = mk_dev(&[3 * bm])?;
    let fcg_out_buf = mk_dev(&[6 * bm + 3 * dd])?;
    let d_n1_buf = mk_dev(&[bm])?;
    let attn_out_buf = mk_dev(&[2 * bm])?;
    // hoisted: `stream` moves into the struct literal, so every
    // closure that borrows it runs FIRST
    let op_buf = mk_dev(&[n, 1])?;
    let d_op_buf = mk_dev(&[n])?;
    let daf_buf = mk_dev(&[n, 1])?;
    let dac_buf = mk_dev(&[n, 1])?;
    let dag_buf = mk_dev(&[n, 1])?;
    let bop_buf = mk_dev(&[bn, 1])?;
    let bd_op_buf = mk_dev(&[bn])?;
    let bdaf_buf = mk_dev(&[bn, 1])?;
    let bdac_buf = mk_dev(&[bn, 1])?;
    let bdag_buf = mk_dev(&[bn, 1])?;
    let pin_a_f = mk_pin(n)?;
    let pin_a_c = mk_pin(n)?;
    let pin_a_g = mk_pin(n)?;
    let pin_d_op = mk_pin(n)?;
    let pin_op = mk_pin(n)?;
    let pin_d_a_f = mk_pin(n)?;
    let pin_d_a_c = mk_pin(n)?;
    let pin_d_a_g = mk_pin(n)?;
    let bpin_a_f = mk_pin(bn)?;
    let bpin_a_c = mk_pin(bn)?;
    let bpin_a_g = mk_pin(bn)?;
    let bpin_d_op = mk_pin(bn)?;
    let bpin_op = mk_pin(bn)?;
    let bpin_d_a_f = mk_pin(bn)?;
    let bpin_d_a_c = mk_pin(bn)?;
    let bpin_d_a_g = mk_pin(bn)?;
    let ipin_x = mk_pin(bm)?;
    let ipin_gains = mk_pin(5 * d)?;
    let ipin_codes =
        PinnedHostBuffer::<i8>::zeroed(&ctx, 4 * dd).map_err(|e| format!("pinned i8: {e}"))?;
    let ipin_a = mk_pin(3 * bm)?;
    let ipin_oacc = mk_pin(bm)?;
    let ipin_dy2 = mk_pin(2 * bm)?;
    let ipin_oout = mk_pin(2 * bm + dd)?;
    let ipin_da3 = mk_pin(3 * bm)?;
    let ipin_fcg = mk_pin(6 * bm + 3 * dd)?;
    let ipin_dn1 = mk_pin(bm)?;
    let ipin_attn = mk_pin(2 * bm)?;
    let mut gpu = MlgruGpu {
        stream,
        kern,
        t_len,
        d,
        seqs,
        slots,
        op: op_buf,
        d_op: d_op_buf,
        d_a_f: daf_buf,
        d_a_c: dac_buf,
        d_a_g: dag_buf,
        pin_a_f,
        pin_a_c,
        pin_a_g,
        pin_d_op,
        pin_op,
        pin_d_a_f,
        pin_d_a_c,
        pin_d_a_g,
        bslots,
        bop: bop_buf,
        bd_op: bd_op_buf,
        bd_a_f: bdaf_buf,
        bd_a_c: bdac_buf,
        bd_a_g: bdag_buf,
        bpin_a_f,
        bpin_a_c,
        bpin_a_g,
        bpin_d_op,
        bpin_op,
        bpin_d_a_f,
        bpin_d_a_c,
        bpin_d_a_g,
        rung4,
        tern,
        islots,
        a_out: a_out_buf,
        o_acc: o_acc_buf,
        dy2: dy2_buf,
        d_no: d_no_buf,
        o_out: o_out_buf,
        da3: da3_buf,
        nfg: nfg_buf,
        fcg_out: fcg_out_buf,
        d_n1: d_n1_buf,
        attn_out: attn_out_buf,
        ipin_x,
        ipin_gains,
        ipin_codes,
        ipin_a,
        ipin_oacc,
        ipin_dy2,
        ipin_oout,
        ipin_da3,
        ipin_fcg,
        ipin_dn1,
        ipin_attn,
    };
    // warmup: pay the JIT + validate every launch form at init (fail
    // closed). The zero-filled pins are the staged inputs (h_{-1}=0
    // semantics) — both the per-seq form (the eval path) and the
    // batched form (the training step).
    {
        let n = gpu.t_len * gpu.d;
        let bn = gpu.seqs * n;
        gpu.pin_a_f.as_mut_slice().fill(0.0);
        gpu.pin_a_c.as_mut_slice().fill(0.0);
        gpu.pin_a_g.as_mut_slice().fill(0.0);
        gpu.pin_d_op.as_mut_slice().fill(0.0);
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.slots[0].a_f.device_pointer().cu_deviceptr(),
                gpu.pin_a_f.as_ptr(),
                n,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup h2d: {e}"))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.slots[0].a_c.device_pointer().cu_deviceptr(),
                gpu.pin_a_c.as_ptr(),
                n,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup h2d c: {e}"))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.slots[0].a_g.device_pointer().cu_deviceptr(),
                gpu.pin_a_g.as_ptr(),
                n,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup h2d g: {e}"))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.d_op.device_pointer().cu_deviceptr(),
                gpu.pin_d_op.as_ptr(),
                n,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup h2d do: {e}"))?;
        unsafe {
            gpu.kern
                .forward_async_on(
                    &gpu.slots[0].a_f,
                    &gpu.slots[0].a_c,
                    &gpu.slots[0].a_g,
                    &gpu.slots[0].h,
                    &gpu.op,
                    gpu.t_len,
                    gpu.d,
                    1,
                    W_LANE,
                )
                .map_err(|e| format!("warmup fwd: {e:?}"))?;
            gpu.kern
                .backward_async_on(
                    &gpu.slots[0].a_f,
                    &gpu.slots[0].a_c,
                    &gpu.slots[0].a_g,
                    &gpu.slots[0].h,
                    &gpu.d_op,
                    &gpu.d_a_f,
                    &gpu.d_a_c,
                    &gpu.d_a_g,
                    gpu.t_len,
                    gpu.d,
                    1,
                    W_LANE,
                )
                .map_err(|e| format!("warmup bwd: {e:?}"))?;
        }
        gpu.stream
            .synchronize()
            .map_err(|e| format!("warmup sync: {e}"))?;
        // the batched form's warmup (the training step's own launch)
        gpu.bpin_a_f.as_mut_slice().fill(0.0);
        gpu.bpin_a_c.as_mut_slice().fill(0.0);
        gpu.bpin_a_g.as_mut_slice().fill(0.0);
        gpu.bpin_d_op.as_mut_slice().fill(0.0);
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.bslots[0].a_f.device_pointer().cu_deviceptr(),
                gpu.bpin_a_f.as_ptr(),
                bn,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup batched h2d: {e}"))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.bslots[0].a_c.device_pointer().cu_deviceptr(),
                gpu.bpin_a_c.as_ptr(),
                bn,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup batched h2d c: {e}"))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.bslots[0].a_g.device_pointer().cu_deviceptr(),
                gpu.bpin_a_g.as_ptr(),
                bn,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup batched h2d g: {e}"))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                gpu.bd_op.device_pointer().cu_deviceptr(),
                gpu.bpin_d_op.as_ptr(),
                bn,
                &gpu.stream,
            )
        }
        .map_err(|e| format!("warmup batched h2d do: {e}"))?;
        unsafe {
            gpu.kern
                .forward_async_on(
                    &gpu.bslots[0].a_f,
                    &gpu.bslots[0].a_c,
                    &gpu.bslots[0].a_g,
                    &gpu.bslots[0].h,
                    &gpu.bop,
                    gpu.t_len,
                    gpu.d,
                    gpu.seqs,
                    W_LANE,
                )
                .map_err(|e| format!("warmup batched fwd: {e:?}"))?;
            gpu.kern
                .backward_async_on(
                    &gpu.bslots[0].a_f,
                    &gpu.bslots[0].a_c,
                    &gpu.bslots[0].a_g,
                    &gpu.bslots[0].h,
                    &gpu.bd_op,
                    &gpu.bd_a_f,
                    &gpu.bd_a_c,
                    &gpu.bd_a_g,
                    gpu.t_len,
                    gpu.d,
                    gpu.seqs,
                    W_LANE,
                )
                .map_err(|e| format!("warmup batched bwd: {e:?}"))?;
        }
        gpu.stream
            .synchronize()
            .map_err(|e| format!("warmup batched sync: {e}"))?;
        // the input-side forms' warmup (the M1b class-2 launch set):
        // rmsnorm fwd/bwd at d, the wide accumulate/transpose at
        // (k=d, W_IN), the segmented STE at (k=d, W_IN, seq=t_len) —
        // the zero-filled pins stage it (every buffer was zeroed at
        // construction), one sync pays all five JIT instantiations,
        // fail closed. eps is a runtime scalar (any value instantiates
        // the same cubin — tinymlm's own 1e-6 here).
        {
            gpu.ipin_x.as_mut_slice().fill(0.0);
            gpu.ipin_gains.as_mut_slice().fill(0.0);
            gpu.ipin_codes.as_mut_slice().fill(0);
            let stream = gpu.stream.clone();
            let sl = &gpu.islots[0];
            h2d(&stream, &sl.x_in, &gpu.ipin_x).map_err(|e| format!("warmup input h2d: {e}"))?;
            h2d(&stream, &sl.gains, &gpu.ipin_gains)
                .map_err(|e| format!("warmup input h2d gains: {e}"))?;
            h2d_i8(&stream, &sl.codes, &gpu.ipin_codes)
                .map_err(|e| format!("warmup input h2d codes: {e}"))?;
            let rows = gpu.seqs * gpu.t_len;
            let d = gpu.d;
            let dd = d * d;
            let w0 = Arc::new(slot_view_f32(&sl.gains, 0, d));
            unsafe {
                gpu.rung4
                    .rmsnorm_forward_async_on(&sl.n1, &sl.x_in, &w0, rows, d, 1e-6)
            }
            .map_err(|e| format!("warmup input rmsnorm fwd: {e:?}"))?;
            let dxin = slot_view_f32(&gpu.attn_out, 0, rows * d);
            let adw = slot_view_f32(&gpu.attn_out, rows * d, rows * d);
            unsafe {
                gpu.rung4
                    .rmsnorm_backward_async_on(&dxin, &adw, &sl.x_in, &w0, &gpu.d_n1, rows, d, 1e-6)
            }
            .map_err(|e| format!("warmup input rmsnorm bwd: {e:?}"))?;
            let cf = Arc::new(slot_view_i8(&sl.codes, 0, dd));
            let a_f_view = slot_view_f32(&gpu.a_out, 0, rows * d);
            unsafe {
                gpu.tern
                    .accumulate_batched_wide_async_on(&a_f_view, &sl.nf, &cf, 0.0, rows, d, d, W_IN)
            }
            .map_err(|e| format!("warmup input accumulate: {e:?}"))?;
            let dxa = Arc::new(slot_view_f32(&gpu.dy2, 0, rows * d));
            let dnf = slot_view_f32(&gpu.nfg, 0, rows * d);
            unsafe {
                gpu.tern
                    .transpose_batched_wide_async_on(&dnf, &dxa, &cf, 0.0, rows, d, d, W_IN)
            }
            .map_err(|e| format!("warmup input transpose: {e:?}"))?;
            let ste_view = slot_view_f32(&gpu.o_out, 2 * rows * d, dd);
            unsafe {
                gpu.tern.ste_grad_segmented_wide_async_on(
                    &ste_view, &dxa, &sl.nf, rows, d, d, gpu.t_len, W_IN,
                )
            }
            .map_err(|e| format!("warmup input ste: {e:?}"))?;
            gpu.stream
                .synchronize()
                .map_err(|e| format!("warmup input sync: {e}"))?;
        }
    }
    let _ = GPU.set(Mutex::new(gpu));
    // the counter/window start at zero for the first timed arm (the
    // warmups above must not count toward the anti-vacuity total)
    BATCHED_LAUNCHES.store(0, Ordering::Relaxed);
    BATCHED_WINDOW_NANOS.store(0, Ordering::Relaxed);
    INPUT_LAUNCHES.store(0, Ordering::Relaxed);
    INPUT_WINDOW_NANOS.store(0, Ordering::Relaxed);
    Ok(())
}

/// Whether the GPU state is initialized (the det-gate's anti-vacuity
/// assert: arm C must see this TRUE before it proves anything).
pub fn is_ready() -> bool {
    GPU.get().is_some()
}

/// The batched GPU launches executed since init (the anti-vacuity
/// counter — fwd+bwd per layer per step on the batched path ONLY).
pub fn batched_launches() -> usize {
    BATCHED_LAUNCHES.load(Ordering::Relaxed)
}

/// The accumulated batched mixer-phase wall time in seconds (the
/// window measurement — staging + crossings + launch + the join, per
/// phase). The det-gate's decomposition print divides by steps.
pub fn batched_window_secs() -> f64 {
    BATCHED_WINDOW_NANOS.load(Ordering::Relaxed) as f64 * 1e-9
}

/// The input-side batched GPU launches executed since init (the
/// class-2 anti-vacuity counter — 22 per layer per step on the ON arm:
/// 9 forward + 13 backward).
pub fn input_launches() -> usize {
    INPUT_LAUNCHES.load(Ordering::Relaxed)
}

/// The accumulated input-side phase wall time in seconds (the class-2
/// window measurement — staging + crossings + launches + the join,
/// per phase). The det-gate's decomposition print divides by steps.
pub fn input_window_secs() -> f64 {
    INPUT_WINDOW_NANOS.load(Ordering::Relaxed) as f64 * 1e-9
}

fn h2d(
    stream: &Arc<Stream>,
    dev: &Arc<Tensor<f32>>,
    pin: &PinnedHostBuffer<f32>,
) -> Result<(), String> {
    unsafe {
        cuda_core::memcpy_htod_async::<f32>(
            dev.device_pointer().cu_deviceptr(),
            pin.as_ptr(),
            pin.len(),
            stream,
        )
    }
    .map_err(|e| format!("h2d: {e}"))
}

fn d2h(
    stream: &Arc<Stream>,
    dst: *mut f32,
    len: usize,
    dev: &Arc<Tensor<f32>>,
) -> Result<(), String> {
    unsafe {
        cuda_core::memcpy_dtoh_async::<f32>(dst, dev.device_pointer().cu_deviceptr(), len, stream)
    }
    .map_err(|e| format!("d2h: {e}"))
}

fn h2d_i8(
    stream: &Arc<Stream>,
    dev: &Arc<Tensor<i8>>,
    pin: &PinnedHostBuffer<i8>,
) -> Result<(), String> {
    unsafe {
        cuda_core::memcpy_htod_async::<i8>(
            dev.device_pointer().cu_deviceptr(),
            pin.as_ptr(),
            pin.len(),
            stream,
        )
    }
    .map_err(|e| format!("h2d i8: {e}"))
}

/// The mixer forward dispatcher (the `mlgru_forward` call site's
/// cfg(cutile) arm). GPU when ready + shape-matched, the bitexact
/// companion otherwise. In the GPU arm `h_out` stays ZERO (the state is
/// device-resident; the backward dispatcher reads its device twin —
/// nothing else consumes the host slot).
pub fn forward_mixer(
    layer: usize,
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h_out: &mut [f32],
    op_out: &mut [f32],
) {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => {
            mlgru_forward_bitexact(t_len, d, a_f, a_c, a_g, h_out, op_out);
            return;
        }
    };
    if gpu.t_len != t_len || gpu.d != d || layer >= gpu.slots.len() {
        mlgru_forward_bitexact(t_len, d, a_f, a_c, a_g, h_out, op_out);
        return;
    }
    // stage + enqueue: 3 H2D → fwd launch → op D2H → join
    gpu.pin_a_f.as_mut_slice().copy_from_slice(a_f);
    gpu.pin_a_c.as_mut_slice().copy_from_slice(a_c);
    gpu.pin_a_g.as_mut_slice().copy_from_slice(a_g);
    let stream = gpu.stream.clone();
    let slots = &gpu.slots[layer];
    h2d(&stream, &slots.a_f, &gpu.pin_a_f).expect("mlgru mixer h2d a_f");
    h2d(&stream, &slots.a_c, &gpu.pin_a_c).expect("mlgru mixer h2d a_c");
    h2d(&stream, &slots.a_g, &gpu.pin_a_g).expect("mlgru mixer h2d a_g");
    unsafe {
        gpu.kern
            .forward_async_on(
                &slots.a_f, &slots.a_c, &slots.a_g, &slots.h, &gpu.op, t_len, d, 1, W_LANE,
            )
            .expect("mlgru mixer fwd launch");
    }
    d2h(&stream, gpu.pin_op.as_mut_ptr(), gpu.pin_op.len(), &gpu.op).expect("mlgru mixer d2h op");
    stream.synchronize().expect("mlgru mixer join");
    op_out.copy_from_slice(gpu.pin_op.as_slice());
}

/// The mixer backward dispatcher (the `mlgru_backward` call site's
/// cfg(cutile) arm). GPU when ready + shape-matched, the bitexact
/// companion otherwise. `h` is the host cache slot — UNREAD in the GPU
/// arm (the device twin is the backward's own input).
#[allow(clippy::too_many_arguments)]
pub fn backward_mixer(
    layer: usize,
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
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => {
            mlgru_backward_bitexact(t_len, d, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g);
            return;
        }
    };
    if gpu.t_len != t_len || gpu.d != d || layer >= gpu.slots.len() {
        mlgru_backward_bitexact(t_len, d, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g);
        return;
    }
    // stage + enqueue: 1 H2D → bwd launch (reads the slots' device
    // a_*/h) → 3 D2H → join
    gpu.pin_d_op.as_mut_slice().copy_from_slice(d_op);
    let stream = gpu.stream.clone();
    let slots = &gpu.slots[layer];
    h2d(&stream, &gpu.d_op, &gpu.pin_d_op).expect("mlgru mixer h2d d_op");
    unsafe {
        gpu.kern
            .backward_async_on(
                &slots.a_f, &slots.a_c, &slots.a_g, &slots.h, &gpu.d_op, &gpu.d_a_f, &gpu.d_a_c,
                &gpu.d_a_g, t_len, d, 1, W_LANE,
            )
            .expect("mlgru mixer bwd launch");
    }
    d2h(
        &stream,
        gpu.pin_d_a_f.as_mut_ptr(),
        gpu.pin_d_a_f.len(),
        &gpu.d_a_f,
    )
    .expect("mlgru mixer d2h d_a_f");
    d2h(
        &stream,
        gpu.pin_d_a_c.as_mut_ptr(),
        gpu.pin_d_a_c.len(),
        &gpu.d_a_c,
    )
    .expect("mlgru mixer d2h d_a_c");
    d2h(
        &stream,
        gpu.pin_d_a_g.as_mut_ptr(),
        gpu.pin_d_a_g.len(),
        &gpu.d_a_g,
    )
    .expect("mlgru mixer d2h d_a_g");
    stream.synchronize().expect("mlgru mixer join");
    d_a_f.copy_from_slice(gpu.pin_d_a_f.as_slice());
    d_a_c.copy_from_slice(gpu.pin_d_a_c.as_slice());
    d_a_g.copy_from_slice(gpu.pin_d_a_g.as_slice());
}

/// The batched forward fallback: the CPU bitexact companions run
/// PER SEQUENCE on the flat buffers' seq-major slices (the M1a
/// dispatcher's own fallback form — `h_out` is WRITTEN here, the
/// backward fallback reads it).
fn batched_fwd_fallback(
    t_len: usize,
    d: usize,
    seqs: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h_out: &mut [f32],
    op_out: &mut [f32],
) {
    let m = t_len * d;
    for s in 0..seqs {
        mlgru_forward_bitexact(
            t_len,
            d,
            &a_f[s * m..(s + 1) * m],
            &a_c[s * m..(s + 1) * m],
            &a_g[s * m..(s + 1) * m],
            &mut h_out[s * m..(s + 1) * m],
            &mut op_out[s * m..(s + 1) * m],
        );
    }
}

/// The batched mixer forward (the M1b training step's per-layer
/// launch): the whole batch's `a_f/a_c/a_g` (flat, seq-major
/// `[seqs·t_len·d]`, seq s at `[s·n..(s+1)·n]`) in ONE launch.
/// GPU when ready + shape/batch-matched, the per-seq companions
/// otherwise. The M1a host-slot contract verbatim: in the GPU arm
/// `h_out` stays ZERO (the state is device-resident in the batched
/// slots; the batched backward reads its device twin); in the
/// fallback arm `h_out` is WRITTEN and the batched backward fallback
/// reads it — both phases consult the same liveness condition, so the
/// arms always agree.
pub fn forward_mixer_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h_out: &mut [f32],
    op_out: &mut [f32],
) {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => {
            batched_fwd_fallback(t_len, d, seqs, a_f, a_c, a_g, h_out, op_out);
            return;
        }
    };
    if gpu.t_len != t_len || gpu.d != d || gpu.seqs != seqs || layer >= gpu.bslots.len() {
        batched_fwd_fallback(t_len, d, seqs, a_f, a_c, a_g, h_out, op_out);
        return;
    }
    // stage + enqueue: 3 batched H2D → ONE fwd launch → op D2H → the
    // phase's single join (the pins are not reused until the next
    // layer's phase, which starts after this join)
    let t0 = Instant::now();
    gpu.bpin_a_f.as_mut_slice().copy_from_slice(a_f);
    gpu.bpin_a_c.as_mut_slice().copy_from_slice(a_c);
    gpu.bpin_a_g.as_mut_slice().copy_from_slice(a_g);
    let stream = gpu.stream.clone();
    let slots = &gpu.bslots[layer];
    h2d(&stream, &slots.a_f, &gpu.bpin_a_f).expect("mlgru mixer batched h2d a_f");
    h2d(&stream, &slots.a_c, &gpu.bpin_a_c).expect("mlgru mixer batched h2d a_c");
    h2d(&stream, &slots.a_g, &gpu.bpin_a_g).expect("mlgru mixer batched h2d a_g");
    unsafe {
        gpu.kern
            .forward_async_on(
                &slots.a_f, &slots.a_c, &slots.a_g, &slots.h, &gpu.bop, t_len, d, seqs, W_LANE,
            )
            .expect("mlgru mixer batched fwd launch");
    }
    d2h(
        &stream,
        gpu.bpin_op.as_mut_ptr(),
        gpu.bpin_op.len(),
        &gpu.bop,
    )
    .expect("mlgru mixer batched d2h op");
    stream.synchronize().expect("mlgru mixer batched join");
    op_out.copy_from_slice(gpu.bpin_op.as_slice());
    BATCHED_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    BATCHED_LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

/// The batched backward fallback (the twin of
/// [`batched_fwd_fallback`]): the companions read the fallback
/// forward's host `h` slices.
#[allow(clippy::too_many_arguments)]
fn batched_bwd_fallback(
    t_len: usize,
    d: usize,
    seqs: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h: &[f32],
    d_op: &[f32],
    d_a_f: &mut [f32],
    d_a_c: &mut [f32],
    d_a_g: &mut [f32],
) {
    let m = t_len * d;
    for s in 0..seqs {
        mlgru_backward_bitexact(
            t_len,
            d,
            &a_f[s * m..(s + 1) * m],
            &a_c[s * m..(s + 1) * m],
            &a_g[s * m..(s + 1) * m],
            &h[s * m..(s + 1) * m],
            &d_op[s * m..(s + 1) * m],
            &mut d_a_f[s * m..(s + 1) * m],
            &mut d_a_c[s * m..(s + 1) * m],
            &mut d_a_g[s * m..(s + 1) * m],
        );
    }
}

/// The batched mixer backward (the M1b training step's per-layer
/// launch): ONE launch over the whole batch, reading the forward's
/// DEVICE-RESIDENT batched slots (`h` is the host cache flat — UNREAD
/// in the GPU arm). Fallback contract as
/// [`forward_mixer_batched`].
#[allow(clippy::too_many_arguments)]
pub fn backward_mixer_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h: &[f32],
    d_op: &[f32],
    d_a_f: &mut [f32],
    d_a_c: &mut [f32],
    d_a_g: &mut [f32],
) {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => {
            batched_bwd_fallback(t_len, d, seqs, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g);
            return;
        }
    };
    if gpu.t_len != t_len || gpu.d != d || gpu.seqs != seqs || layer >= gpu.bslots.len() {
        batched_bwd_fallback(t_len, d, seqs, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g);
        return;
    }
    // stage + enqueue: 1 batched H2D → ONE bwd launch (reads the
    // bslots' device a_*/h) → 3 batched D2H → the phase's single join
    let t0 = Instant::now();
    gpu.bpin_d_op.as_mut_slice().copy_from_slice(d_op);
    let stream = gpu.stream.clone();
    let slots = &gpu.bslots[layer];
    h2d(&stream, &gpu.bd_op, &gpu.bpin_d_op).expect("mlgru mixer batched h2d d_op");
    unsafe {
        gpu.kern
            .backward_async_on(
                &slots.a_f,
                &slots.a_c,
                &slots.a_g,
                &slots.h,
                &gpu.bd_op,
                &gpu.bd_a_f,
                &gpu.bd_a_c,
                &gpu.bd_a_g,
                t_len,
                d,
                seqs,
                W_LANE,
            )
            .expect("mlgru mixer batched bwd launch");
    }
    d2h(
        &stream,
        gpu.bpin_d_a_f.as_mut_ptr(),
        gpu.bpin_d_a_f.len(),
        &gpu.bd_a_f,
    )
    .expect("mlgru mixer batched d2h d_a_f");
    d2h(
        &stream,
        gpu.bpin_d_a_c.as_mut_ptr(),
        gpu.bpin_d_a_c.len(),
        &gpu.bd_a_c,
    )
    .expect("mlgru mixer batched d2h d_a_c");
    d2h(
        &stream,
        gpu.bpin_d_a_g.as_mut_ptr(),
        gpu.bpin_d_a_g.len(),
        &gpu.bd_a_g,
    )
    .expect("mlgru mixer batched d2h d_a_g");
    stream.synchronize().expect("mlgru mixer batched join");
    d_a_f.copy_from_slice(gpu.bpin_d_a_f.as_slice());
    d_a_c.copy_from_slice(gpu.bpin_d_a_c.as_slice());
    d_a_g.copy_from_slice(gpu.bpin_d_a_g.as_slice());
    BATCHED_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    BATCHED_LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// The M1b class-2 input side (the mixer's input/output norm+BitLinear
// stages, batched across the whole batch): the LANDED zero-delta
// classes dispatched ONE launch per site per layer per step inside the
// batched path — the G11-gated rmsnorm family (bit-identical to the
// production CPU rmsnorm, no companion needed) and the G5–G7-gated
// ternary family (the exact-product argument: each output runs the CPU
// reference's own serial chain, order-preserving). The per-seq CPU
// loops remain the always-available fallback: every dispatcher returns
// `false` when the GPU state is absent or shape/lane-mismatched, and
// the caller ([`crate::tinymlm::TinyMLM::batch_loss_and_backward`])
// runs the verbatim loops — the arms always agree because every phase
// consults the SAME liveness condition ([`input_side_ready`]).
//
// BIT-INVISIBILITY, per site: the rmsnorm kernels are the CPU
// reference's own op sequences (G11); the wide accumulate/transpose are
// the j-/i-ascending serial chains (G5–G7); the SEGMENTED STE computes
// the harness's own two-level reduction tree (per-seq t-ascending sums
// folded s-ascending — the per-seq `loss_and_backward` + the caller's
// `grad_acc += grads_s` loop, exactly); the rmsnorm backward writes
// PER-ROW `d_w` (the caller folds rows per seq then across seqs — the
// same two-level tree); the bias adds, the residual adds and the
// `d_n1` assembly stay on host in the OFF arm's own per-element order.
// The gradient folds live in the caller (visible composition, the
// class-1 split); every fold is gated bit-equal by the fold test plus
// the det-gate's ON≡OFF bit-identity.
//
// The `async_on` contract (dashi #4, the whole-step L-B sweep's design
// note) holds by construction: single-stream FIFO order, struct-owned
// buffers, ONE join per phase before any pin is reused.
// ---------------------------------------------------------------------------

/// The input side's shared liveness condition (both arms always agree):
/// the GPU state live, the shapes/batch matching the init-validated
/// form, the layer in range, and the wide kernels' lane divisibility.
fn input_side_ready(gpu: &MlgruGpu, layer: usize, t_len: usize, d: usize, seqs: usize) -> bool {
    layer < gpu.islots.len()
        && gpu.t_len == t_len
        && gpu.d == d
        && gpu.seqs == seqs
        && d % W_IN == 0
}

/// The mixer's input-side forward (the M1b class-2 form): ONE rmsnorm
/// launch for `n1`, three gain-rmsnorm launches for `nf/nc/ng`, three
/// ternary accumulates for `a_f/a_c/a_g` — all over the whole batch
/// (`rows = seqs·t_len` token rows) — then ONE packed D2H and the
/// phase's single join; the bias adds run on host in the OFF arm's own
/// per-element order (`acc + b`). GPU when ready + matched, `false`
/// otherwise (the caller runs the per-seq CPU loops verbatim). In the
/// GPU arm the caller's `n1/nf/nc/ng` flats stay ZERO — the state is
/// device-resident in the layer's slots and the backward's own sites
/// read it; the host cache slots are never read (the M1a `h`-slot
/// contract). `a_f_out`/`a_c_out`/`a_g_out` are ALWAYS written (the
/// bias-added actives the mixer launch stages).
#[allow(clippy::too_many_arguments)]
pub fn forward_input_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    eps: f32,
    x_in: &[f32],
    w_attn_norm: &[f32],
    gain_f: &[f32],
    gain_c: &[f32],
    gain_g: &[f32],
    b_f: &[f32],
    b_c: &[f32],
    b_g: &[f32],
    codes_f: &[i8],
    scale_f: f32,
    codes_c: &[i8],
    scale_c: f32,
    codes_g: &[i8],
    scale_g: f32,
    a_f_out: &mut [f32],
    a_c_out: &mut [f32],
    a_g_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !input_side_ready(&gpu, layer, t_len, d, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let dd = d * d;
    // stage: x_in, the four gains, the three code sets (one packed
    // crossing each — the class-1 staging lesson)
    gpu.ipin_x.as_mut_slice().copy_from_slice(x_in);
    let g = gpu.ipin_gains.as_mut_slice();
    g[..d].copy_from_slice(w_attn_norm);
    g[d..2 * d].copy_from_slice(gain_f);
    g[2 * d..3 * d].copy_from_slice(gain_c);
    g[3 * d..4 * d].copy_from_slice(gain_g);
    let c = gpu.ipin_codes.as_mut_slice();
    c[..dd].copy_from_slice(codes_f);
    c[dd..2 * dd].copy_from_slice(codes_c);
    c[2 * dd..3 * dd].copy_from_slice(codes_g);
    let stream = gpu.stream.clone();
    let sl = &gpu.islots[layer];
    h2d(&stream, &sl.x_in, &gpu.ipin_x).expect("input-side h2d x_in");
    h2d(&stream, &sl.gains, &gpu.ipin_gains).expect("input-side h2d gains");
    h2d_i8(&stream, &sl.codes, &gpu.ipin_codes).expect("input-side h2d codes");
    // n1: ONE rmsnorm launch over the batch rows
    let w0 = Arc::new(slot_view_f32(&sl.gains, 0, d));
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase's single join
    // before any pin or slot is reused.
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&sl.n1, &sl.x_in, &w0, rows, d, eps)
    }
    .expect("input-side rmsnorm fwd n1");
    // nf/nc/ng: three gain-rmsnorm launches reading the device n1
    let wf = Arc::new(slot_view_f32(&sl.gains, d, d));
    let wc = Arc::new(slot_view_f32(&sl.gains, 2 * d, d));
    let wg = Arc::new(slot_view_f32(&sl.gains, 3 * d, d));
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&sl.nf, &sl.n1, &wf, rows, d, eps)
    }
    .expect("input-side rmsnorm fwd nf");
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&sl.nc, &sl.n1, &wc, rows, d, eps)
    }
    .expect("input-side rmsnorm fwd nc");
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&sl.ng, &sl.n1, &wg, rows, d, eps)
    }
    .expect("input-side rmsnorm fwd ng");
    // a_f/a_c/a_g: three ternary accumulates (the exact-product class)
    let cf = Arc::new(slot_view_i8(&sl.codes, 0, dd));
    let cc = Arc::new(slot_view_i8(&sl.codes, dd, dd));
    let cg = Arc::new(slot_view_i8(&sl.codes, 2 * dd, dd));
    let a_f_view = slot_view_f32(&gpu.a_out, 0, bm);
    let a_c_view = slot_view_f32(&gpu.a_out, bm, bm);
    let a_g_view = slot_view_f32(&gpu.a_out, 2 * bm, bm);
    unsafe {
        gpu.tern
            .accumulate_batched_wide_async_on(&a_f_view, &sl.nf, &cf, scale_f, rows, d, d, W_IN)
    }
    .expect("input-side accumulate a_f");
    unsafe {
        gpu.tern
            .accumulate_batched_wide_async_on(&a_c_view, &sl.nc, &cc, scale_c, rows, d, d, W_IN)
    }
    .expect("input-side accumulate a_c");
    unsafe {
        gpu.tern
            .accumulate_batched_wide_async_on(&a_g_view, &sl.ng, &cg, scale_g, rows, d, d, W_IN)
    }
    .expect("input-side accumulate a_g");
    // ONE packed D2H + the phase's single join
    d2h(
        &stream,
        gpu.ipin_a.as_mut_ptr(),
        gpu.ipin_a.len(),
        &gpu.a_out,
    )
    .expect("input-side d2h a");
    stream.synchronize().expect("input-side fwd join");
    // host: the bias adds — the OFF arm's own per-element order
    // (`acc + b`, row-major)
    let pa = gpu.ipin_a.as_slice();
    for r in 0..rows {
        let base = r * d;
        for e in 0..d {
            a_f_out[base + e] = pa[base + e] + b_f[e];
            a_c_out[base + e] = pa[bm + base + e] + b_c[e];
            a_g_out[base + e] = pa[2 * bm + base + e] + b_g[e];
        }
    }
    INPUT_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    INPUT_LAUNCHES.fetch_add(7, Ordering::Relaxed);
    true
}

/// The mixer's output-side forward (the M1b class-2 form): ONE
/// gain_o-rmsnorm launch reading the mixer's DEVICE-resident `op`
/// (`bop` — the same stream's FIFO order guarantees it postdates the
/// mixer forward launch and predates the next layer's), ONE w_o
/// ternary accumulate, then ONE D2H and the phase's join; the residual
/// add runs on host in the OFF arm's own per-element order
/// (`x_in + (o + b_o)`). Fallback contract as
/// [`forward_input_batched`]; in the GPU arm the caller's `no` flat
/// stays ZERO (the `h`-slot contract — the backward o-site STE reads
/// the device twin), `x_attn_out` is ALWAYS written. The gains/codes
/// slots' fourth sites (gain_o, codes_o) are staged here and persist
/// to the backward's o-site phase.
#[allow(clippy::too_many_arguments)]
pub fn forward_output_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    eps: f32,
    x_in_host: &[f32],
    gain_o: &[f32],
    b_o: &[f32],
    codes_o: &[i8],
    scale_o: f32,
    x_attn_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !input_side_ready(&gpu, layer, t_len, d, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let dd = d * d;
    // stage: the gain_o + codes_o slots (the pin re-uploads the
    // f/c/g bytes too — identical values, one crossing instead of two)
    let g = gpu.ipin_gains.as_mut_slice();
    g[4 * d..5 * d].copy_from_slice(gain_o);
    let c = gpu.ipin_codes.as_mut_slice();
    c[3 * dd..4 * dd].copy_from_slice(codes_o);
    let stream = gpu.stream.clone();
    let sl = &gpu.islots[layer];
    h2d(&stream, &sl.gains, &gpu.ipin_gains).expect("input-side h2d gains o");
    h2d_i8(&stream, &sl.codes, &gpu.ipin_codes).expect("input-side h2d codes o");
    // no: ONE rmsnorm launch reading the mixer's device op (bop)
    let op_view = Arc::new(slot_view_f32(&gpu.bop, 0, bm));
    let wo = Arc::new(slot_view_f32(&sl.gains, 4 * d, d));
    // SAFETY: whole-step dependency analysis (dashi #4): the mixer's
    // forward joined before this phase, FIFO same-stream order,
    // struct-owned buffers, the phase's single join.
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&sl.no, &op_view, &wo, rows, d, eps)
    }
    .expect("input-side rmsnorm fwd no");
    // o_acc: ONE ternary accumulate
    let co = Arc::new(slot_view_i8(&sl.codes, 3 * dd, dd));
    unsafe {
        gpu.tern
            .accumulate_batched_wide_async_on(&gpu.o_acc, &sl.no, &co, scale_o, rows, d, d, W_IN)
    }
    .expect("input-side accumulate o");
    // ONE D2H + the phase's single join
    d2h(
        &stream,
        gpu.ipin_oacc.as_mut_ptr(),
        gpu.ipin_oacc.len(),
        &gpu.o_acc,
    )
    .expect("input-side d2h o");
    stream.synchronize().expect("input-side out fwd join");
    // host: the residual add — the OFF arm's own per-element order
    let po = gpu.ipin_oacc.as_slice();
    for r in 0..rows {
        let base = r * d;
        for e in 0..d {
            x_attn_out[base + e] = x_in_host[base + e] + (po[base + e] + b_o[e]);
        }
    }
    INPUT_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    INPUT_LAUNCHES.fetch_add(2, Ordering::Relaxed);
    true
}
/// The mixer's output-side backward (the M1b class-2 form): ONE o
/// transpose (the input adjoint `d_no`), ONE segmented STE (the `w_o`
/// weight gradient — the harness's own two-level reduction tree), ONE
/// gain_o rmsnorm backward (`d_op` rows + per-row `d_w`), staged from
/// ONE packed H2D (`d_x_attn` + `op`) and drained by ONE packed D2H +
/// the join. The gains/codes read the slots the forward phases staged
/// (the same step — the optimizer updates after the step returns).
/// `d_op_out` is ALWAYS written (the mixer backward stages it);
/// `gain_o_dw_out`/`o_ste_out` carry the raw pieces the caller folds
/// (the OFF arm's own trees — see the caller). Fallback contract as
/// [`forward_input_batched`].
#[allow(clippy::too_many_arguments)]
pub fn backward_output_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    eps: f32,
    d_x_attn: &[f32],
    op_host: &[f32],
    scale_o: f32,
    d_op_out: &mut [f32],
    gain_o_dw_out: &mut [f32],
    o_ste_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !input_side_ready(&gpu, layer, t_len, d, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let dd = d * d;
    // stage: d_x_attn + op in ONE packed H2D (both [bm])
    let pd = gpu.ipin_dy2.as_mut_slice();
    pd[..bm].copy_from_slice(d_x_attn);
    pd[bm..2 * bm].copy_from_slice(op_host);
    let stream = gpu.stream.clone();
    let sl = &gpu.islots[layer];
    h2d(&stream, &gpu.dy2, &gpu.ipin_dy2).expect("input-side h2d dy2");
    let dxa = Arc::new(slot_view_f32(&gpu.dy2, 0, bm));
    let op_l = Arc::new(slot_view_f32(&gpu.dy2, bm, bm));
    let co = Arc::new(slot_view_i8(&sl.codes, 3 * dd, dd));
    let wo = Arc::new(slot_view_f32(&sl.gains, 4 * d, d));
    // d_no: ONE transpose launch (the exact-product class, i-ascending)
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase's single
    // join before any pin is reused.
    unsafe {
        gpu.tern
            .transpose_batched_wide_async_on(&gpu.d_no, &dxa, &co, scale_o, rows, d, d, W_IN)
    }
    .expect("input-side transpose o");
    // the w_o STE: the SEGMENTED kernel (per-seq t-ascending sums
    // folded s-ascending — the OFF arm's own slab+harness tree)
    let ste_view = slot_view_f32(&gpu.o_out, 2 * bm, dd);
    unsafe {
        gpu.tern
            .ste_grad_segmented_wide_async_on(&ste_view, &dxa, &sl.no, rows, d, d, t_len, W_IN)
    }
    .expect("input-side ste o");
    // the gain_o rmsnorm backward: d_op rows + per-row d_w
    let d_op_view = slot_view_f32(&gpu.o_out, 0, bm);
    let gdw_view = slot_view_f32(&gpu.o_out, bm, bm);
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&d_op_view, &gdw_view, &op_l, &wo, &gpu.d_no, rows, d, eps)
    }
    .expect("input-side rmsnorm bwd gain_o");
    // ONE packed D2H + the phase's single join
    d2h(
        &stream,
        gpu.ipin_oout.as_mut_ptr(),
        gpu.ipin_oout.len(),
        &gpu.o_out,
    )
    .expect("input-side d2h oout");
    stream.synchronize().expect("input-side o bwd join");
    let po = gpu.ipin_oout.as_slice();
    d_op_out.copy_from_slice(&po[..bm]);
    gain_o_dw_out.copy_from_slice(&po[bm..2 * bm]);
    o_ste_out.copy_from_slice(&po[2 * bm..2 * bm + dd]);
    INPUT_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    INPUT_LAUNCHES.fetch_add(3, Ordering::Relaxed);
    true
}

/// The mixer's input-side backward (the M1b class-2 form): the f/c/g
/// transposes, STEs and gain rmsnorm backwards (9 launches) staged
/// from ONE packed H2D (`d_a_f/c/g`) and drained by ONE packed D2H +
/// the join; then the host `d_n1` assembly (the OFF arm's own
/// `(d_f + d_c) + d_g` order), ONE attn_norm rmsnorm backward, ONE
/// packed D2H + the join. `d_x_in_out` (the layer-input adjoint the
/// caller adds into the residual) and `attn_norm_dw_out` are ALWAYS
/// written; the gain `d_w` rows and STE totals are the raw pieces the
/// caller folds. Fallback contract as [`forward_input_batched`].
#[allow(clippy::too_many_arguments)]
pub fn backward_input_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    eps: f32,
    d_a_f: &[f32],
    d_a_c: &[f32],
    d_a_g: &[f32],
    scale_f: f32,
    scale_c: f32,
    scale_g: f32,
    gain_f_dw_out: &mut [f32],
    gain_c_dw_out: &mut [f32],
    gain_g_dw_out: &mut [f32],
    ste_f_out: &mut [f32],
    ste_c_out: &mut [f32],
    ste_g_out: &mut [f32],
    d_x_in_out: &mut [f32],
    attn_norm_dw_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !input_side_ready(&gpu, layer, t_len, d, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let dd = d * d;
    // stage: d_a_f/c/g in ONE packed H2D
    let pd = gpu.ipin_da3.as_mut_slice();
    pd[..bm].copy_from_slice(d_a_f);
    pd[bm..2 * bm].copy_from_slice(d_a_c);
    pd[2 * bm..3 * bm].copy_from_slice(d_a_g);
    let stream = gpu.stream.clone();
    let sl = &gpu.islots[layer];
    h2d(&stream, &gpu.da3, &gpu.ipin_da3).expect("input-side h2d da3");
    let daf = Arc::new(slot_view_f32(&gpu.da3, 0, bm));
    let dac = Arc::new(slot_view_f32(&gpu.da3, bm, bm));
    let dag = Arc::new(slot_view_f32(&gpu.da3, 2 * bm, bm));
    let cf = Arc::new(slot_view_i8(&sl.codes, 0, dd));
    let cc = Arc::new(slot_view_i8(&sl.codes, dd, dd));
    let cg = Arc::new(slot_view_i8(&sl.codes, 2 * dd, dd));
    // the f/c/g transposes → the nfg slots
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase joins before
    // any pin is reused.
    let dnf = slot_view_f32(&gpu.nfg, 0, bm);
    let dnc = slot_view_f32(&gpu.nfg, bm, bm);
    let dng = slot_view_f32(&gpu.nfg, 2 * bm, bm);
    unsafe {
        gpu.tern
            .transpose_batched_wide_async_on(&dnf, &daf, &cf, scale_f, rows, d, d, W_IN)
    }
    .expect("input-side transpose f");
    unsafe {
        gpu.tern
            .transpose_batched_wide_async_on(&dnc, &dac, &cc, scale_c, rows, d, d, W_IN)
    }
    .expect("input-side transpose c");
    unsafe {
        gpu.tern
            .transpose_batched_wide_async_on(&dng, &dag, &cg, scale_g, rows, d, d, W_IN)
    }
    .expect("input-side transpose g");
    // the f/c/g STEs → the fcg_out tail slots (x = the device-resident
    // nf/nc/ng the forward staged — the SEGMENTED two-level tree)
    let stef = slot_view_f32(&gpu.fcg_out, 6 * bm, dd);
    let stec = slot_view_f32(&gpu.fcg_out, 6 * bm + dd, dd);
    let steg = slot_view_f32(&gpu.fcg_out, 6 * bm + 2 * dd, dd);
    unsafe {
        gpu.tern
            .ste_grad_segmented_wide_async_on(&stef, &daf, &sl.nf, rows, d, d, t_len, W_IN)
    }
    .expect("input-side ste f");
    unsafe {
        gpu.tern
            .ste_grad_segmented_wide_async_on(&stec, &dac, &sl.nc, rows, d, d, t_len, W_IN)
    }
    .expect("input-side ste c");
    unsafe {
        gpu.tern
            .ste_grad_segmented_wide_async_on(&steg, &dag, &sl.ng, rows, d, d, t_len, W_IN)
    }
    .expect("input-side ste g");
    // the gain_f/c/g rmsnorm backwards: d_x rows + per-row d_w
    let wf = Arc::new(slot_view_f32(&sl.gains, d, d));
    let wc = Arc::new(slot_view_f32(&sl.gains, 2 * d, d));
    let wg = Arc::new(slot_view_f32(&sl.gains, 3 * d, d));
    let dnf_arc = Arc::new(slot_view_f32(&gpu.nfg, 0, bm));
    let dnc_arc = Arc::new(slot_view_f32(&gpu.nfg, bm, bm));
    let dng_arc = Arc::new(slot_view_f32(&gpu.nfg, 2 * bm, bm));
    let dfx = slot_view_f32(&gpu.fcg_out, 0, bm);
    let dcx = slot_view_f32(&gpu.fcg_out, bm, bm);
    let dgx = slot_view_f32(&gpu.fcg_out, 2 * bm, bm);
    let gdwf = slot_view_f32(&gpu.fcg_out, 3 * bm, bm);
    let gdwc = slot_view_f32(&gpu.fcg_out, 4 * bm, bm);
    let gdwg = slot_view_f32(&gpu.fcg_out, 5 * bm, bm);
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&dfx, &gdwf, &sl.n1, &wf, &dnf_arc, rows, d, eps)
    }
    .expect("input-side rmsnorm bwd gain_f");
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&dcx, &gdwc, &sl.n1, &wc, &dnc_arc, rows, d, eps)
    }
    .expect("input-side rmsnorm bwd gain_c");
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&dgx, &gdwg, &sl.n1, &wg, &dng_arc, rows, d, eps)
    }
    .expect("input-side rmsnorm bwd gain_g");
    // ONE packed D2H + the join
    d2h(
        &stream,
        gpu.ipin_fcg.as_mut_ptr(),
        gpu.ipin_fcg.len(),
        &gpu.fcg_out,
    )
    .expect("input-side d2h fcg");
    stream.synchronize().expect("input-side fcg join");
    // host: the d_n1 assembly — the OFF arm's own elementwise order
    // (`(d_f + d_c) + d_g`). The fcg pin reads and the dn1 pin write
    // alias the same guard, so the reads go through a raw pointer.
    // SAFETY: the phase's join completed — the pins are host-owned and
    // not aliased by any in-flight transfer (single-threaded by
    // contract, the whole-step L-B sweep's discipline).
    let pf_ptr = gpu.ipin_fcg.as_ptr();
    let pf_len = gpu.ipin_fcg.len();
    let pn = gpu.ipin_dn1.as_mut_slice();
    let pf = unsafe { std::slice::from_raw_parts(pf_ptr, pf_len) };
    for r in 0..bm {
        pn[r] = (pf[r] + pf[bm + r]) + pf[2 * bm + r];
    }
    // the attn_norm rmsnorm backward: ONE launch (x = the
    // device-resident x_in the forward staged)
    h2d(&stream, &gpu.d_n1, &gpu.ipin_dn1).expect("input-side h2d dn1");
    let sl = &gpu.islots[layer];
    let w0 = Arc::new(slot_view_f32(&sl.gains, 0, d));
    let dxin = slot_view_f32(&gpu.attn_out, 0, bm);
    let adw = slot_view_f32(&gpu.attn_out, bm, bm);
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&dxin, &adw, &sl.x_in, &w0, &gpu.d_n1, rows, d, eps)
    }
    .expect("input-side rmsnorm bwd attn_norm");
    d2h(
        &stream,
        gpu.ipin_attn.as_mut_ptr(),
        gpu.ipin_attn.len(),
        &gpu.attn_out,
    )
    .expect("input-side d2h attn");
    stream.synchronize().expect("input-side attn join");
    // the copy-outs (fresh pin borrows — the joins completed)
    let pa = gpu.ipin_attn.as_slice();
    let pf = gpu.ipin_fcg.as_slice();
    gain_f_dw_out.copy_from_slice(&pf[3 * bm..4 * bm]);
    gain_c_dw_out.copy_from_slice(&pf[4 * bm..5 * bm]);
    gain_g_dw_out.copy_from_slice(&pf[5 * bm..6 * bm]);
    ste_f_out.copy_from_slice(&pf[6 * bm..6 * bm + dd]);
    ste_c_out.copy_from_slice(&pf[6 * bm + dd..6 * bm + 2 * dd]);
    ste_g_out.copy_from_slice(&pf[6 * bm + 2 * dd..6 * bm + 3 * dd]);
    d_x_in_out.copy_from_slice(&pa[..bm]);
    attn_norm_dw_out.copy_from_slice(&pa[bm..2 * bm]);
    INPUT_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    INPUT_LAUNCHES.fetch_add(10, Ordering::Relaxed);
    true
}

/// The TinyMLM batched step (dashi #4 M1b, behind `cutile`): the whole
/// batch's forward + backward with the mixer dispatched ONCE per layer
/// per step — see [`crate::tinymlm::TinyMLM::batch_loss_and_backward`]
/// for the composition and its bit-invisibility contract. Returns
/// `(loss_sum, grads)`: the loss summed sequences ascending, the
/// gradients folded in the OFF arm's own per-seq order.
pub fn batch_step(
    model: &crate::tinymlm::TinyMLM,
    seqs_tokens: &[Vec<u32>],
    d_loss: f32,
) -> (f32, Vec<f32>) {
    model.batch_loss_and_backward(seqs_tokens, d_loss)
}
