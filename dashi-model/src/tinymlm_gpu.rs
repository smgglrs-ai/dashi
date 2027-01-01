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

/// The wiring's lane width (d=128 → 16 programs/seq; the probe gates
/// W ∈ {8,16,32} — this is the launched form's own pin).
const W_LANE: usize = 8;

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
    }
    let _ = GPU.set(Mutex::new(gpu));
    // the counter/window start at zero for the first timed arm (the
    // warmups above must not count toward the anti-vacuity total)
    BATCHED_LAUNCHES.store(0, Ordering::Relaxed);
    BATCHED_WINDOW_NANOS.store(0, Ordering::Relaxed);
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
