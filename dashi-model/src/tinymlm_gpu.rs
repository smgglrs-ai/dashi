//! The TinyMLM mixer's GPU offload state (dashi #4, the TinyMLM bridge's
//! M1a spike, behind `cutile`): the MLGRU recurrence fwd/bwd dispatched
//! to the G20-gated t-scan kernels when a GPU state is initialized, with
//! the CPU bitexact companions as the always-available fallback — the
//! attn_fwd rule (under `cutile` BOTH arms are the bitexact class, so
//! ON≡OFF holds bit-for-bit; f32/feature-off builds keep libm verbatim
//! and the standing records replay unchanged; a cutile tinymlm run is a
//! NEW experiment identity by declaration).
//!
//! # The M1a wiring shape (the spike's honest constraint)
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
//! The batched single-launch bridge (seqs>1) is M1b's restructure —
//! this spike measures the per-seq form's real cost (the probe's
//! BENCH-c arm + nsys) so that round designs against ground truth, not
//! projections. Single-threaded by contract (the training loop); the
//! `Mutex` is borrow plumbing only, never contention.

use std::sync::{Arc, Mutex, OnceLock};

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

pub struct MlgruGpu {
    stream: Arc<Stream>,
    kern: CutileMlgru,
    t_len: usize,
    d: usize,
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
}

static GPU: OnceLock<Mutex<MlgruGpu>> = OnceLock::new();

/// Initialize the mixer's GPU state (idempotent). Pays the cutile JIT
/// for the (W=8, t_len, d) instantiation with a warmup launch so timed
/// arms see the steady state (the det-gate's warmup discipline). Fails
/// closed on any CUDA error — the caller decides whether that is fatal
/// (the det-gate: yes) or a fall-back-to-CPU condition.
pub fn init(t_len: usize, d: usize, n_layers: usize) -> Result<(), String> {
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
    if t_len == 0 || d == 0 || n_layers == 0 || d % W_LANE != 0 {
        return Err(format!(
            "bad mixer shape t_len={t_len} d={d} layers={n_layers}"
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
    // hoisted: `stream` moves into the struct literal, so every
    // closure that borrows it runs FIRST
    let op_buf = mk_dev(&[n, 1])?;
    let d_op_buf = mk_dev(&[n])?;
    let daf_buf = mk_dev(&[n, 1])?;
    let dac_buf = mk_dev(&[n, 1])?;
    let dag_buf = mk_dev(&[n, 1])?;
    let pin_a_f = mk_pin(n)?;
    let pin_a_c = mk_pin(n)?;
    let pin_a_g = mk_pin(n)?;
    let pin_d_op = mk_pin(n)?;
    let pin_op = mk_pin(n)?;
    let pin_d_a_f = mk_pin(n)?;
    let pin_d_a_c = mk_pin(n)?;
    let pin_d_a_g = mk_pin(n)?;
    let mut gpu = MlgruGpu {
        stream,
        kern,
        t_len,
        d,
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
    };
    // warmup: pay the JIT + validate the launch at init (fail closed).
    // The zero-filled pins are the staged inputs (h_{-1}=0 semantics).
    {
        let n = gpu.t_len * gpu.d;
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
    }
    let _ = GPU.set(Mutex::new(gpu));
    Ok(())
}

/// Whether the GPU state is initialized (the det-gate's anti-vacuity
/// assert: arm C must see this TRUE before it proves anything).
pub fn is_ready() -> bool {
    GPU.get().is_some()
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
