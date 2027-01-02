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
/// seq-major at `[seqs·n]` (the kernel's own flat layout). The M1c
/// packing: `a_f/a_c/a_g` live in ONE packed `[3·seqs·n]` flat (ONE
/// packed crossing per phase — the input phase's bias adds compose
/// straight into the pin), and `op` is PER-LAYER persistent (a shared
/// scratch would clobber it per forward layer; the output side's
/// forward AND backward phases read their own layer's op
/// device-resident — the host cache flat is the fallback path's own
/// input, never read in the GPU arm).
struct BatchSlots {
    a3: Arc<Tensor<f32>>,
    /// Rank-2 `[seqs·n, 1]` — the batched scatter-target form.
    h: Arc<Tensor<f32>>,
    /// The mixer's output, persisting fwd→bwd within the step.
    op: Arc<Tensor<f32>>,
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

/// The M1b stretch's FFN state (the identity-neutral sites around the
/// glu seam): the forward's device-resident intermediates the
/// backward re-read (the STE x-operands `ngate/nup/nd`, the
/// rmsnorm-backward x-operands `x_attn/n2/p`), the FFN's gains
/// (`ffn_norm`, `gain_gate`, `gain_up` at `[3·d]` then `gain_down` at
/// `[3·d..3·d+f]`) and the three code sets (`[3·d·f]` i8 row-major) —
/// plus, since the identity-swap round, the PER-LAYER packed `gu`
/// `[2·btf]` (gt at 0, up at btf — the glu kernel's own layout;
/// persists fwd→bwd as the glu backward's operand, the op-slot
/// lesson: a shared scratch would clobber it per forward layer). The
/// silu-glu site runs the GPU glu kernel (the bitexact class — the
/// identity-swap round); `p` is written device-side by the glu
/// forward and read by the post-glu rmsnorm + the gain_down backward.
struct FfnSlots {
    x_attn: Arc<Tensor<f32>>,
    n2: Arc<Tensor<f32>>,
    ngate: Arc<Tensor<f32>>,
    nup: Arc<Tensor<f32>>,
    p: Arc<Tensor<f32>>,
    nd: Arc<Tensor<f32>>,
    gu: Arc<Tensor<f32>>,
    gains: Arc<Tensor<f32>>,
    codes: Arc<Tensor<i8>>,
}

pub struct MlgruGpu {
    stream: Arc<Stream>,
    kern: CutileMlgru,
    t_len: usize,
    d: usize,
    /// The FFN width (the stretch's own shape pin).
    d_ff: usize,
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
    // the M1b batched state (per-layer slots + pins). The M1c packing
    // killed the shared bop/bd_op/bd_a_* scratch and their pins: `op`
    // is per-layer persistent in the slots, `d_op` hands off
    // device-resident from the output-bwd phase's packed output, and
    // `d_a_*` land in the packed rank-2 `bd_a3` regions directly.
    bslots: Vec<BatchSlots>,
    bd_a3: Arc<Tensor<f32>>,
    bpin_a3: PinnedHostBuffer<f32>,
    bpin_da3: PinnedHostBuffer<f32>,
    bpin_d_op: PinnedHostBuffer<f32>,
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
    ipin_fcg: PinnedHostBuffer<f32>,
    ipin_dn1: PinnedHostBuffer<f32>,
    ipin_attn: PinnedHostBuffer<f32>,
    // the M1b stretch (the FFN sites): per-layer slots + the phases'
    // scratch; since the identity-swap round the glu site is
    // GPU-resident end-to-end — `ffn_dp` carries the down-site
    // backward's d_p rows DEVICE-SIDE into the glu backward (the
    // D2H/H2D around the CPU seam died with it), and `ffn_dgu` is
    // written device-side by the glu backward (the gate/up phase's
    // packed H2D died). The `gu_out` scratch + its pin died with the
    // per-layer `gu` slots.
    fslots: Vec<FfnSlots>,
    down_out: Arc<Tensor<f32>>,
    ffn_dy: Arc<Tensor<f32>>,
    ffn_dp: Arc<Tensor<f32>>,
    ffn_dn_out: Arc<Tensor<f32>>,
    ffn_dgu: Arc<Tensor<f32>>,
    ffn_gateup_out: Arc<Tensor<f32>>,
    ffn_dn2: Arc<Tensor<f32>>,
    ffn_sub_out: Arc<Tensor<f32>>,
    fpin_x: PinnedHostBuffer<f32>,
    fpin_gains: PinnedHostBuffer<f32>,
    fpin_codes: PinnedHostBuffer<i8>,
    fpin_down: PinnedHostBuffer<f32>,
    fpin_dy: PinnedHostBuffer<f32>,
    fpin_dnout: PinnedHostBuffer<f32>,
    fpin_gateup: PinnedHostBuffer<f32>,
    fpin_dn2: PinnedHostBuffer<f32>,
    fpin_sub: PinnedHostBuffer<f32>,
    // the head (the M1c phase pair + the identity-swap round's CE
    // extension: the final RMSNorm + the lm_head GEMV, PLUS the CE
    // forward as its own phase and the CE backward's stats+apply pair
    // inside the head backward — d_logits written DEVICE-SIDE INTO
    // head_logits, the ternary offload's overwrite contract): the
    // forward's device-resident state (x_final/normed_f persist to
    // the backward's own sites; logits device-resident between the
    // GEMV launch and the D2H the target gather + the eval fold
    // read) + the backward's packed output (d_resid rows ‖ the
    // final-norm per-row gain grads ‖ the lm_head d_w, ONE packed
    // D2H) + the CE site's own buffers (targets/losses/delta/stats)
    vocab: usize,
    head_x_final: Arc<Tensor<f32>>,
    head_normed_f: Arc<Tensor<f32>>,
    head_w_lm: Arc<Tensor<f32>>,
    head_logits: Arc<Tensor<f32>>,
    head_bwd_out: Arc<Tensor<f32>>,
    // the CE site's device state (the identity-swap round): the
    // per-row target logits + losses (fwd) and the one-hot delta +
    // the per-row m/s stash (bwd — the stats+apply split); d_logits
    // reuses head_logits (the ternary offload's own overwrite
    // contract: the fwd's host consumption precedes the bwd, FIFO)
    ce_target_dev: Arc<Tensor<f32>>,
    ce_loss_dev: Arc<Tensor<f32>>,
    ce_delta_dev: Arc<Tensor<f32>>,
    ce_stats_dev: Arc<Tensor<f32>>,
    hpin_x: PinnedHostBuffer<f32>,
    hpin_wlm: PinnedHostBuffer<f32>,
    hpin_dlogits: PinnedHostBuffer<f32>,
    hpin_out: PinnedHostBuffer<f32>,
    ce_target_pin: PinnedHostBuffer<f32>,
    ce_loss_pin: PinnedHostBuffer<f32>,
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

/// The FFN stretch's batched-launch counter (the anti-vacuity
/// tripwire): 19 per layer per step since the identity-swap round —
/// 8 in the forward (the pre-glu n2/gate/up rmsnorms + accumulates +
/// ONE glu forward, the post-glu nd rmsnorm + down accumulate), 11 in
/// the backward (the down transpose/STE/rmsnorm-bwd + ONE glu
/// backward, the gate/up transposes/STEs/rmsnorm-bwds, the ffn_norm
/// rmsnorm-bwd). The glu site is GPU-resident (the bitexact class).
/// Reset at init (after the warmup pays the JIT).
static FFN_LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// The accumulated FFN-phase wall time in nanoseconds (the stretch's
/// window: staging + crossings + launches + the joins, per phase — the
/// CPU silu-glu seam between the phases is NOT in this window).
static FFN_WINDOW_NANOS: AtomicU64 = AtomicU64::new(0);

/// The head's batched-launch counter (the anti-vacuity tripwire): 8
/// per step since the identity-swap round — 3 in the forward (the
/// final-norm rmsnorm + the lm_head GEMV + the CE forward over the
/// whole batch's token rows), 5 in the backward (the CE stats+apply
/// pair + the lm_head d_x, the lm_head d_w, the final-norm rmsnorm
/// backward). The CE site is GPU-resident (the bitexact class); the
/// EVAL path's head phase stays 2 launches (its fold is the
/// harness's own). Reset at init (after the warmup pays the JIT).
static HEAD_LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// The accumulated head-phase wall time in nanoseconds (the M1c window:
/// staging + crossings + launches + the joins, per phase pair — the CPU
/// softmax-CE site between them is NOT in this window).
static HEAD_WINDOW_NANOS: AtomicU64 = AtomicU64::new(0);

/// Initialize the mixer's GPU state (idempotent). Pays the cutile JIT
/// for EVERY launched form — the per-seq (seqs=1, the eval path) and
/// the batched (seqs, the training step) mixer forms, plus the
/// input-side and FFN kernel families (rmsnorm fwd/bwd at d AND f, the
/// wide accumulate/transpose/STE at k=d AND k=f, the segmented STE at
/// seq=t_len) — with warmup launches so timed arms see the steady
/// state (the det-gate's warmup discipline). Fails closed on any CUDA
/// error — the caller decides whether that is fatal (the det-gate:
/// yes) or a fall-back-to-CPU condition.
pub fn init(
    t_len: usize,
    d: usize,
    d_ff: usize,
    n_layers: usize,
    seqs: usize,
    vocab: usize,
) -> Result<(), String> {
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
    if t_len == 0
        || d == 0
        || d_ff == 0
        || n_layers == 0
        || seqs == 0
        || vocab == 0
        || d % W_LANE != 0
        || d % W_IN != 0
        || d_ff % W_IN != 0
    {
        return Err(format!(
            "bad mixer shape t_len={t_len} d={d} d_ff={d_ff} layers={n_layers} seqs={seqs} vocab={vocab}"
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
            a3: mk_dev(&[3 * bn])?,
            h: mk_dev(&[bn, 1])?,
            op: mk_dev(&[bn, 1])?,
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
    let bd_a3_buf = mk_dev(&[3 * bn])?;
    let nfg_buf = mk_dev(&[3 * bm])?;
    let fcg_out_buf = mk_dev(&[6 * bm + 3 * dd])?;
    let d_n1_buf = mk_dev(&[bm])?;
    let attn_out_buf = mk_dev(&[2 * bm])?;
    // the M1b stretch (the FFN identity-neutral sites): rows/btf/df
    // the FFN's own flats
    let btf = rows * d_ff;
    let df = d * d_ff;
    let mut fslots = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        fslots.push(FfnSlots {
            x_attn: mk_dev(&[bm])?,
            n2: mk_dev(&[bm])?,
            ngate: mk_dev(&[bm])?,
            nup: mk_dev(&[bm])?,
            p: mk_dev(&[btf])?,
            nd: mk_dev(&[btf])?,
            gu: mk_dev(&[2 * btf])?,
            gains: mk_dev(&[3 * d + d_ff])?,
            codes: mk_dev_i8(&[3 * df])?,
        });
    }
    // the identity-swap round: gu is PER-LAYER (the glu backward's
    // operand — the shared gu_out scratch died with the CPU seam),
    // ffn_dn_out loses its d_p region (device-resident into the glu
    // backward via the NEW ffn_dp scratch), and ffn_dgu is written
    // DEVICE-SIDE by the glu backward (the gate/up phase's H2D died)
    let down_out_buf = mk_dev(&[bm])?;
    let ffn_dy_buf = mk_dev(&[bm])?;
    let ffn_dp_buf = mk_dev(&[btf])?;
    let ffn_dn_out_buf = mk_dev(&[2 * btf + df])?;
    let ffn_dgu_buf = mk_dev(&[2 * btf])?;
    let ffn_gateup_out_buf = mk_dev(&[4 * bm + 2 * df])?;
    let ffn_dn2_buf = mk_dev(&[bm])?;
    let ffn_sub_out_buf = mk_dev(&[2 * bm])?;
    // the M1c head's buffers: the forward's device-resident state (the
    // whole batch's token rows) + the backward's packed output. The
    // final-norm gains share the lm_head weights' packed crossing (the
    // M1b gains pattern: one pin, one H2D, slot views at launch time —
    // gains at [0..d), w_lm at [d..d+v·d))
    let tokens = rows;
    let lm = vocab * d;
    let head_x_final_buf = mk_dev(&[bm])?;
    let head_normed_f_buf = mk_dev(&[bm])?;
    let head_w_lm_buf = mk_dev(&[d + lm])?;
    let head_logits_buf = mk_dev(&[tokens * vocab])?;
    // the backward's packed layout: d_resid ‖ the final-norm per-row
    // gain grads ‖ the lm_head d_w at the head (ONE D2H from offset 0
    // covers exactly these), then the lm_head d_x output at the tail —
    // the rmsnorm backward's own d_out operand, NEVER aliasing the
    // d_x it writes (the M1b slots rule)
    let head_bwd_out_buf = mk_dev(&[2 * bm + lm + bm])?;
    let ce_target_buf = mk_dev(&[tokens])?;
    let ce_loss_buf = mk_dev(&[tokens])?;
    let ce_delta_buf = mk_dev(&[tokens * vocab])?;
    let ce_stats_buf = mk_dev(&[2 * tokens])?;
    let hpin_x = mk_pin(bm)?;
    let hpin_wlm = mk_pin(d + lm)?;
    let hpin_dlogits = mk_pin(tokens * vocab)?;
    let ce_target_pin = mk_pin(tokens)?;
    let ce_loss_pin = mk_pin(tokens)?;
    let hpin_out = mk_pin(2 * bm + lm)?;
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
    let bpin_a3 = mk_pin(3 * bn)?;
    let bpin_d_op = mk_pin(bn)?;
    let ipin_x = mk_pin(bm)?;
    let ipin_gains = mk_pin(5 * d)?;
    let ipin_codes =
        PinnedHostBuffer::<i8>::zeroed(&ctx, 4 * dd).map_err(|e| format!("pinned i8: {e}"))?;
    let ipin_a = mk_pin(3 * bm)?;
    let ipin_oacc = mk_pin(bm)?;
    let ipin_dy2 = mk_pin(2 * bm)?;
    let ipin_oout = mk_pin(2 * bm + dd)?;
    let ipin_fcg = mk_pin(6 * bm + 3 * dd)?;
    let ipin_dn1 = mk_pin(bm)?;
    let ipin_attn = mk_pin(2 * bm)?;
    let fpin_x = mk_pin(bm)?;
    let fpin_gains = mk_pin(3 * d + d_ff)?;
    let fpin_codes =
        PinnedHostBuffer::<i8>::zeroed(&ctx, 3 * df).map_err(|e| format!("pinned i8 ffn: {e}"))?;
    let fpin_down = mk_pin(bm)?;
    let fpin_dy = mk_pin(bm)?;
    let fpin_dnout = mk_pin(2 * btf + df)?;
    let fpin_gateup = mk_pin(4 * bm + 2 * df)?;
    let fpin_dn2 = mk_pin(bm)?;
    let fpin_sub = mk_pin(2 * bm)?;
    let mut gpu = MlgruGpu {
        stream,
        kern,
        t_len,
        d,
        d_ff,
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
        bd_a3: bd_a3_buf,
        bpin_a3,
        bpin_da3: mk_pin(3 * bn)?,
        bpin_d_op,
        rung4,
        tern,
        islots,
        a_out: a_out_buf,
        o_acc: o_acc_buf,
        dy2: dy2_buf,
        d_no: d_no_buf,
        o_out: o_out_buf,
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
        ipin_fcg,
        ipin_dn1,
        ipin_attn,
        fslots,
        down_out: down_out_buf,
        ffn_dy: ffn_dy_buf,
        ffn_dn_out: ffn_dn_out_buf,
        ffn_dgu: ffn_dgu_buf,
        ffn_gateup_out: ffn_gateup_out_buf,
        ffn_dn2: ffn_dn2_buf,
        ffn_sub_out: ffn_sub_out_buf,
        fpin_x,
        fpin_gains,
        fpin_codes,
        fpin_down,
        fpin_dy,
        fpin_dnout,
        fpin_gateup,
        fpin_dn2,
        fpin_sub,
        vocab,
        head_x_final: head_x_final_buf,
        head_normed_f: head_normed_f_buf,
        head_w_lm: head_w_lm_buf,
        head_logits: head_logits_buf,
        head_bwd_out: head_bwd_out_buf,
        ce_target_dev: ce_target_buf,
        ce_loss_dev: ce_loss_buf,
        ce_delta_dev: ce_delta_buf,
        ce_stats_dev: ce_stats_buf,
        hpin_x,
        hpin_wlm,
        hpin_dlogits,
        hpin_out,
        ce_target_pin,
        ce_loss_pin,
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
        // the batched form's warmup (the training step's own launch).
        // The M1c packed form: ONE packed H2D into bslots[0].a3, the
        // launch reading its slot views; the bwd reads the o_out
        // d_op view (the output-bwd phase's own packed output — the
        // device-resident handoff) and writes the packed bd_a3 regions (the
        // input-bwd phase's own operands — pre-populated, never staged
        // from host in the GPU arm).
        gpu.bpin_a3.as_mut_slice().fill(0.0);
        gpu.bpin_d_op.as_mut_slice().fill(0.0);
        h2d(&gpu.stream, &gpu.bslots[0].a3, &gpu.bpin_a3)
            .map_err(|e| format!("warmup batched h2d a3: {e}"))?;
        let d_op_view = Arc::new(slot_view_f32(&gpu.o_out, 0, bn));
        h2d(&gpu.stream, &d_op_view, &gpu.bpin_d_op)
            .map_err(|e| format!("warmup batched h2d d_op view: {e}"))?;
        let af_v = Arc::new(slot_view_f32(&gpu.bslots[0].a3, 0, bn));
        let ac_v = Arc::new(slot_view_f32(&gpu.bslots[0].a3, bn, bn));
        let ag_v = Arc::new(slot_view_f32(&gpu.bslots[0].a3, 2 * bn, bn));
        let daf_v = Arc::new(slot_view_f32_r2(&gpu.bd_a3, 0, bn));
        let dac_v = Arc::new(slot_view_f32_r2(&gpu.bd_a3, bn, bn));
        let dag_v = Arc::new(slot_view_f32_r2(&gpu.bd_a3, 2 * bn, bn));
        unsafe {
            gpu.kern
                .forward_async_on(
                    &af_v,
                    &ac_v,
                    &ag_v,
                    &gpu.bslots[0].h,
                    &gpu.bslots[0].op,
                    gpu.t_len,
                    gpu.d,
                    gpu.seqs,
                    W_LANE,
                )
                .map_err(|e| format!("warmup batched fwd: {e:?}"))?;
            gpu.kern
                .backward_async_on(
                    &af_v,
                    &ac_v,
                    &ag_v,
                    &gpu.bslots[0].h,
                    &d_op_view,
                    &daf_v,
                    &dac_v,
                    &dag_v,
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
            // the FFN stretch's warmup: the f-wide rmsnorm forms
            // (D=d_ff fwd+bwd — the tiny-ternary offload's own
            // production instantiations) and the k=d_ff wide
            // accumulate/transpose/STE forms. The d-wide forms are
            // already paid above; the gate/up forms share the K=d
            // cubins with the input side.
            {
                let f = d_ff;
                let rows = gpu.seqs * gpu.t_len;
                let btf = rows * f;
                let df = d * f;
                gpu.fpin_x.as_mut_slice().fill(0.0);
                gpu.fpin_gains.as_mut_slice().fill(0.0);
                gpu.fpin_codes.as_mut_slice().fill(0);
                gpu.fpin_dy.as_mut_slice().fill(0.0);
                let stream = gpu.stream.clone();
                let fs = &gpu.fslots[0];
                h2d(&stream, &fs.x_attn, &gpu.fpin_x)
                    .map_err(|e| format!("warmup ffn h2d x: {e}"))?;
                h2d(&stream, &fs.gains, &gpu.fpin_gains)
                    .map_err(|e| format!("warmup ffn h2d gains: {e}"))?;
                h2d_i8(&stream, &fs.codes, &gpu.fpin_codes)
                    .map_err(|e| format!("warmup ffn h2d codes: {e}"))?;
                h2d(&stream, &gpu.ffn_dy, &gpu.fpin_dy)
                    .map_err(|e| format!("warmup ffn h2d dy: {e}"))?;
                let cd = Arc::new(slot_view_i8(&fs.codes, 2 * df, df));
                let gd = Arc::new(slot_view_f32(&fs.gains, 3 * d, f));
                // nd: the f-wide rmsnorm forward (reads p — zeroed)
                unsafe {
                    gpu.rung4
                        .rmsnorm_forward_async_on(&fs.nd, &fs.p, &gd, rows, f, 1e-6)
                }
                .map_err(|e| format!("warmup ffn rmsnorm fwd f: {e:?}"))?;
                // the gain_down rmsnorm backward (f-wide d_x + d_w; the
                // d_x lands in the ffn_dp scratch — the glu backward's
                // own operand slot, the identity-swap layout; d_w at
                // [btf..2·btf) of ffn_dn_out — never aliasing the
                // d_out it reads)
                let nd_out = Arc::new(slot_view_f32(&gpu.ffn_dn_out, 0, btf));
                let dgd_x = slot_view_f32(&gpu.ffn_dp, 0, btf);
                let gdw_view = slot_view_f32(&gpu.ffn_dn_out, btf, btf);
                unsafe {
                    gpu.rung4.rmsnorm_backward_async_on(
                        &dgd_x, &gdw_view, &fs.p, &gd, &nd_out, rows, f, 1e-6,
                    )
                }
                .map_err(|e| format!("warmup ffn rmsnorm bwd f: {e:?}"))?;
                // the glu kernels' warmup (the identity-swap round: the
                // W-lane elementwise forms at the tinymlm batch shape —
                // fwd then bwd reading the same zeroed slots, FIFO)
                unsafe {
                    gpu.rung4
                        .silu_glu_forward_wide_async_on(&fs.p, &fs.gu, btf, W_IN)
                }
                .map_err(|e| format!("warmup ffn glu fwd: {e:?}"))?;
                let dp_arc = Arc::new(slot_view_f32(&gpu.ffn_dp, 0, btf));
                unsafe {
                    gpu.rung4.silu_glu_backward_wide_async_on(
                        &gpu.ffn_dgu,
                        &fs.gu,
                        &dp_arc,
                        btf,
                        W_IN,
                    )
                }
                .map_err(|e| format!("warmup ffn glu bwd: {e:?}"))?;
                // the down accumulate (n=d, k=f — the K=f form)
                let down_view = slot_view_f32(&gpu.down_out, 0, rows * d);
                unsafe {
                    gpu.tern.accumulate_batched_wide_async_on(
                        &down_view, &fs.nd, &cd, 0.0, rows, d, f, W_IN,
                    )
                }
                .map_err(|e| format!("warmup ffn accumulate f: {e:?}"))?;
                // the down transpose (k=f)
                let dnd_view = slot_view_f32(&gpu.ffn_dn_out, 0, btf);
                let dy_view = Arc::new(slot_view_f32(&gpu.ffn_dy, 0, rows * d));
                unsafe {
                    gpu.tern.transpose_batched_wide_async_on(
                        &dnd_view, &dy_view, &cd, 0.0, rows, d, f, W_IN,
                    )
                }
                .map_err(|e| format!("warmup ffn transpose f: {e:?}"))?;
                // the down STE (k=f)
                let ste_view = slot_view_f32(&gpu.ffn_dn_out, 2 * btf, df);
                unsafe {
                    gpu.tern.ste_grad_segmented_wide_async_on(
                        &ste_view, &dy_view, &fs.nd, rows, d, f, gpu.t_len, W_IN,
                    )
                }
                .map_err(|e| format!("warmup ffn ste f: {e:?}"))?;
                gpu.stream
                    .synchronize()
                    .map_err(|e| format!("warmup ffn sync: {e}"))?;
            }
        }
        // the M1c head's warmup: pay the JIT for the 5 launch forms
        // (the tiny-ternary offload's own gated instantiations:
        // K=d/W=32/SEQ=t_len — the production offload launches these
        // exact forms, no new kernel surface)
        {
            let rows = gpu.seqs * gpu.t_len;
            let bm = rows * gpu.d;
            let tokens = rows;
            let lm = gpu.vocab * gpu.d;
            gpu.hpin_x.as_mut_slice().fill(0.0);
            gpu.hpin_wlm.as_mut_slice().fill(0.0);
            gpu.hpin_dlogits.as_mut_slice().fill(0.0);
            h2d(&gpu.stream, &gpu.head_x_final, &gpu.hpin_x)
                .map_err(|e| format!("warmup head h2d x: {e}"))?;
            h2d(&gpu.stream, &gpu.head_w_lm, &gpu.hpin_wlm)
                .map_err(|e| format!("warmup head h2d wlm: {e}"))?;
            h2d(&gpu.stream, &gpu.head_logits, &gpu.hpin_dlogits)
                .map_err(|e| format!("warmup head h2d dlogits: {e}"))?;
            let wf = Arc::new(slot_view_f32(&gpu.head_w_lm, 0, gpu.d));
            let wl = Arc::new(slot_view_f32(&gpu.head_w_lm, gpu.d, lm));
            unsafe {
                gpu.rung4.rmsnorm_forward_async_on(
                    &gpu.head_normed_f,
                    &gpu.head_x_final,
                    &wf,
                    rows,
                    gpu.d,
                    1e-6,
                )
            }
            .map_err(|e| format!("warmup head rmsnorm fwd: {e:?}"))?;
            unsafe {
                gpu.rung4.lm_head_forward_wide_async_on(
                    &gpu.head_logits,
                    &gpu.head_normed_f,
                    &wl,
                    tokens,
                    gpu.vocab,
                    gpu.d,
                    W_IN,
                )
            }
            .map_err(|e| format!("warmup head lm fwd: {e:?}"))?;
            let dn_view = slot_view_f32(&gpu.head_bwd_out, 2 * bm + lm, bm);
            unsafe {
                gpu.rung4.lm_head_dx_wide_async_on(
                    &dn_view,
                    &wl,
                    &gpu.head_logits,
                    tokens,
                    gpu.vocab,
                    gpu.d,
                    W_IN,
                )
            }
            .map_err(|e| format!("warmup head lm dx: {e:?}"))?;
            let lm_dw_view = slot_view_f32(&gpu.head_bwd_out, 2 * bm, lm);
            unsafe {
                gpu.rung4.lm_head_dw_segmented_wide_async_on(
                    &lm_dw_view,
                    &gpu.head_logits,
                    &gpu.head_normed_f,
                    tokens,
                    gpu.vocab,
                    gpu.d,
                    gpu.t_len,
                    W_IN,
                )
            }
            .map_err(|e| format!("warmup head lm dw: {e:?}"))?;
            let dres_view = slot_view_f32(&gpu.head_bwd_out, 0, bm);
            let dfinal_view = slot_view_f32(&gpu.head_bwd_out, bm, bm);
            let dn_arc = Arc::new(slot_view_f32(&gpu.head_bwd_out, 2 * bm + lm, bm));
            unsafe {
                gpu.rung4.rmsnorm_backward_async_on(
                    &dres_view,
                    &dfinal_view,
                    &gpu.head_x_final,
                    &wf,
                    &dn_arc,
                    rows,
                    gpu.d,
                    1e-6,
                )
            }
            .map_err(|e| format!("warmup head rmsnorm bwd: {e:?}"))?;
            // the CE site's warmup (the identity-swap round): the
            // forward (targets = the zeroed pin, reading the GEMV
            // warmup's own logits output) + the stats+apply pair (the
            // delta = the zeroed dlogits pin; the apply overwrites
            // head_logits in place — nothing after reads it as logits)
            gpu.ce_target_pin.as_mut_slice().fill(0.0);
            h2d(&gpu.stream, &gpu.ce_delta_dev, &gpu.hpin_dlogits)
                .map_err(|e| format!("warmup ce h2d delta: {e}"))?;
            h2d(&gpu.stream, &gpu.ce_target_dev, &gpu.ce_target_pin)
                .map_err(|e| format!("warmup ce h2d targets: {e}"))?;
            unsafe {
                gpu.rung4.softmax_ce_forward_bitexact_async_on(
                    &gpu.ce_loss_dev,
                    &gpu.head_logits,
                    &gpu.ce_target_dev,
                    tokens,
                    gpu.vocab,
                )
            }
            .map_err(|e| format!("warmup ce fwd: {e:?}"))?;
            unsafe {
                gpu.rung4.softmax_ce_backward_bitexact_async_on(
                    &gpu.head_logits,
                    &gpu.head_logits,
                    &gpu.ce_delta_dev,
                    &gpu.ce_stats_dev,
                    1e-3,
                    tokens,
                    gpu.vocab,
                )
            }
            .map_err(|e| format!("warmup ce bwd: {e:?}"))?;
            gpu.stream
                .synchronize()
                .map_err(|e| format!("warmup head sync: {e}"))?;
        }
    }
    let _ = GPU.set(Mutex::new(gpu));
    // the counter/window start at zero for the first timed arm (the
    // warmups above must not count toward the anti-vacuity total)
    BATCHED_LAUNCHES.store(0, Ordering::Relaxed);
    BATCHED_WINDOW_NANOS.store(0, Ordering::Relaxed);
    INPUT_LAUNCHES.store(0, Ordering::Relaxed);
    INPUT_WINDOW_NANOS.store(0, Ordering::Relaxed);
    FFN_LAUNCHES.store(0, Ordering::Relaxed);
    FFN_WINDOW_NANOS.store(0, Ordering::Relaxed);
    HEAD_LAUNCHES.store(0, Ordering::Relaxed);
    HEAD_WINDOW_NANOS.store(0, Ordering::Relaxed);
    Ok(())
}

/// Whether the GPU state is initialized (the det-gate's anti-vacuity
/// assert: arm C must see this TRUE before it proves anything).
pub fn is_ready() -> bool {
    GPU.get().is_some()
}

/// The init-validated batch width (0 when the state is not live) —
/// the batched eval's own chunk size: the phase dispatchers' liveness
/// matches `gpu.seqs` exactly, so a chunk at any other width would
/// silently fall back to the per-seq companion loops (bit-identical,
/// but the eval path would pay the per-seq cost the round removes).
pub fn seqs() -> usize {
    match GPU.get() {
        Some(g) => {
            let gpu = g.lock().expect("mlgru gpu state poisoned");
            gpu.seqs
        }
        None => 0,
    }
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

/// The FFN stretch's batched GPU launches executed since init (the
/// anti-vacuity counter — 19 per layer per step on the ON arm).
pub fn ffn_launches() -> usize {
    FFN_LAUNCHES.load(Ordering::Relaxed)
}

/// The accumulated FFN-phase wall time in seconds (the stretch's
/// window). The det-gate's decomposition print divides by steps.
pub fn ffn_window_secs() -> f64 {
    FFN_WINDOW_NANOS.load(Ordering::Relaxed) as f64 * 1e-9
}

/// The M1c head's batched GPU launches executed since init (the
/// anti-vacuity counter — 5 per step: 2 forward + 3 backward).
pub fn head_launches() -> usize {
    HEAD_LAUNCHES.load(Ordering::Relaxed)
}

/// The accumulated head-phase wall time in seconds (the M1c window).
/// The det-gate's decomposition print divides by steps.
pub fn head_window_secs() -> f64 {
    HEAD_WINDOW_NANOS.load(Ordering::Relaxed) as f64 * 1e-9
}

/// The FFN stretch's liveness condition (the shared pre-decision: the
/// FFN forward/backward sections consult it ONCE, so the phases and
/// the fallback always agree — the all-or-nothing discipline the
/// interleaved fallback loop forces).
pub fn ffn_side_ready(layer: usize, t_len: usize, d: usize, d_ff: usize, seqs: usize) -> bool {
    match GPU.get() {
        Some(g) => {
            let g = g.lock().expect("mlgru gpu state poisoned");
            layer < g.fslots.len()
                && g.t_len == t_len
                && g.d == d
                && g.d_ff == d_ff
                && g.seqs == seqs
                && d % W_IN == 0
                && d_ff % W_IN == 0
        }
        None => false,
    }
}

/// The rank-2 `[rows, 1]` slot view — the MLGRU kernels' own
/// scatter-target form over a packed buffer's region. The store
/// addressing is `(flat_idx, 0)`, so any stride-1 leading dimension
/// addresses identically to a dedicated `[rows, 1]` tensor; the launch
/// wrapper checks only the rank (2 strides). Gated bit-exact by the
/// det-gate at every tip.
fn slot_view_f32_r2(buf: &Tensor<f32>, elem_offset: usize, rows: usize) -> Tensor<f32> {
    let base = buf.device_pointer().cu_deviceptr();
    let off_bytes = (elem_offset * std::mem::size_of::<f32>()) as u64;
    unsafe {
        Tensor::borrow_raw_parts(
            base + off_bytes,
            buf.context().clone(),
            vec![rows as i32, 1],
            vec![1, 1],
        )
    }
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
/// `[seqs·t_len·d]`, seq s at `[s·n..(s+1)·n]`) in ONE launch. GPU
/// when ready + shape/batch-matched, the per-seq companions
/// otherwise. The M1a host-slot contract verbatim: in the GPU arm
/// `h_out` AND `op_out` stay ZERO (the state is device-resident in the
/// batched slots — the output side's forward AND backward phases read
/// their own layer's `op` device twin, the backward reads the `h`
/// twin); in the fallback arm both are WRITTEN and the fallback
/// readers consume them — the unified liveness condition
/// ([`mixer_batched_ready`], the input side's own) pairs the phases,
/// so the arms always agree.
///
/// The M1c packing: the input phase's bias adds compose the actives
/// straight into the packed `bpin_a3` staging pin, so this phase's
/// staging is ONE packed H2D into `bslots[layer].a3` — the launch
/// reads its slot views — and the op D2H + host copy are GONE (the op
/// never crosses in the GPU arm).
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
    if !mixer_batched_ready(&gpu, layer, t_len, d, seqs) {
        batched_fwd_fallback(t_len, d, seqs, a_f, a_c, a_g, h_out, op_out);
        return;
    }
    // stage + enqueue: ONE packed H2D (the pin the input phase's bias
    // adds composed into) → ONE fwd launch. NO JOIN: nothing host-reads
    // this phase's outputs (the op/h persist device-side, stream-
    // ordered into the output-side and backward phases), and the
    // `bpin_a3` pin is not touched again until the NEXT layer's input
    // phase — three downstream joins later (the output fwd, the FFN
    // pre-glu, the FFN post-glu) — so the M1b "one join before any pin
    // reuse" discipline holds without this phase's own sync (the M1c
    // lever-3 finding: the join was pure serial wall).
    let t0 = Instant::now();
    let bn = seqs * t_len * d;
    let stream = gpu.stream.clone();
    let slots = &gpu.bslots[layer];
    h2d(&stream, &slots.a3, &gpu.bpin_a3).expect("mlgru mixer batched h2d a3");
    let af_v = Arc::new(slot_view_f32(&slots.a3, 0, bn));
    let ac_v = Arc::new(slot_view_f32(&slots.a3, bn, bn));
    let ag_v = Arc::new(slot_view_f32(&slots.a3, 2 * bn, bn));
    unsafe {
        gpu.kern
            .forward_async_on(
                &af_v, &ac_v, &ag_v, &slots.h, &slots.op, t_len, d, seqs, W_LANE,
            )
            .expect("mlgru mixer batched fwd launch");
    }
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
/// DEVICE-RESIDENT batched slots (`h`/`a_f`/`a_c`/`a_g`/`d_op` are the
/// host cache flats — UNREAD in the GPU arm). Fallback contract as
/// [`forward_mixer_batched`].
///
/// The M1c packing: the `d_op` reads the output-bwd phase's own packed
/// output device-resident (the `o_out` slot view; the same stream's
/// FIFO order guarantees it postdates that phase's join), the `a_*`
/// read the forward's packed slot views, and the `d_a_*` outputs land
/// in the packed `bd_a3` buffer's rank-2 slot views (the kernel's own
/// scatter-target form — the store addressing is `(flat_idx, 0)`, so a
/// stride-1 leading dimension addresses identically to a dedicated
/// `[bn,1]` tensor; gated bit-exact by the det-gate). ONE packed D2H
/// then brings them down for the caller's bias-grad folds (the host
/// flats are WRITTEN in the GPU arm — the folds' own inputs), while
/// the input-bwd phase reads the DEVICE regions rank-1 (no
/// re-staging). The staging H2D and its packed pin are GONE.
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
    if !mixer_batched_ready(&gpu, layer, t_len, d, seqs) {
        batched_bwd_fallback(t_len, d, seqs, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g);
        return;
    }
    // enqueue: ONE bwd launch, zero crossings, the phase's single join
    // (the bd_a3 regions the launch writes are consumed by the
    // input-bwd phase's own launches — stream-ordered; the join holds
    // the pin-reuse discipline for the phases that follow)
    let t0 = Instant::now();
    let bn = seqs * t_len * d;
    let stream = gpu.stream.clone();
    let slots = &gpu.bslots[layer];
    let af_v = Arc::new(slot_view_f32(&slots.a3, 0, bn));
    let ac_v = Arc::new(slot_view_f32(&slots.a3, bn, bn));
    let ag_v = Arc::new(slot_view_f32(&slots.a3, 2 * bn, bn));
    let d_op_v = Arc::new(slot_view_f32(&gpu.o_out, 0, bn));
    let daf_v = Arc::new(slot_view_f32_r2(&gpu.bd_a3, 0, bn));
    let dac_v = Arc::new(slot_view_f32_r2(&gpu.bd_a3, bn, bn));
    let dag_v = Arc::new(slot_view_f32_r2(&gpu.bd_a3, 2 * bn, bn));
    unsafe {
        gpu.kern
            .backward_async_on(
                &af_v, &ac_v, &ag_v, &slots.h, &d_op_v, &daf_v, &dac_v, &dag_v, t_len, d, seqs,
                W_LANE,
            )
            .expect("mlgru mixer batched bwd launch");
    }
    // ONE packed D2H + the join — the bias-grad folds (the caller's
    // own trees) need the d_a_* values on host; the input-bwd phase
    // reads the DEVICE regions (no re-staging)
    d2h(
        &stream,
        gpu.bpin_da3.as_mut_ptr(),
        gpu.bpin_da3.len(),
        &gpu.bd_a3,
    )
    .expect("mlgru mixer batched d2h da3");
    stream.synchronize().expect("mlgru mixer batched join");
    let pda = gpu.bpin_da3.as_slice();
    d_a_f.copy_from_slice(&pda[..bn]);
    d_a_c.copy_from_slice(&pda[bn..2 * bn]);
    d_a_g.copy_from_slice(&pda[2 * bn..3 * bn]);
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

/// The mixer phases' liveness condition — the input side's OWN
/// condition over the batched slots (the M1c unification: the mixer,
/// input and output phases form one pipeline whose device-resident
/// handoffs require the phases to pair, so they must consult ONE
/// condition; the mixer's old form lacked the `d % W_IN` term, which
/// would let it run GPU while the input/output phases fell back —
/// impossible at the gate shapes, unsound as a contract).
fn mixer_batched_ready(gpu: &MlgruGpu, layer: usize, t_len: usize, d: usize, seqs: usize) -> bool {
    layer < gpu.bslots.len()
        && gpu.t_len == t_len
        && gpu.d == d
        && gpu.seqs == seqs
        && d % W_IN == 0
        && gpu.d_ff % W_IN == 0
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
    // (`acc + b`, row-major) — composed straight into the mixer's
    // packed `bpin_a3` staging pin (the M1c packing: the mixer
    // forward's ONE packed H2D reads exactly this; the per-tensor pin
    // copies die) while the host flats stay written (the fallback
    // contract unchanged)
    // SAFETY: the input phase's single join completed above — both
    // pins are host-owned, not aliased by any in-flight transfer; the
    // reads go through a raw pointer because the two pin borrows alias
    // the same guard (the landed ffn-gateup pattern)
    let pa_ptr = gpu.ipin_a.as_ptr();
    let pa_len = gpu.ipin_a.len();
    let pa = unsafe { std::slice::from_raw_parts(pa_ptr, pa_len) };
    let pa3 = gpu.bpin_a3.as_mut_slice();
    for r in 0..rows {
        let base = r * d;
        for e in 0..d {
            a_f_out[base + e] = pa[base + e] + b_f[e];
            a_c_out[base + e] = pa[bm + base + e] + b_c[e];
            a_g_out[base + e] = pa[2 * bm + base + e] + b_g[e];
            pa3[base + e] = a_f_out[base + e];
            pa3[bm + base + e] = a_c_out[base + e];
            pa3[2 * bm + base + e] = a_g_out[base + e];
        }
    }
    INPUT_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    INPUT_LAUNCHES.fetch_add(7, Ordering::Relaxed);
    true
}

/// The mixer's output-side forward (the M1b class-2 form): ONE
/// gain_o-rmsnorm launch reading the mixer's DEVICE-resident `op`
/// (the per-layer persistent slot — the same stream's FIFO order
/// guarantees it postdates the mixer forward launch), ONE w_o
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
    // no: ONE rmsnorm launch reading the mixer's device op (the
    // per-layer persistent slot — the M1c packing: the shared bop died,
    // the op never crosses to host in the GPU arm)
    let op_view = Arc::new(slot_view_f32(&gpu.bslots[layer].op, 0, bm));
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
/// ONE H2D (`d_x_attn`; the op operand is the per-layer persistent
/// DEVICE slot — the M1c packing) and drained by ONE packed D2H + the
/// join. The gains/codes read the slots the forward phases staged
/// (the same step — the optimizer updates after the step returns).
/// The `d_op` the rmsnorm backward computes stays DEVICE-RESIDENT in
/// the packed `o_out` output (its `[0..bm]` slot — the mixer
/// backward's own launch reads it as a view; the caller's host `d_op`
/// flat stays ZERO in the GPU arm, the fallback path's own input —
/// the M1a h-slot contract extended); `gain_o_dw_out`/`o_ste_out`
/// carry the raw pieces the caller folds (the OFF arm's own trees —
/// see the caller). Fallback contract as [`forward_input_batched`].
#[allow(clippy::too_many_arguments)]
pub fn backward_output_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    eps: f32,
    d_x_attn: &[f32],
    scale_o: f32,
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
    // stage: d_x_attn in ONE H2D (the op operand is the per-layer
    // persistent DEVICE slot — the M1c packing: no host op staging);
    // the raw form stages the view's [bm] length out of the [2·bm]
    // pin (the tail half is dead in this phase now)
    let pd = gpu.ipin_dy2.as_mut_slice();
    pd[..bm].copy_from_slice(d_x_attn);
    let stream = gpu.stream.clone();
    let sl = &gpu.islots[layer];
    let dxa = Arc::new(slot_view_f32(&gpu.dy2, 0, bm));
    unsafe {
        cuda_core::memcpy_htod_async::<f32>(
            dxa.device_pointer().cu_deviceptr(),
            gpu.ipin_dy2.as_ptr(),
            bm,
            &stream,
        )
    }
    .expect("input-side h2d dy2");
    let op_l = Arc::new(slot_view_f32(&gpu.bslots[layer].op, 0, bm));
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
    gain_o_dw_out.copy_from_slice(&po[bm..2 * bm]);
    o_ste_out.copy_from_slice(&po[2 * bm..2 * bm + dd]);
    INPUT_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    INPUT_LAUNCHES.fetch_add(3, Ordering::Relaxed);
    true
}

/// The mixer's input-side backward (the M1b class-2 form): the f/c/g
/// transposes, STEs and gain rmsnorm backwards (9 launches) reading
/// the mixer backward's DEVICE-RESIDENT `d_a_f/c/g` (the dedicated
/// slots' rank-1 views — the M1c packing: NO staging, the same stream's FIFO
/// order guarantees the writes postdate the mixer backward's join)
/// and drained by ONE packed D2H + the join; then the host `d_n1`
/// assembly (the OFF arm's own `(d_f + d_c) + d_g` order), ONE
/// attn_norm rmsnorm backward, ONE packed D2H + the join. `d_x_in_out`
/// (the layer-input adjoint the caller adds into the residual) and
/// `attn_norm_dw_out` are ALWAYS written; the gain `d_w` rows and STE
/// totals are the raw pieces the caller folds. Fallback contract as
/// [`forward_input_batched`].
#[allow(clippy::too_many_arguments)]
pub fn backward_input_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    seqs: usize,
    eps: f32,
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
    // NO staging: the mixer backward wrote `d_a_f/c/g` straight into
    // the packed `bd_a3` regions (the M1c packing — the phase reads
    // their rank-1 views; the same stream's FIFO order guarantees the
    // writes postdate the mixer backward launch, which joined)
    let stream = gpu.stream.clone();
    let sl = &gpu.islots[layer];
    let daf = Arc::new(slot_view_f32(&gpu.bd_a3, 0, bm));
    let dac = Arc::new(slot_view_f32(&gpu.bd_a3, bm, bm));
    let dag = Arc::new(slot_view_f32(&gpu.bd_a3, 2 * bm, bm));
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

// ---------------------------------------------------------------------------
// The M1b STRETCH: the FFN's identity-neutral sites (dashi #4) — the
// SAME landed classes as the input side (G11 rmsnorm, G5–G7 ternary),
// batched around the CPU silu-glu SEAM. The silu-glu site itself is a
// declared identity boundary (the exp transcendental — the
// bitexact-companion swap is the recorded next-decision, NOT this
// round): the glu forward/backward stay on the host in BOTH arms,
// verbatim op order, and the crossings around the seam are its own
// cost. Every kernel form launched here is a production-gated
// instantiation (the tiny-ternary offload's own: rmsnorm D=d_ff,
// accumulate/transpose/STE at k=d_ff) — no new surfaces, no G21. The
// FFN sections are ALL-OR-NOTHING per layer: the backward's
// interleaved fallback loop (down → glu → gate/up per position)
// cannot be split, so the caller pre-decides through
// [`ffn_side_ready`] ONCE and both phases + the fallback honor it —
// the arms always agree.
// ---------------------------------------------------------------------------

/// The FFN stretch's locked-guard liveness check (the dispatcher-side
/// twin of [`ffn_side_ready`] — never call both while holding the
/// lock).
fn ffn_ready_locked(
    gpu: &MlgruGpu,
    layer: usize,
    t_len: usize,
    d: usize,
    d_ff: usize,
    seqs: usize,
) -> bool {
    layer < gpu.fslots.len()
        && gpu.t_len == t_len
        && gpu.d == d
        && gpu.d_ff == d_ff
        && gpu.seqs == seqs
        && d % W_IN == 0
        && d_ff % W_IN == 0
}

/// The FFN's pre-glu+glu forward (the M1b stretch + the identity-swap
/// round): ONE rmsnorm launch for `n2`, two gain-rmsnorm launches for
/// `ngate/nup`, two ternary accumulates for the PER-LAYER packed `gu`
/// (gt at 0, up at btf — the glu kernel's own layout, persisting to
/// the backward), then ONE glu forward launch writing `p` DEVICE-SIDE
/// (the bitexact class). The gt/up D2H, the CPU seam, and the p H2D
/// all died with the glu launch — the FFN is whole-step
/// GPU-resident. In the GPU arm the caller's `n2/ngate/nup/gt/up/p`
/// flats stay ZERO (device-resident; the backward's own sites read
/// the twins); the phase's join covers the pin-reuse discipline. The
/// gains/codes slots persist to the backward phases.
#[allow(clippy::too_many_arguments)]
pub fn forward_ffn_pre_glu_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    d_ff: usize,
    seqs: usize,
    eps: f32,
    x_attn_host: &[f32],
    w_ffn_norm: &[f32],
    gain_gate: &[f32],
    gain_up: &[f32],
    codes_gate: &[i8],
    scale_gate: f32,
    codes_up: &[i8],
    scale_up: f32,
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !ffn_ready_locked(&gpu, layer, t_len, d, d_ff, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let btf = rows * d_ff;
    let df = d * d_ff;
    // stage: x_attn, the three gains, the two code sets
    gpu.fpin_x.as_mut_slice().copy_from_slice(x_attn_host);
    let g = gpu.fpin_gains.as_mut_slice();
    g[..d].copy_from_slice(w_ffn_norm);
    g[d..2 * d].copy_from_slice(gain_gate);
    g[2 * d..3 * d].copy_from_slice(gain_up);
    let c = gpu.fpin_codes.as_mut_slice();
    c[..df].copy_from_slice(codes_gate);
    c[df..2 * df].copy_from_slice(codes_up);
    let stream = gpu.stream.clone();
    let fs = &gpu.fslots[layer];
    h2d(&stream, &fs.x_attn, &gpu.fpin_x).expect("ffn h2d x_attn");
    h2d(&stream, &fs.gains, &gpu.fpin_gains).expect("ffn h2d gains");
    h2d_i8(&stream, &fs.codes, &gpu.fpin_codes).expect("ffn h2d codes");
    // n2: ONE d-wide rmsnorm launch
    let w0 = Arc::new(slot_view_f32(&fs.gains, 0, d));
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase's join
    // before any pin is reused.
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&fs.n2, &fs.x_attn, &w0, rows, d, eps)
    }
    .expect("ffn rmsnorm fwd n2");
    // ngate/nup: two gain-rmsnorm launches reading the device n2
    let wg = Arc::new(slot_view_f32(&fs.gains, d, d));
    let wu = Arc::new(slot_view_f32(&fs.gains, 2 * d, d));
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&fs.ngate, &fs.n2, &wg, rows, d, eps)
    }
    .expect("ffn rmsnorm fwd ngate");
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&fs.nup, &fs.n2, &wu, rows, d, eps)
    }
    .expect("ffn rmsnorm fwd nup");
    // gt/up: two ternary accumulates (n=d_ff, k=d — the K=d cubins)
    // into the PER-LAYER packed `gu` slot (gt at 0, up at btf — the
    // glu kernel's own [2n] layout; persists to the backward's glu
    // launch, the op-slot lesson). NO D2H: the glu site is
    // GPU-resident end-to-end since the identity-swap round.
    let cg = Arc::new(slot_view_i8(&fs.codes, 0, df));
    let cu = Arc::new(slot_view_i8(&fs.codes, df, df));
    let gt_view = slot_view_f32(&fs.gu, 0, btf);
    let up_view = slot_view_f32(&fs.gu, btf, btf);
    unsafe {
        gpu.tern.accumulate_batched_wide_async_on(
            &gt_view, &fs.ngate, &cg, scale_gate, rows, d_ff, d, W_IN,
        )
    }
    .expect("ffn accumulate gt");
    unsafe {
        gpu.tern
            .accumulate_batched_wide_async_on(&up_view, &fs.nup, &cu, scale_up, rows, d_ff, d, W_IN)
    }
    .expect("ffn accumulate up");
    // the glu forward (the identity-swap round): ONE W-lane
    // elementwise launch writing `p` DEVICE-SIDE — the bitexact class
    // (GL1-gated vs the companion at zero delta); the gt/up D2H, the
    // CPU seam, and the p H2D all died with it (the FFN is
    // whole-step GPU-resident). SAFETY: FIFO same-stream order after
    // the accumulates that write gu.
    unsafe {
        gpu.rung4
            .silu_glu_forward_wide_async_on(&fs.p, &fs.gu, btf, W_IN)
    }
    .expect("ffn glu fwd");
    // the phase's join (the pin-reuse discipline: fpin_x/gains/codes
    // are re-staged by the next layer's phases)
    stream.synchronize().expect("ffn pre-glu join");
    FFN_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    FFN_LAUNCHES.fetch_add(6, Ordering::Relaxed);
    true
}

/// The FFN's post-glu forward (the M1b stretch + the identity-swap
/// round): ONE f-wide rmsnorm launch for `nd` reading the
/// DEVICE-RESIDENT `p` (the glu forward's own output — the p H2D
/// died with the CPU seam), ONE down ternary accumulate (n=d,
/// k=d_ff), then ONE D2H and the join; the residual add runs on host
/// in the OFF arm's own per-element order (`x_attn + down`). In the
/// GPU arm the caller's `nd` flat stays ZERO (device-resident);
/// `x_out` is ALWAYS written.
#[allow(clippy::too_many_arguments)]
pub fn forward_ffn_post_glu_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    d_ff: usize,
    seqs: usize,
    eps: f32,
    gain_down: &[f32],
    codes_down: &[i8],
    scale_down: f32,
    x_attn_host: &[f32],
    x_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !ffn_ready_locked(&gpu, layer, t_len, d, d_ff, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let btf = rows * d_ff;
    let df = d * d_ff;
    // stage: the gain_down + codes_down slots (the pin re-uploads the
    // earlier bytes — identical values)
    let g = gpu.fpin_gains.as_mut_slice();
    g[3 * d..3 * d + d_ff].copy_from_slice(gain_down);
    let c = gpu.fpin_codes.as_mut_slice();
    c[2 * df..3 * df].copy_from_slice(codes_down);
    let stream = gpu.stream.clone();
    let fs = &gpu.fslots[layer];
    // p: the glu forward's DEVICE-resident output (FIFO same-stream
    // after this phase's launches — no staging, no H2D)
    let p_view = Arc::new(slot_view_f32(&fs.p, 0, btf));
    h2d(&stream, &fs.gains, &gpu.fpin_gains).expect("ffn h2d gains down");
    h2d_i8(&stream, &fs.codes, &gpu.fpin_codes).expect("ffn h2d codes down");
    // nd: ONE f-wide rmsnorm launch (the production D=d_ff form)
    let gd = Arc::new(slot_view_f32(&fs.gains, 3 * d, d_ff));
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&fs.nd, &p_view, &gd, rows, d_ff, eps)
    }
    .expect("ffn rmsnorm fwd nd");
    // down_out: ONE ternary accumulate (n=d, k=d_ff)
    let cd = Arc::new(slot_view_i8(&fs.codes, 2 * df, df));
    unsafe {
        gpu.tern.accumulate_batched_wide_async_on(
            &gpu.down_out,
            &fs.nd,
            &cd,
            scale_down,
            rows,
            d,
            d_ff,
            W_IN,
        )
    }
    .expect("ffn accumulate down");
    // ONE D2H + the phase's join
    d2h(
        &stream,
        gpu.fpin_down.as_mut_ptr(),
        gpu.fpin_down.len(),
        &gpu.down_out,
    )
    .expect("ffn d2h down");
    stream.synchronize().expect("ffn post-glu join");
    // host: the residual add — the OFF arm's own per-element order
    let pd = gpu.fpin_down.as_slice();
    for r in 0..rows {
        let base = r * d;
        for e in 0..d {
            x_out[base + e] = x_attn_host[base + e] + pd[base + e];
        }
    }
    FFN_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    FFN_LAUNCHES.fetch_add(2, Ordering::Relaxed);
    true
}

/// The FFN's down-site backward (the M1b stretch): ONE down transpose
/// (the input adjoint `d_nd`, k=d_ff), ONE down STE (the `w_down`
/// weight gradient — the segmented two-level tree), ONE gain_down
/// rmsnorm backward (f-wide; `d_p` rows + per-row `d_w`), staged from
/// ONE H2D (`d_resid`) and drained by ONE packed D2H + the join.
/// `d_p_out` is ALWAYS written (the CPU glu backward stages from it);
/// the gain rows and STE total are the raw pieces the caller folds.
#[allow(clippy::too_many_arguments)]
pub fn backward_ffn_down_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    d_ff: usize,
    seqs: usize,
    eps: f32,
    d_resid: &[f32],
    scale_down: f32,
    gain_down_dw_out: &mut [f32],
    down_ste_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !ffn_ready_locked(&gpu, layer, t_len, d, d_ff, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let btf = rows * d_ff;
    let df = d * d_ff;
    // stage: d_resid (the incoming residual adjoint)
    gpu.fpin_dy.as_mut_slice().copy_from_slice(d_resid);
    let stream = gpu.stream.clone();
    let fs = &gpu.fslots[layer];
    h2d(&stream, &gpu.ffn_dy, &gpu.fpin_dy).expect("ffn bwd h2d d_resid");
    let dy_view = Arc::new(slot_view_f32(&gpu.ffn_dy, 0, bm));
    let cd = Arc::new(slot_view_i8(&fs.codes, 2 * df, df));
    let gd = Arc::new(slot_view_f32(&fs.gains, 3 * d, d_ff));
    // d_nd: ONE transpose launch (n=d, k=d_ff — the K=d_ff form)
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase's join.
    let dnd_view = slot_view_f32(&gpu.ffn_dn_out, 0, btf);
    unsafe {
        gpu.tern.transpose_batched_wide_async_on(
            &dnd_view, &dy_view, &cd, scale_down, rows, d, d_ff, W_IN,
        )
    }
    .expect("ffn bwd transpose down");
    // the w_down STE: the SEGMENTED kernel (the harness's own tree)
    let ste_view = slot_view_f32(&gpu.ffn_dn_out, 2 * btf, df);
    unsafe {
        gpu.tern.ste_grad_segmented_wide_async_on(
            &ste_view, &dy_view, &fs.nd, rows, d, d_ff, t_len, W_IN,
        )
    }
    .expect("ffn bwd ste down");
    // the gain_down rmsnorm backward: the d_p rows land in the ffn_dp
    // scratch (the glu backward's own operand — DEVICE-RESIDENT since
    // the identity-swap round; the D2H around the CPU seam died with
    // it) + per-row d_w (f-wide; d_x at its OWN slot — never aliasing
    // the d_out it reads)
    let d_p_view = slot_view_f32(&gpu.ffn_dp, 0, btf);
    let gdw_view = slot_view_f32(&gpu.ffn_dn_out, btf, btf);
    unsafe {
        gpu.rung4.rmsnorm_backward_async_on(
            &d_p_view,
            &gdw_view,
            &fs.p,
            &gd,
            &dnd_view_arc(&gpu, 0, btf),
            rows,
            d_ff,
            eps,
        )
    }
    .expect("ffn bwd rmsnorm gain_down");
    // the glu backward (the identity-swap round): ONE W-lane
    // elementwise launch — d_g/d_u land DEVICE-SIDE in the packed
    // ffn_dgu scratch (gt's adjoint at 0, up's at btf — the gate/up
    // phase's own operands; the packed H2D died with the CPU seam;
    // the bitexact class, GL-gated vs the companion at zero delta).
    // SAFETY: FIFO same-stream order after the rmsbwd that writes
    // ffn_dp and the forward phases that wrote fs.gu (per-layer
    // persistent).
    unsafe {
        gpu.rung4.silu_glu_backward_wide_async_on(
            &gpu.ffn_dgu,
            &fs.gu,
            &Arc::new(slot_view_f32(&gpu.ffn_dp, 0, btf)),
            btf,
            W_IN,
        )
    }
    .expect("ffn bwd glu");
    // ONE packed D2H + the phase's join (d_p NEVER crosses — the glu
    // backward consumed it device-side)
    d2h(
        &stream,
        gpu.fpin_dnout.as_mut_ptr(),
        gpu.fpin_dnout.len(),
        &gpu.ffn_dn_out,
    )
    .expect("ffn bwd d2h dnout");
    stream.synchronize().expect("ffn bwd down join");
    let po = gpu.fpin_dnout.as_slice();
    gain_down_dw_out.copy_from_slice(&po[btf..2 * btf]);
    down_ste_out.copy_from_slice(&po[2 * btf..2 * btf + df]);
    FFN_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    FFN_LAUNCHES.fetch_add(4, Ordering::Relaxed);
    true
}

/// A small Arc-view helper for the FFN phases' shared scratch reads
/// (the rmsnorm backward's `d_out` takes `&Arc<Tensor<f32>>`).
fn dnd_view_arc(gpu: &MlgruGpu, off: usize, len: usize) -> Arc<Tensor<f32>> {
    Arc::new(slot_view_f32(&gpu.ffn_dn_out, off, len))
}

/// The FFN's gate/up + ffn_norm backward (the M1b stretch + the
/// identity-swap round): the gate and up transposes, STEs and gain
/// rmsnorm backwards (6 launches) reading the glu backward's
/// DEVICE-RESIDENT `ffn_dgu` output (the packed H2D died with the CPU
/// seam) and drained by ONE packed D2H + the join; then the host
/// `d_n2` assembly (the OFF arm's own `d_gate + d_up` order), ONE
/// ffn_norm rmsnorm backward, ONE packed D2H + the join. `d_sub_out`
/// (the residual-adjoint rows the caller adds into `d_x_attn`) is
/// ALWAYS written; the gain rows and STE totals are the raw pieces
/// the caller folds.
#[allow(clippy::too_many_arguments)]
pub fn backward_ffn_gateup_batched(
    layer: usize,
    t_len: usize,
    d: usize,
    d_ff: usize,
    seqs: usize,
    eps: f32,
    scale_gate: f32,
    scale_up: f32,
    gain_gate_dw_out: &mut [f32],
    gain_up_dw_out: &mut [f32],
    ste_gate_out: &mut [f32],
    ste_up_out: &mut [f32],
    d_sub_out: &mut [f32],
    ffn_norm_dw_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !ffn_ready_locked(&gpu, layer, t_len, d, d_ff, seqs) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let btf = rows * d_ff;
    let df = d * d_ff;
    // the glu backward's DEVICE-resident output (FIFO same-stream
    // after the down phase's launches — no staging, no H2D since the
    // identity-swap round; dgt at 0, dup at btf, the glu kernel's own
    // [2n] layout)
    let stream = gpu.stream.clone();
    let fs = &gpu.fslots[layer];
    let dgt = Arc::new(slot_view_f32(&gpu.ffn_dgu, 0, btf));
    let dup = Arc::new(slot_view_f32(&gpu.ffn_dgu, btf, btf));
    let cg = Arc::new(slot_view_i8(&fs.codes, 0, df));
    let cu = Arc::new(slot_view_i8(&fs.codes, df, df));
    // the gate/up transposes → the nfg slots (free until the f/c/g
    // phase overwrites them — single-stream FIFO order)
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase joins before
    // any pin is reused.
    let dng = slot_view_f32(&gpu.nfg, 0, bm);
    let dnu = slot_view_f32(&gpu.nfg, bm, bm);
    unsafe {
        gpu.tern
            .transpose_batched_wide_async_on(&dng, &dgt, &cg, scale_gate, rows, d_ff, d, W_IN)
    }
    .expect("ffn bwd transpose gate");
    unsafe {
        gpu.tern
            .transpose_batched_wide_async_on(&dnu, &dup, &cu, scale_up, rows, d_ff, d, W_IN)
    }
    .expect("ffn bwd transpose up");
    // the gate/up STEs (n=d_ff, k=d — x = the device ngate/nup)
    let steg = slot_view_f32(&gpu.ffn_gateup_out, 4 * bm, df);
    let steu = slot_view_f32(&gpu.ffn_gateup_out, 4 * bm + df, df);
    unsafe {
        gpu.tern
            .ste_grad_segmented_wide_async_on(&steg, &dgt, &fs.ngate, rows, d_ff, d, t_len, W_IN)
    }
    .expect("ffn bwd ste gate");
    unsafe {
        gpu.tern
            .ste_grad_segmented_wide_async_on(&steu, &dup, &fs.nup, rows, d_ff, d, t_len, W_IN)
    }
    .expect("ffn bwd ste up");
    // the gain_gate/gain_up rmsnorm backwards: d_x rows + per-row d_w
    let wg = Arc::new(slot_view_f32(&fs.gains, d, d));
    let wu = Arc::new(slot_view_f32(&fs.gains, 2 * d, d));
    let dng_arc = Arc::new(slot_view_f32(&gpu.nfg, 0, bm));
    let dnu_arc = Arc::new(slot_view_f32(&gpu.nfg, bm, bm));
    let dgx = slot_view_f32(&gpu.ffn_gateup_out, 0, bm);
    let dux = slot_view_f32(&gpu.ffn_gateup_out, bm, bm);
    let gwg = slot_view_f32(&gpu.ffn_gateup_out, 2 * bm, bm);
    let gwu = slot_view_f32(&gpu.ffn_gateup_out, 3 * bm, bm);
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&dgx, &gwg, &fs.n2, &wg, &dng_arc, rows, d, eps)
    }
    .expect("ffn bwd rmsnorm gain_gate");
    unsafe {
        gpu.rung4
            .rmsnorm_backward_async_on(&dux, &gwu, &fs.n2, &wu, &dnu_arc, rows, d, eps)
    }
    .expect("ffn bwd rmsnorm gain_up");
    // ONE packed D2H + the join
    d2h(
        &stream,
        gpu.fpin_gateup.as_mut_ptr(),
        gpu.fpin_gateup.len(),
        &gpu.ffn_gateup_out,
    )
    .expect("ffn bwd d2h gateup");
    stream.synchronize().expect("ffn bwd gateup join");
    // host: the d_n2 assembly — the OFF arm's own elementwise order
    // (`d_gate + d_up`, gate contribution first). The pin reads and
    // the dn2 pin write alias the same guard, so the reads go through
    // a raw pointer. SAFETY: the phase's join completed — the pins are
    // host-owned, not aliased by any in-flight transfer.
    let pg_ptr = gpu.fpin_gateup.as_ptr();
    let pg_len = gpu.fpin_gateup.len();
    let pn = gpu.fpin_dn2.as_mut_slice();
    let pg = unsafe { std::slice::from_raw_parts(pg_ptr, pg_len) };
    for r in 0..bm {
        pn[r] = pg[r] + pg[bm + r];
    }
    // the ffn_norm rmsnorm backward: ONE launch (x = the
    // device-resident x_attn the pre-glu phase staged)
    let fs = &gpu.fslots[layer];
    h2d(&stream, &gpu.ffn_dn2, &gpu.fpin_dn2).expect("ffn bwd h2d dn2");
    let w0 = Arc::new(slot_view_f32(&fs.gains, 0, d));
    let dsub = slot_view_f32(&gpu.ffn_sub_out, 0, bm);
    let fdw = slot_view_f32(&gpu.ffn_sub_out, bm, bm);
    unsafe {
        gpu.rung4.rmsnorm_backward_async_on(
            &dsub,
            &fdw,
            &fs.x_attn,
            &w0,
            &gpu.ffn_dn2,
            rows,
            d,
            eps,
        )
    }
    .expect("ffn bwd rmsnorm ffn_norm");
    d2h(
        &stream,
        gpu.fpin_sub.as_mut_ptr(),
        gpu.fpin_sub.len(),
        &gpu.ffn_sub_out,
    )
    .expect("ffn bwd d2h sub");
    stream.synchronize().expect("ffn bwd sub join");
    // the copy-outs (fresh pin borrows — the joins completed)
    let ps = gpu.fpin_sub.as_slice();
    let pg = gpu.fpin_gateup.as_slice();
    gain_gate_dw_out.copy_from_slice(&pg[2 * bm..3 * bm]);
    gain_up_dw_out.copy_from_slice(&pg[3 * bm..4 * bm]);
    ste_gate_out.copy_from_slice(&pg[4 * bm..4 * bm + df]);
    ste_up_out.copy_from_slice(&pg[4 * bm + df..4 * bm + 2 * df]);
    d_sub_out.copy_from_slice(&ps[..bm]);
    ffn_norm_dw_out.copy_from_slice(&ps[bm..2 * bm]);
    FFN_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    FFN_LAUNCHES.fetch_add(7, Ordering::Relaxed);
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

// ---------------------------------------------------------------------------
// The head phases (the M1c form + the identity-swap round's CE
// extension): the final RMSNorm + the lm_head GEMV on the landed
// production-gated kernels (the G11 rmsnorm family, the
// L1/L2/L4-pinned lm_head linear family at the tiny-ternary
// offload's own instantiation K=d/W=32/SEQ=t_len — NO new kernel
// surface), PLUS the CE site as GPU phases since the identity-swap
// round: `forward_ce_batched` (ONE launch, the per-row bitexact
// losses; the target logits gathered host-side from the D2H'd
// logits) and the CE backward inside `backward_head_batched` (the
// stats+apply pair, d_logits written DEVICE-SIDE INTO head_logits —
// the ternary offload's overwrite contract; only the one-hot delta
// crosses up). Every production bound is preserved EXACTLY: the
// d_w accumulation trees are the harness's own (the lm_head d_w via
// the SEGMENTED kernel's (s,t) chain with the t bound at positions;
// the final-norm gain d_w as per-row values the caller folds
// t-ascending per seq — the raw pieces), and the position-(t_len−1)
// rows are computed-but-unread (d_resid rows NEVER copied there,
// staying ZERO like the OFF arm's).
//
// The `async_on` contract holds by construction: single-stream FIFO
// order, struct-owned buffers, ONE join per phase before any pin is
// reused. The forward's device state (x_final/normed_f/w_lm) persists
// to the backward within the step — the backward stages ONLY d_logits.
// ---------------------------------------------------------------------------

/// The head phases' shared liveness condition: the GPU state live, the
/// shapes/batch/vocab matching the init-validated form, the lm_head
/// kernels' lane divisibility. Both phases consult it (plus the
/// caller's pre-decision), so the arms always agree.
fn head_ready(gpu: &MlgruGpu, t_len: usize, d: usize, seqs: usize, vocab: usize) -> bool {
    gpu.t_len == t_len && gpu.d == d && gpu.seqs == seqs && gpu.vocab == vocab && d % W_IN == 0
}

/// The head phases' public liveness probe (the caller's pre-decision —
/// the FFN stretch's `ffn_side_ready` pattern: probe ONCE, then the
/// phase's internal check mirrors it, so a pre-decided arm cannot fall
/// back and the anti-vacuity counter stays meaningful).
pub fn head_side_ready(t_len: usize, d: usize, seqs: usize, vocab: usize) -> bool {
    match GPU.get() {
        Some(g) => {
            let gpu = g.lock().expect("mlgru gpu state poisoned");
            head_ready(&gpu, t_len, d, seqs, vocab)
        }
        None => false,
    }
}

/// The head forward (the M1c form): ONE final-norm rmsnorm launch +
/// ONE lm_head GEMV launch over the whole batch's token rows, then ONE
/// D2H of the logits (the host softmax-CE site reads them — the loss
/// fold keeps the host logits; the CE backward is the phase's own
/// stats+apply pair since the identity-swap round). GPU
/// when ready + matched, `false` otherwise (the caller runs the
/// per-seq loop verbatim). In the GPU arm the caller's `normed_f`
/// cache flat stays ZERO — the state is device-resident and the
/// backward's own sites read it; `logits_out` is ALWAYS written by
/// whichever arm ran (the host CE site consumes it in both arms).
pub fn forward_head_batched(
    t_len: usize,
    d: usize,
    seqs: usize,
    vocab: usize,
    eps: f32,
    x_final: &[f32],
    w_final: &[f32],
    w_lm: &[f32],
    logits_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !head_ready(&gpu, t_len, d, seqs, vocab) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let lm = vocab * d;
    // stage: x_final + the packed gains‖w_lm (one crossing each)
    gpu.hpin_x.as_mut_slice().copy_from_slice(&x_final[..bm]);
    let wl_pin = gpu.hpin_wlm.as_mut_slice();
    wl_pin[..d].copy_from_slice(w_final);
    wl_pin[d..d + lm].copy_from_slice(w_lm);
    let stream = gpu.stream.clone();
    h2d(&stream, &gpu.head_x_final, &gpu.hpin_x).expect("head h2d x_final");
    h2d(&stream, &gpu.head_w_lm, &gpu.hpin_wlm).expect("head h2d wlm");
    let wf = Arc::new(slot_view_f32(&gpu.head_w_lm, 0, d));
    let wl = Arc::new(slot_view_f32(&gpu.head_w_lm, d, lm));
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase's single join
    // before any pin is reused.
    unsafe {
        gpu.rung4
            .rmsnorm_forward_async_on(&gpu.head_normed_f, &gpu.head_x_final, &wf, rows, d, eps)
    }
    .expect("head rmsnorm fwd");
    unsafe {
        gpu.rung4.lm_head_forward_wide_async_on(
            &gpu.head_logits,
            &gpu.head_normed_f,
            &wl,
            rows,
            vocab,
            d,
            W_IN,
        )
    }
    .expect("head lm fwd");
    // ONE D2H of the logits + the phase's single join — the host CE
    // site consumes them (the dlogits pin is free: its last use was
    // the init warmup)
    d2h(
        &stream,
        gpu.hpin_dlogits.as_mut_ptr(),
        gpu.hpin_dlogits.len(),
        &gpu.head_logits,
    )
    .expect("head d2h logits");
    stream.synchronize().expect("head fwd join");
    logits_out.copy_from_slice(gpu.hpin_dlogits.as_slice());
    HEAD_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    HEAD_LAUNCHES.fetch_add(2, Ordering::Relaxed);
    true
}

/// The CE forward phase (the identity-swap round): ONE launch over
/// the whole batch's token rows — the per-row losses of the bitexact
/// softmax-CE (the companion's own op sequence, gated at zero delta),
/// reading the head forward's DEVICE-resident logits. The target
/// logits gather runs on host from the D2H'd logits (the head
/// forward's own copy), the `[rows]` targets cross up, the `[rows]`
/// losses cross down, and the caller folds them in the OFF arm's own
/// two-level trees — bit-identical to the per-row companion fold.
/// The position-(t_len−1) rows compute against a zeroed target and
/// stay unread (the OFF arm's own bound; the seq-boundary rows gather
/// the next seq's token — the ternary offload's own convention, also
/// unread). GPU when the head state is live + matched, `false`
/// otherwise (the caller runs the per-row companion fold).
pub fn forward_ce_batched(
    t_len: usize,
    seqs: usize,
    vocab: usize,
    tokens_flat: &[u32],
    logits_host: &[f32],
    losses_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    let rows = seqs * t_len;
    if gpu.t_len != t_len || gpu.seqs != seqs || gpu.vocab != vocab {
        return false;
    }
    if tokens_flat.len() < rows || logits_host.len() < rows * vocab || losses_out.len() < rows {
        return false;
    }
    let t0 = Instant::now();
    // the target gather (host): row ti's target logit
    let tp = gpu.ce_target_pin.as_mut_slice();
    for ti in 0..rows - 1 {
        tp[ti] = logits_host[ti * vocab + tokens_flat[ti + 1] as usize];
    }
    tp[rows - 1] = 0.0;
    let stream = gpu.stream.clone();
    h2d(&stream, &gpu.ce_target_dev, &gpu.ce_target_pin).expect("ce h2d targets");
    // SAFETY: FIFO same-stream order after the head forward's
    // launches (head_logits is its device-resident output); the
    // phase's single join before the pin is reused.
    unsafe {
        gpu.rung4.softmax_ce_forward_bitexact_async_on(
            &gpu.ce_loss_dev,
            &gpu.head_logits,
            &gpu.ce_target_dev,
            rows,
            vocab,
        )
    }
    .expect("ce fwd");
    d2h(
        &stream,
        gpu.ce_loss_pin.as_mut_ptr(),
        gpu.ce_loss_pin.len(),
        &gpu.ce_loss_dev,
    )
    .expect("ce d2h losses");
    stream.synchronize().expect("ce fwd join");
    losses_out.copy_from_slice(gpu.ce_loss_pin.as_slice());
    HEAD_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    HEAD_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    true
}

/// The head backward (the M1c form + the identity-swap round): the CE
/// backward as the stats+apply pair (d_logits written DEVICE-SIDE
/// INTO head_logits — the ternary offload's overwrite contract), then
/// the lm_head d_x + d_w and the final-norm rmsnorm backward as THREE
/// launches reading the device-resident forward state
/// (x_final/normed_f/w_lm persist from the forward phase; only the
/// one-hot `delta` flat is staged up), then ONE packed D2H (d_resid ‖
/// the final-norm per-row gain grads ‖ the lm_head d_w) + the join.
/// `d_resid_out` rows 0..positions per seq are written — the
/// position-(t_len−1) rows stay ZERO (the OFF arm's own bound: the
/// head loop never visits them; their d_logits are
/// computed-but-unread, the M1c contract); the gain rows and the
/// lm_head d_w are the RAW pieces the caller folds in the OFF arm's
/// own trees. GPU when ready + matched, `false` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn backward_head_batched(
    t_len: usize,
    d: usize,
    seqs: usize,
    vocab: usize,
    eps: f32,
    delta_host: &[f32],
    d_ce: f32,
    d_resid_out: &mut [f32],
    final_dw_rows_out: &mut [f32],
    lm_dw_out: &mut [f32],
) -> bool {
    let mut gpu = match GPU.get() {
        Some(g) => g.lock().expect("mlgru gpu state poisoned"),
        None => return false,
    };
    if !head_ready(&gpu, t_len, d, seqs, vocab) {
        return false;
    }
    let t0 = Instant::now();
    let rows = seqs * t_len;
    let bm = rows * d;
    let lm = vocab * d;
    let positions = t_len - 1;
    // stage: the one-hot delta (the identity-swap round: the CE
    // BACKWARD now runs on the GPU as the stats+apply pair — the host
    // CE-bwd compute died with the CPU seam). The delta rides the
    // dlogits pin (its old use — staging the host d_logits up — died
    // with the seam).
    gpu.hpin_dlogits
        .as_mut_slice()
        .copy_from_slice(&delta_host[..rows * vocab]);
    let stream = gpu.stream.clone();
    h2d(&stream, &gpu.ce_delta_dev, &gpu.hpin_dlogits).expect("head h2d delta");
    // the CE backward (the identity-swap round): the stats+apply pair
    // (the CE-bwd form round's split — the per-row m/s chains ONCE,
    // stashed [2·rows], then the per-element apply reading the stash;
    // G18-gated) — d_logits = d_ce·(p − delta) written INTO
    // head_logits IN PLACE (the ternary offload's own overwrite
    // contract: the forward's host consumption precedes this phase,
    // same-stream FIFO; each element read before written within its
    // program) — d_logits stays DEVICE-RESIDENT for the dx/dw below,
    // and the position-(t_len−1) rows ride the delta's zeros (the
    // OFF arm's own bound)
    unsafe {
        gpu.rung4.softmax_ce_backward_bitexact_async_on(
            &gpu.head_logits,
            &gpu.head_logits,
            &gpu.ce_delta_dev,
            &gpu.ce_stats_dev,
            d_ce,
            rows,
            vocab,
        )
    }
    .expect("head ce bwd");
    let wf = Arc::new(slot_view_f32(&gpu.head_w_lm, 0, d));
    let wl = Arc::new(slot_view_f32(&gpu.head_w_lm, d, lm));
    // the lm_head d_x: dn at the packed tail — the rmsnorm backward's
    // own d_out operand, never aliasing the d_x it writes
    let dn_view = slot_view_f32(&gpu.head_bwd_out, 2 * bm + lm, bm);
    // SAFETY: whole-step dependency analysis (dashi #4): FIFO
    // same-stream order, struct-owned buffers, the phase's single join
    // before any pin is reused.
    unsafe {
        gpu.rung4
            .lm_head_dx_wide_async_on(&dn_view, &wl, &gpu.head_logits, rows, vocab, d, W_IN)
    }
    .expect("head lm dx");
    // the lm_head d_w: the SEGMENTED kernel — the harness's own (s,t)
    // accumulation chain with the t bound at positions EXACTLY (the
    // L4 pin: the position-(SEQ−1) d_logits rows are d_loss·p, NOT
    // zero — production never accumulates them)
    let lm_dw_view = slot_view_f32(&gpu.head_bwd_out, 2 * bm, lm);
    unsafe {
        gpu.rung4.lm_head_dw_segmented_wide_async_on(
            &lm_dw_view,
            &gpu.head_logits,
            &gpu.head_normed_f,
            rows,
            vocab,
            d,
            t_len,
            W_IN,
        )
    }
    .expect("head lm dw");
    // the final-norm rmsnorm backward over ALL token rows (the
    // position-(t_len−1) d_resid rows are computed-but-unread — the
    // copy below never visits them)
    let dres_view = slot_view_f32(&gpu.head_bwd_out, 0, bm);
    let dfinal_view = slot_view_f32(&gpu.head_bwd_out, bm, bm);
    let dn_arc = Arc::new(slot_view_f32(&gpu.head_bwd_out, 2 * bm + lm, bm));
    unsafe {
        gpu.rung4.rmsnorm_backward_async_on(
            &dres_view,
            &dfinal_view,
            &gpu.head_x_final,
            &wf,
            &dn_arc,
            rows,
            d,
            eps,
        )
    }
    .expect("head rmsnorm bwd");
    // ONE packed D2H of the consumed regions + the phase's single join
    let out_arc = Arc::new(slot_view_f32(&gpu.head_bwd_out, 0, 2 * bm + lm));
    d2h(
        &stream,
        gpu.hpin_out.as_mut_ptr(),
        gpu.hpin_out.len(),
        &out_arc,
    )
    .expect("head d2h bwd out");
    stream.synchronize().expect("head bwd join");
    // the copy-outs: d_resid rows 0..positions per seq (the
    // position-(t_len−1) rows stay ZERO — the OFF arm's own bound),
    // the full per-row gain grads + the lm_head d_w as the raw pieces
    let po = gpu.hpin_out.as_slice();
    for s in 0..seqs {
        for t in 0..positions {
            let ti = s * t_len + t;
            d_resid_out[ti * d..(ti + 1) * d].copy_from_slice(&po[ti * d..(ti + 1) * d]);
        }
    }
    final_dw_rows_out.copy_from_slice(&po[bm..2 * bm]);
    lm_dw_out.copy_from_slice(&po[2 * bm..2 * bm + lm]);
    HEAD_WINDOW_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    HEAD_LAUNCHES.fetch_add(5, Ordering::Relaxed);
    true
}
