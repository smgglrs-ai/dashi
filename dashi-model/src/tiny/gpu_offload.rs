//! The rung-3 offload switch (dashi #4): the ternary training step's
//! kernel class on the GB10 GPU — bit-identical to the production CPU
//! path BY CONSTRUCTION. Default-off `cutile` feature; a child of
//! [`crate::tiny`] so it reads the model's private manifest indices and
//! shares the CPU kernels for the non-offloaded stages (attention
//! backward, SiLU-GLU, the lm_head/embedding linears — the classes
//! without a rung-4 GPU kernel).
//!
//! # What runs where
//!
//! Per step (the grokking harness's `B`-sequence batch, sequences of 4
//! tokens): the seven ternary projections per layer — forward
//! accumulate, transpose adjoint, STE weight gradient — plus the absmean
//! quantization run as the rung-2 GPU kernels (codes quantized ONCE per
//! step: the 64× re-quantization kill, the 14 data-independent chains
//! OVERLAPPED on per-projection side streams and joined by the
//! scale-read context sync — the absmean's grid=1 serial bodies
//! overlap instead of stream-serializing; scheduling-only, verified
//! bit-invisible by the det-gate), and the rmsnorm family
//! (forward + backward, every stage) as the rung-4 GPU kernels —
//! bit-identical to the production CPU rmsnorm (G11: sqrt/divf at
//! explicit NearestEven+no-FTZ = IEEE), so this class preserves the
//! ON≡OFF invariant bit-for-bit. The remaining stages run the SAME CPU
//! kernels the production per-sequence path calls, over the flat batch.
//! THE WHOLE-STEP ASYNC SWEEP (the L-B round): every post-phase-0
//! launch is enqueued WITHOUT blocking (`*_async_on` — `sync_on`
//! executes-and-blocks per launch, the absmean round's finding), the
//! host blocking only at the ~2/layer host-consumption joins (the d2h
//! reads the residual/accumulation loops consume — 21 context syncs per
//! step, down from 31); same stream, same FIFO order, same kernels —
//! scheduling-only, the dependency analysis on #4 is the safety
//! contract.
//!
//! THE GRAPH/CAPTURE CLASS (the re-ranked lever 1): the step's
//! capture-safe launch runs — every launch whose baked state is
//! step-invariant (pointers into struct-owned buffers, construction
//! dims, and runtime scalars that are pure functions of construction
//! constants; per-step data flows only through memory) — are captured
//! ONCE into per-window CUDA graphs (step 2, after a step-1 eager
//! warm-up that pays the cutile JIT) and replayed per step; the ~1 ms
//! enqueue-path pool (~99 launches × ~10.5 μs of host issue time that
//! `async_on` does not remove) is the target. The 28 scale-scalar
//! launches (14 forward accumulates + 14 backward transposes — the
//! per-step absmean scale arrives as a LAUNCH ARG through the
//! device→host→arg round trip) are CAPTURE-UNSAFE and stay eager: a
//! captured arg would replay the capture-step's scale. The design note
//! on #4 owns the full census. The replay contract is the async
//! sweep's contract verbatim — struct-owned buffers, single-threaded
//! issuer, FIFO within each stream, the SAME 21 joins; capture failure
//! falls back to the eager path permanently (fail-closed, never
//! retried per step).
//!
//! # The bit-identity argument
//!
//! **Forward**: every stage of [`crate::tiny::TinyModel`]'s forward is
//! per-row or per-sequence — there is NO cross-token reduction anywhere
//! (attention is causal per sequence; rmsnorm/SiLU-GLU/residual adds
//! are row-local; the loss is per position). Stage-synchronizing the
//! batch (all `B·4` tokens through stage k before stage k+1) therefore
//! changes NOTHING about any element's op order: each row's chain is
//! the production chain verbatim. The ternary projections go through
//! the GPU batched kernels — gated bit-exact at zero delta by the
//! rung-1/2 battery (G1/B1/BR2/BR4) — and the quantization is a pure
//! function of the latents, so quantizing once per step yields the same
//! `(scale, codes)` bits the production forward re-derives 64 times.
//!
//! **Backward — the accumulation grouping is the whole game**: the
//! production harness accumulates gradients PER SEQUENCE — each
//! `loss_and_backward` call builds a per-sequence grads buffer (every
//! `add_into` fires per token, tokens ascending, from a zeroed buffer),
//! and the caller adds the WHOLE per-sequence buffer into the batch
//! accumulator, sequences ascending. Per parameter element that is
//! `0 + S_0 + S_1 + …` with `S_s` the sequence's own 0-started chain —
//! NOT the flat token-ascending chain (rounding differs in general).
//! The offload reproduces the grouping exactly:
//!
//! - the **STE projections** (wq/wk/wv/wo/w_gate/w_up/w_down — the
//!   parameters whose grads receive only per-token STE contributions)
//!   go through the SEGMENTED kernel
//!   ([`dashi_kernels::cutile_ternary::CutileTernary::ste_grad_segmented_wide_into`]):
//!   per-sequence inner sums from 0, sequence sums added s-ascending —
//!   the harness's own two-level op sequence, gated B8;
//! - the **CPU-side parameters** (lm_head, embedding, the block/sub
//!   norm gains — each receiving only its own contribution type, ranges
//!   disjoint from the STE latents') accumulate through per-sequence
//!   scratch buffers zeroed per sequence and added per sequence — the
//!   harness's `*acc += *g` pattern element for element;
//! - the loss scaling (`d_loss/positions` per position) and the loss
//!   sum (sequences ascending) are the harness's own forms.
//!
//! The forward's H2D'd activations stay resident as the backward's STE
//! x-operands; each stage's crossings are ONE pinned-staged copy per
//! direction (the BR5 batched-crossing pattern).

use std::sync::Arc;

use cuda_async::cuda_graph::CudaGraph;
use cuda_core::{Device, PinnedHostBuffer};
use cutile::api;
use cutile::prelude::DeviceOp;
use cutile::tensor::Tensor;
use dashi_kernels::cutile_rung4::{attention_backward_bitexact, CutileRung4};
use dashi_kernels::cutile_ternary::{slot_view_f32, slot_view_i8, CutileTernary};
use dashi_kernels::embedding::{embedding_backward, embedding_forward};

use super::{LayerIdx, TinyModel, EPS};

/// The shipping lane width (the rung-2 W≥64 register-spill cliff; the
/// wide kernels require `k % W == 0` — enforced at construction).
const W: usize = 32;
/// The grokking harness's sequence length (the segmented STE's grouping
/// unit — the batch layout is sequences of 4 contiguous tokens).
const SEQ: usize = 4;

/// One projection's slot table entry: the `[n, k]` shape and the
/// offsets into the batched latent/codes/STE-output buffers plus the
/// manifest gradient offset.
struct ProjSlot {
    n: usize,
    k: usize,
    lat_off: usize,
    grad_off: usize,
}

/// The offload handle: owns the CUDA context/stream, the JIT-compiled
/// kernel family, and every device/pinned buffer the batched step
/// touches — allocated ONCE at construction (alloc-free per step, the
/// rmsnorm-scratch lesson). The CUDA context is thread-bound: the
/// training loop owns the handle singly.
pub struct GpuOffload {
    stream: Arc<cuda_core::Stream>,
    tern: CutileTernary,
    /// Per-chain ternary dispatchers (the absmean overlap round): index
    /// `l·7 + j` — one dispatcher (stream holder) per quantize chain, so
    /// phase 0's 14 data-independent ternarizes launch on their OWN
    /// streams and the grid=1 P1 bodies overlap instead of
    /// stream-serializing. The kernel launch sites and the
    /// content-addressed JIT cache are shared across dispatchers — no
    /// new cubins, no fingerprint surface.
    terns: Vec<CutileTernary>,
    rung4: CutileRung4,
    seqs: usize,
    tokens: usize,
    /// the shape constants the captured windows bake (construction-
    /// invariant; asserted against the model at every step)
    d: usize,
    f: usize,
    v: usize,
    heads: usize,
    hd: usize,
    /// the captured per-window graphs (the graph class): None until the
    /// step-2 capture sweep; None FOREVER on a capture failure (the
    /// eager fallback IS the pre-graph path, bit-identical)
    graphs: Option<Box<OffloadGraphs>>,
    /// steps taken through this handle — the capture sweep runs once,
    /// between step 1 (the eager warm-up that pays the cutile JIT) and
    /// step 2 (the first replay step)
    steps: usize,
    /// per layer, manifest-ordered [wq, wk, wv, wo, w_gate, w_up, w_down]
    proj: Vec<Vec<ProjSlot>>,
    /// per-layer gain offsets into `gains_dev` — [attn_norm, ffn_norm,
    /// attn_sub, ffn_sub]; the final norm's offset is `final_gain_off`.
    /// The rmsnorm family's shared-gain rows, uploaded ONCE per step
    /// (params are fixed within a step)
    gain_off: Vec<[usize; 4]>,
    final_gain_off: usize,
    latents_pin: PinnedHostBuffer<f32>,
    latents_dev: Arc<Tensor<f32>>,
    codes_dev: Arc<Tensor<i8>>,
    scales_dev: Arc<Tensor<f32>>,
    scales_pin: PinnedHostBuffer<f32>,
    dl_dev: Arc<Tensor<f32>>,
    dl_pin: PinnedHostBuffer<f32>,
    gains_pin: PinnedHostBuffer<f32>,
    gains_dev: Arc<Tensor<f32>>,
    // per-stage forward staging. The STE x-operands (normed1/n_o/
    // normed2/n_d) are PER-LAYER device buffers — the backward reads
    // every layer's activations, so a shared buffer would hold only the
    // LAST layer's data (found live by the det-gate's first-step
    // localization test). The rmsnorm x-operands (x_in/attn_raw/
    // x_attn/h) are per-layer device residents for the same reason; the
    // transient outputs (qkv/gu/wo_out/down_out) are single scratch
    // buffers — consumed by host before the next stage.
    x_pin: PinnedHostBuffer<f32>,
    x_in_dev: Vec<Arc<Tensor<f32>>>,
    normed1_dev: Vec<Arc<Tensor<f32>>>,
    qkv_dev: Arc<Tensor<f32>>,
    qkv_pin: PinnedHostBuffer<f32>,
    attn_raw_dev: Vec<Arc<Tensor<f32>>>,
    n_o_dev: Vec<Arc<Tensor<f32>>>,
    wo_out_dev: Arc<Tensor<f32>>,
    wo_out_pin: PinnedHostBuffer<f32>,
    x_attn_dev: Vec<Arc<Tensor<f32>>>,
    normed2_dev: Vec<Arc<Tensor<f32>>>,
    // gu is PER-LAYER now (the silu-glu rung): the backward's glu
    // kernel reads every layer's g/u — a shared buffer would hold only
    // the LAST layer's data (the per-layer-residency lesson)
    gu_dev: Vec<Arc<Tensor<f32>>>,
    h_dev: Vec<Arc<Tensor<f32>>>,
    n_d_dev: Vec<Arc<Tensor<f32>>>,
    down_out_dev: Arc<Tensor<f32>>,
    down_out_pin: PinnedHostBuffer<f32>,
    x_final_dev: Arc<Tensor<f32>>,
    normed_f_dev: Arc<Tensor<f32>>,
    // the lm_head GEMV staging (the lm_head rung): w_lm up once per
    // step (the weights change every step), the segmented d_w down
    // once per step — normed_f and d_logits never cross (both
    // device-resident between the launches)
    w_lm_pin: PinnedHostBuffer<f32>,
    w_lm_dev: Arc<Tensor<f32>>,
    lm_dw_pin: PinnedHostBuffer<f32>,
    lm_dw_dev: Arc<Tensor<f32>>,
    // softmax-CE staging: the host-staged target rows and one-hot
    // delta (integer indexing stays host-side, exact) and per-row
    // losses — logits D2H once for the target staging (the GEMV's
    // output) and the position-3 rows are computed against zeroed
    // targets and stay unread (the harness's own positions never
    // visit them); d_logits is device-resident end-to-end
    logits_pin: PinnedHostBuffer<f32>,
    logits_dev: Arc<Tensor<f32>>,
    ce_target_pin: PinnedHostBuffer<f32>,
    ce_target_dev: Arc<Tensor<f32>>,
    ce_delta_pin: PinnedHostBuffer<f32>,
    ce_delta_dev: Arc<Tensor<f32>>,
    ce_loss_pin: PinnedHostBuffer<f32>,
    ce_loss_dev: Arc<Tensor<f32>>,
    d_logits_dev: Arc<Tensor<f32>>,
    // backward staging: the shared rmsnorm-backward row outputs (d_x,
    // d_w — one site at a time; each site's D2H syncs before the next
    // site's launch) and the staged per-row upstream grads (d_normed_f/
    // d_normed2/d_normed1; the ffn_sub and attn_sub sites read their
    // upstream grads straight off the transpose outputs, already
    // device-side). Sized tokens·max(d,f) — the widest site.
    dx_dev: Arc<Tensor<f32>>,
    dw_dev: Arc<Tensor<f32>>,
    dx_pin: PinnedHostBuffer<f32>,
    dw_pin: PinnedHostBuffer<f32>,
    dn_pin: PinnedHostBuffer<f32>,
    dn_dev: Arc<Tensor<f32>>,
    // backward staging
    d_resid_pin: PinnedHostBuffer<f32>,
    d_resid_dev: Arc<Tensor<f32>>,
    d_nd_dev: Arc<Tensor<f32>>,
    dgu_dev: Arc<Tensor<f32>>,
    dgx_ux_dev: Arc<Tensor<f32>>,
    dgx_ux_pin: PinnedHostBuffer<f32>,
    d_xattn_pin: PinnedHostBuffer<f32>,
    d_xattn_dev: Arc<Tensor<f32>>,
    d_no_dev: Arc<Tensor<f32>>,
    dqv_dev: Arc<Tensor<f32>>,
    dqv_pin: PinnedHostBuffer<f32>,
    dqx_dev: Arc<Tensor<f32>>,
    dqx_pin: PinnedHostBuffer<f32>,
}

/// Raw pointers into the handle's own pinned staging buffers, extracted
/// once per step: the captured windows' D2H destinations and H2D
/// sources are the same pinned allocations for the handle's life (the
/// capture closures run under `&self`, which cannot produce the `&mut`
/// the pin helpers take). The pointers are used only under the step's
/// single-issuer + join discipline — host fills between joins, the GPU
/// writing only between a window's enqueue and its join — the async
/// sweep's contract, unchanged by capture.
struct PinPtrs {
    latents: *const f32,
    scales: *mut f32,
    x: *const f32,
    qkv: *mut f32,
    w_lm: *const f32,
    lm_dw: *mut f32,
    logits: *mut f32,
    ce_target: *const f32,
    ce_delta: *const f32,
    ce_loss: *mut f32,
    dx: *mut f32,
    dw: *mut f32,
    dn: *const f32,
    dgx_ux: *mut f32,
    dqx: *mut f32,
}

/// The captured graphs (the graph class, RESTRUCTURED on the measured
/// platform constants — the nsys decomposition of the v1 window set:
/// cuGraphLaunch costs 14.07 μs host ≈ 2× a cuLaunchKernel (6.7 μs)
/// PLUS a ~30 μs GPU-side cost per graph execution, so a window's
/// capture pays only where its eager enqueue pool is large): the ONE
/// phase-0 mega-graph (all 14 ternarize chains forked through
/// event-edge capture — 58 enqueues → 1 cuGraphLaunch) and the head
/// backward window (8 ops, the measured borderline). Every other
/// window stays eager `async_on` — its per-window economics are
/// negative on this platform. Replayed via `graph.launch().async_on`;
/// the 21 context-sync joins are unchanged.
struct OffloadGraphs {
    /// the one per-run baked scalar (CE backward's `d_ce` = 1/B/positions
    /// — a pure function of construction constants); asserted at every
    /// replay, a divergence is a panic, never silent wrong numerics
    d_ce: f32,
    /// the phase-0 fork/join graph, captured on the main stream with
    /// the 14 chains attached through event-record/wait nodes (the
    /// standard cross-stream capture pattern — the fork's event API);
    /// the events stay alive for the handle's life
    phase0: CudaGraph<()>,
    fork_ev: cuda_core::Event,
    join_evs: Vec<cuda_core::Event>,
    /// the head-backward window (the borderline arm, measured)
    hb: CudaGraph<()>,
}

impl GpuOffload {
    /// Build the offload for `model`'s shape at a batch of `seqs`
    /// sequences. Fails closed (Err) on a non-ternary model, shapes the
    /// wide kernels reject (`d % W != 0` etc.), or any CUDA error.
    pub fn new(model: &TinyModel, seqs: usize) -> Result<Self, String> {
        let c = model.config();
        if !c.ternary {
            return Err("gpu-offload requires the ternary model (--model tiny-ternary)".into());
        }
        let (d, f) = (c.d_model, c.d_ff);
        let v = c.vocab;
        // the rmsnorm kernels launch [d]/[f]-wide tiles — the DSL's
        // power-of-two tile-dim constraint (every recorded config passes;
        // anything else fails closed at construction, not at launch)
        if d % W != 0
            || f % W != 0
            || !d.is_power_of_two()
            || !f.is_power_of_two()
            || seqs == 0
            || c.max_seq < SEQ
        {
            return Err(format!(
                "gpu-offload shape rejected: d={d} f={f} must divide W={W} and be powers of two, seqs={seqs} > 0, max_seq >= {SEQ}"
            ));
        }
        let tokens = seqs * SEQ;
        let hd = c.d_model / c.n_heads;
        let heads = c.n_heads;
        // the attention kernel launches [hd]-wide tiles — the same DSL
        // power-of-two constraint
        if c.d_model % c.n_heads != 0 || !hd.is_power_of_two() {
            return Err(format!(
                "gpu-offload shape rejected: d_model={} must divide evenly into n_heads={} with a power-of-two head dim (got {hd})",
                c.d_model, c.n_heads
            ));
        }
        let device = Device::new(0).map_err(|e| format!("cuda device: {e}"))?;
        let ctx = device
            .primary_context()
            .map_err(|e| format!("primary ctx: {e}"))?;
        let stream = ctx.new_stream().map_err(|e| format!("stream: {e}"))?;
        let tern = CutileTernary::from_stream(stream.clone());
        let rung4 = CutileRung4::from_stream(stream.clone());

        // the per-chain dispatcher pool (the absmean overlap): one
        // stream per quantize chain, created up front so phase 0 is
        // alloc-free per step
        let n_chains = c.n_layers * 7;
        let mut terns = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            let s = ctx.new_stream().map_err(|e| format!("side stream: {e}"))?;
            terns.push(CutileTernary::from_stream(s));
        }

        // the rmsnorm gains table: per layer [attn_norm, ffn_norm,
        // attn_sub, ffn_sub] then the final norm — one device buffer,
        // one H2D per step
        let gain_stride = 3 * d + f;
        let mut gain_off = Vec::with_capacity(c.n_layers);
        for l in 0..c.n_layers {
            let li = &model.layers[l];
            if li.attn_sub_norm.is_none() || li.ffn_sub_norm.is_none() {
                return Err("gpu-offload: ternary model lacks the sub-norm gains".into());
            }
            gain_off.push([
                l * gain_stride,
                l * gain_stride + d,
                l * gain_stride + 2 * d,
                l * gain_stride + 3 * d,
            ]);
        }
        let final_gain_off = c.n_layers * gain_stride;
        let gains_len = final_gain_off + d;

        // the projection slot table (per layer, manifest order)
        let shapes = [(d, d), (d, d), (d, d), (d, d), (f, d), (f, d), (d, f)];
        let mut proj = Vec::with_capacity(c.n_layers);
        let mut total_latent = 0usize;
        for li in &model.layers {
            let idxs = [li.wq, li.wk, li.wv, li.wo, li.w_gate, li.w_up, li.w_down];
            let mut ps = Vec::with_capacity(7);
            for (j, &manifest_i) in idxs.iter().enumerate() {
                let entry = model.params.entry(manifest_i);
                let (n, k) = shapes[j];
                if entry.shape.iter().product::<usize>() != n * k {
                    return Err(format!(
                        "gpu-offload: projection {manifest_i} shape {:?} != ({n},{k})",
                        entry.shape
                    ));
                }
                ps.push(ProjSlot {
                    n,
                    k,
                    lat_off: total_latent,
                    grad_off: entry.offset,
                });
                total_latent += n * k;
            }
            proj.push(ps);
        }

        let stream_field = stream.clone();
        let mk_pin = |len: usize| {
            PinnedHostBuffer::<f32>::zeroed(&ctx, len).map_err(|e| format!("pinned: {e}"))
        };
        let mk_dev = |len: usize| -> Result<Arc<Tensor<f32>>, String> {
            Ok(Arc::new(
                api::zeros::<f32>(&[len])
                    .sync_on(&stream)
                    .map_err(|e| format!("dev alloc: {e}"))?,
            ))
        };
        let codes_dev = Arc::new(
            api::zeros::<i8>(&[total_latent])
                .sync_on(&stream)
                .map_err(|e| format!("dev codes: {e}"))?,
        );
        let off = GpuOffload {
            stream: stream_field,
            tern,
            terns,
            rung4,
            seqs,
            tokens,
            d,
            f,
            v,
            heads,
            hd,
            graphs: None,
            steps: 0,
            proj,
            gain_off,
            final_gain_off,
            latents_pin: mk_pin(total_latent)?,
            latents_dev: mk_dev(total_latent)?,
            codes_dev,
            scales_dev: mk_dev(c.n_layers * 7)?,
            scales_pin: mk_pin(c.n_layers * 7)?,
            dl_dev: mk_dev(total_latent)?,
            dl_pin: mk_pin(total_latent)?,
            gains_pin: mk_pin(gains_len)?,
            gains_dev: mk_dev(gains_len)?,
            x_pin: mk_pin(tokens * d)?,
            x_in_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            normed1_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            qkv_dev: mk_dev(3 * tokens * d)?,
            qkv_pin: mk_pin(3 * tokens * d)?,
            attn_raw_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            n_o_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            wo_out_dev: mk_dev(tokens * d)?,
            wo_out_pin: mk_pin(tokens * d)?,
            x_attn_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            normed2_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            gu_dev: (0..c.n_layers)
                .map(|_| mk_dev(2 * tokens * f))
                .collect::<Result<Vec<_>, _>>()?,
            h_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * f))
                .collect::<Result<Vec<_>, _>>()?,
            n_d_dev: (0..c.n_layers)
                .map(|_| mk_dev(tokens * f))
                .collect::<Result<Vec<_>, _>>()?,
            down_out_dev: mk_dev(tokens * d)?,
            down_out_pin: mk_pin(tokens * d)?,
            x_final_dev: mk_dev(tokens * d)?,
            normed_f_dev: mk_dev(tokens * d)?,
            w_lm_pin: mk_pin(v * d)?,
            w_lm_dev: mk_dev(v * d)?,
            lm_dw_pin: mk_pin(v * d)?,
            lm_dw_dev: mk_dev(v * d)?,
            logits_pin: mk_pin(tokens * v)?,
            logits_dev: mk_dev(tokens * v)?,
            ce_target_pin: mk_pin(tokens)?,
            ce_target_dev: mk_dev(tokens)?,
            ce_delta_pin: mk_pin(tokens * v)?,
            ce_delta_dev: mk_dev(tokens * v)?,
            ce_loss_pin: mk_pin(tokens)?,
            ce_loss_dev: mk_dev(tokens)?,
            d_logits_dev: mk_dev(tokens * v)?,
            dx_dev: mk_dev(tokens * d.max(f))?,
            dw_dev: mk_dev(tokens * d.max(f))?,
            dx_pin: mk_pin(tokens * d.max(f))?,
            dw_pin: mk_pin(tokens * d.max(f))?,
            dn_pin: mk_pin(tokens * d.max(f))?,
            dn_dev: mk_dev(tokens * d.max(f))?,
            d_resid_pin: mk_pin(tokens * d)?,
            d_resid_dev: mk_dev(tokens * d)?,
            d_nd_dev: mk_dev(tokens * f)?,
            dgu_dev: mk_dev(2 * tokens * f)?,
            dgx_ux_dev: mk_dev(2 * tokens * d)?,
            dgx_ux_pin: mk_pin(2 * tokens * d)?,
            d_xattn_pin: mk_pin(tokens * d)?,
            d_xattn_dev: mk_dev(tokens * d)?,
            d_no_dev: mk_dev(tokens * d)?,
            dqv_dev: mk_dev(3 * tokens * d)?,
            dqv_pin: mk_pin(3 * tokens * d)?,
            dqx_dev: mk_dev(3 * tokens * d)?,
            dqx_pin: mk_pin(3 * tokens * d)?,
        };
        // every construction zeroing is main-stream stream-ordered and
        // never host-synced; the side streams' first-step H2D must not
        // race it (the one cross-stream edge the overlap introduces —
        // removed here, so every later launch order is provable)
        stream
            .context()
            .synchronize()
            .map_err(|e| format!("ctor sync: {e}"))?;
        Ok(off)
    }

    fn h2d(&self, dev: &Arc<Tensor<f32>>, pin: &PinnedHostBuffer<f32>) {
        h2d(&self.stream, dev, pin);
    }

    /// One rmsnorm forward launch, ENQUEUED ASYNC (the whole-step L-B
    /// sweep): `out` rows × `width` over the device-resident `x`, the
    /// gain at `gain_off` (the G11-gated kernel — bit-identical to the
    /// production CPU rmsnorm). Same-stream FIFO order + struct-owned
    /// buffers + the d2h joins = the `async_on` contract (dashi #4, the
    /// sweep's design note).
    fn rms_fwd(
        &self,
        out: &Arc<Tensor<f32>>,
        x: &Arc<Tensor<f32>>,
        gain_off: usize,
        rows: usize,
        width: usize,
    ) {
        let w = Arc::new(slot_view_f32(&self.gains_dev, gain_off, width));
        // SAFETY: whole-step dependency analysis (dashi #4): FIFO
        // same-stream order, struct-owned buffers, d2h joins at every
        // host-consumption site.
        unsafe {
            self.rung4
                .rmsnorm_forward_async_on(out, x, &w, rows, width, EPS)
        }
        .expect("offload rmsnorm fwd");
    }

    /// One rmsnorm backward launch into the shared row buffers
    /// (`dx_dev`/`dw_dev`), ENQUEUED ASYNC (the whole-step L-B sweep);
    /// the caller D2Hs and consumes them before the next site's launch.
    /// Same contract as [`Self::rms_fwd`].
    fn rms_bwd(
        &self,
        x: &Arc<Tensor<f32>>,
        gain_off: usize,
        d_out: &Arc<Tensor<f32>>,
        rows: usize,
        width: usize,
    ) {
        let w = Arc::new(slot_view_f32(&self.gains_dev, gain_off, width));
        // SAFETY: whole-step dependency analysis (dashi #4): FIFO
        // same-stream order, struct-owned buffers, d2h joins at every
        // host-consumption site.
        unsafe {
            self.rung4.rmsnorm_backward_async_on(
                &self.dx_dev,
                &self.dw_dev,
                x,
                &w,
                d_out,
                rows,
                width,
                EPS,
            )
        }
        .expect("offload rmsnorm bwd");
    }

    /// The pinned-pointer table for the window bodies (the graph class):
    /// one extraction per step, used by the eager window calls and the
    /// capture closures alike.
    fn pin_ptrs(&mut self) -> PinPtrs {
        let latents = self.latents_pin.as_ptr();
        let scales = self.scales_pin.as_mut_ptr();
        let x = self.x_pin.as_ptr();
        let qkv = self.qkv_pin.as_mut_ptr();
        let w_lm = self.w_lm_pin.as_ptr();
        let lm_dw = self.lm_dw_pin.as_mut_ptr();
        let logits = self.logits_pin.as_mut_ptr();
        let ce_target = self.ce_target_pin.as_ptr();
        let ce_delta = self.ce_delta_pin.as_ptr();
        let ce_loss = self.ce_loss_pin.as_mut_ptr();
        let dx = self.dx_pin.as_mut_ptr();
        let dw = self.dw_pin.as_mut_ptr();
        let dn = self.dn_pin.as_ptr();
        let dgx_ux = self.dgx_ux_pin.as_mut_ptr();
        let dqx = self.dqx_pin.as_mut_ptr();
        PinPtrs {
            latents,
            scales,
            x,
            qkv,
            w_lm,
            lm_dw,
            logits,
            ce_target,
            ce_delta,
            ce_loss,
            dx,
            dw,
            dn,
            dgx_ux,
            dqx,
        }
    }

    /// The capture-safe window bodies — each is the EXACT op sequence of
    /// the step at that point (the L-B sweep's FIFO order, unchanged),
    /// factored so the capture closures and the eager fallback issue the
    /// SAME code. Runtime scalars: construction constants only (the
    /// census on #4); per-step data flows through memory — the pinned
    /// buffers (`pins`) or the device-resident tensors.

    /// One phase-0 chain: H2D latent slice → ternarize (P1+P2) → D2H
    /// scale slot, on the chain's OWN side stream (the absmean overlap).
    fn win_chain(&self, s: usize, pins: &PinPtrs) {
        let (l, j) = (s / 7, s % 7);
        let p = &self.proj[l][j];
        let len = p.n * p.k;
        let stream = self.terns[s].stream();
        let scale_view = slot_view_f32(&self.scales_dev, s, 1);
        let codes_view = slot_view_i8(&self.codes_dev, p.lat_off, len);
        let lat_view = Arc::new(slot_view_f32(&self.latents_dev, p.lat_off, len));
        // SAFETY: the graph-class replay contract = the async sweep's
        // contract (struct-owned buffers, FIFO, the step's joins).
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                lat_view.device_pointer().cu_deviceptr(),
                pins.latents.wrapping_add(p.lat_off),
                len,
                stream,
            )
        }
        .expect("offload H2D latent slice");
        // SAFETY: same contract.
        unsafe {
            self.terns[s].ternarize_wide_async_on(
                stream,
                &scale_view,
                &codes_view,
                &lat_view,
                len,
                W,
            )
        }
        .expect("offload ternarize");
        // SAFETY: same contract.
        unsafe {
            cuda_core::memcpy_dtoh_async::<f32>(
                pins.scales.wrapping_add(s),
                scale_view.device_pointer().cu_deviceptr(),
                1,
                stream,
            )
        }
        .expect("offload D2H scale slot");
    }

    /// Forward, per layer: H2D x_in + the attn_norm rmsnorm.
    fn win_fa(&self, l: usize, pins: &PinPtrs) {
        h2d_ptr(
            &self.stream,
            &self.x_in_dev[l],
            pins.x,
            self.tokens * self.d,
        );
        self.rms_fwd(
            &self.normed1_dev[l],
            &self.x_in_dev[l],
            self.gain_off[l][0],
            self.tokens,
            self.d,
        );
    }

    /// Forward, per layer: batched attention + the qkv readback (no
    /// join — it rides the wo_out join) + the attn_sub rmsnorm.
    fn win_fb(&self, l: usize, pins: &PinPtrs) {
        let (tokens, d) = (self.tokens, self.d);
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.rung4.attention_forward_batched_async_on(
                &self.attn_raw_dev[l],
                &Arc::new(slot_view_f32(&self.qkv_dev, 0, tokens * d)),
                &Arc::new(slot_view_f32(&self.qkv_dev, tokens * d, tokens * d)),
                &Arc::new(slot_view_f32(&self.qkv_dev, 2 * tokens * d, tokens * d)),
                self.seqs,
                SEQ,
                self.heads,
                self.hd,
                d,
            )
        }
        .expect("offload attention fwd");
        d2h_ptr(&self.stream, pins.qkv, &self.qkv_dev, 3 * tokens * d);
        self.rms_fwd(
            &self.n_o_dev[l],
            &self.attn_raw_dev[l],
            self.gain_off[l][2],
            tokens,
            d,
        );
    }

    /// Forward, per layer: H2D x_attn + the ffn_norm rmsnorm.
    fn win_fc(&self, l: usize, pins: &PinPtrs) {
        h2d_ptr(
            &self.stream,
            &self.x_attn_dev[l],
            pins.x,
            self.tokens * self.d,
        );
        self.rms_fwd(
            &self.normed2_dev[l],
            &self.x_attn_dev[l],
            self.gain_off[l][1],
            self.tokens,
            self.d,
        );
    }

    /// Forward, per layer: the silu-glu forward + the ffn_sub rmsnorm.
    fn win_fd(&self, l: usize) {
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.rung4.silu_glu_forward_wide_async_on(
                &self.h_dev[l],
                &self.gu_dev[l],
                self.tokens * self.f,
                W,
            )
        }
        .expect("offload silu-glu fwd");
        self.rms_fwd(
            &self.n_d_dev[l],
            &self.h_dev[l],
            self.gain_off[l][3],
            self.tokens,
            self.f,
        );
    }

    /// Head forward: H2D x_final + final rmsnorm + H2D w_lm + lm_head
    /// GEMV + the logits D2H (the join's read).
    fn win_hf(&self, pins: &PinPtrs) {
        h2d_ptr(
            &self.stream,
            &self.x_final_dev,
            pins.x,
            self.tokens * self.d,
        );
        self.rms_fwd(
            &self.normed_f_dev,
            &self.x_final_dev,
            self.final_gain_off,
            self.tokens,
            self.d,
        );
        h2d_ptr(&self.stream, &self.w_lm_dev, pins.w_lm, self.v * self.d);
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.rung4.lm_head_forward_wide_async_on(
                &self.logits_dev,
                &self.normed_f_dev,
                &self.w_lm_dev,
                self.tokens,
                self.v,
                self.d,
                W,
            )
        }
        .expect("offload lm fwd");
        d2h_ptr(
            &self.stream,
            pins.logits,
            &self.logits_dev,
            self.tokens * self.v,
        );
    }

    /// CE forward: H2D the host-staged target rows + the bitexact CE +
    /// the per-row loss D2H.
    fn win_cf(&self, pins: &PinPtrs) {
        h2d_ptr(
            &self.stream,
            &self.ce_target_dev,
            pins.ce_target,
            self.tokens,
        );
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.rung4.softmax_ce_forward_bitexact_async_on(
                &self.ce_loss_dev,
                &self.logits_dev,
                &self.ce_target_dev,
                self.tokens,
                self.v,
            )
        }
        .expect("offload ce fwd");
        d2h_ptr(&self.stream, pins.ce_loss, &self.ce_loss_dev, self.tokens);
    }

    /// Head backward: H2D the one-hot delta + CE bwd (the one baked
    /// per-run scalar `d_ce`, asserted per step by the caller) + lm_head
    /// dx/dw + the final-norm rmsnorm backward + the three D2H reads the
    /// head gains loops consume.
    fn win_hb(&self, d_ce: f32, pins: &PinPtrs) {
        h2d_ptr(
            &self.stream,
            &self.ce_delta_dev,
            pins.ce_delta,
            self.tokens * self.v,
        );
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.rung4.softmax_ce_backward_bitexact_async_on(
                &self.d_logits_dev,
                &self.logits_dev,
                &self.ce_delta_dev,
                d_ce,
                self.tokens,
                self.v,
            )
        }
        .expect("offload ce bwd");
        // SAFETY: same contract.
        unsafe {
            self.rung4.lm_head_dx_wide_async_on(
                &self.dn_dev,
                &self.w_lm_dev,
                &self.d_logits_dev,
                self.tokens,
                self.v,
                self.d,
                W,
            )
        }
        .expect("offload lm dx");
        // SAFETY: same contract.
        unsafe {
            self.rung4.lm_head_dw_segmented_wide_async_on(
                &self.lm_dw_dev,
                &self.d_logits_dev,
                &self.normed_f_dev,
                self.tokens,
                self.v,
                self.d,
                SEQ,
                W,
            )
        }
        .expect("offload lm dw");
        self.rms_bwd(
            &self.x_final_dev,
            self.final_gain_off,
            &self.dn_dev,
            self.tokens,
            self.d,
        );
        d2h_ptr(&self.stream, pins.dx, &self.dx_dev, self.tokens * self.d);
        d2h_ptr(&self.stream, pins.dw, &self.dw_dev, self.tokens * self.d);
        d2h_ptr(&self.stream, pins.lm_dw, &self.lm_dw_dev, self.v * self.d);
    }

    /// Backward, per layer: the down STE + ffn_sub rmsnorm backward +
    /// the dw D2H + the silu-glu backward (one join covers the fsub
    /// loop and the dgx readback — the L-B hoist, unchanged).
    fn win_ba(&self, l: usize, pins: &PinPtrs) {
        let p_down = &self.proj[l][6];
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.tern.ste_grad_segmented_wide_async_on(
                &slot_view_f32(&self.dl_dev, p_down.lat_off, p_down.n * p_down.k),
                &self.d_resid_dev,
                &self.n_d_dev[l],
                self.tokens,
                p_down.n,
                p_down.k,
                SEQ,
                W,
            )
        }
        .expect("offload down ste");
        self.rms_bwd(
            &self.h_dev[l],
            self.gain_off[l][3],
            &self.d_nd_dev,
            self.tokens,
            self.f,
        );
        d2h_ptr(&self.stream, pins.dw, &self.dw_dev, self.tokens * self.f);
        // SAFETY: same contract.
        unsafe {
            self.rung4.silu_glu_backward_wide_async_on(
                &self.dgu_dev,
                &self.gu_dev[l],
                &self.dx_dev,
                self.tokens * self.f,
                W,
            )
        }
        .expect("offload silu-glu bwd");
    }

    /// Backward, per layer: the up STE + the dgx_ux readback.
    fn win_bb(&self, l: usize, pins: &PinPtrs) {
        let (tokens, d, f) = (self.tokens, self.d, self.f);
        let p_up = &self.proj[l][5];
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.tern.ste_grad_segmented_wide_async_on(
                &slot_view_f32(&self.dl_dev, p_up.lat_off, p_up.n * p_up.k),
                &Arc::new(slot_view_f32(&self.dgu_dev, tokens * f, tokens * f)),
                &self.normed2_dev[l],
                tokens,
                p_up.n,
                p_up.k,
                SEQ,
                W,
            )
        }
        .expect("offload gate/up ste");
        d2h_ptr(&self.stream, pins.dgx_ux, &self.dgx_ux_dev, 2 * tokens * d);
    }

    /// Backward, per layer: H2D the staged d_normed2 + the ffn_norm
    /// rmsnorm backward + the dx/dw pair readback (one join).
    fn win_bc(&self, l: usize, pins: &PinPtrs) {
        h2d_ptr(&self.stream, &self.dn_dev, pins.dn, self.tokens * self.d);
        self.rms_bwd(
            &self.x_attn_dev[l],
            self.gain_off[l][1],
            &self.dn_dev,
            self.tokens,
            self.d,
        );
        d2h_ptr(&self.stream, pins.dx, &self.dx_dev, self.tokens * self.d);
        d2h_ptr(&self.stream, pins.dw, &self.dw_dev, self.tokens * self.d);
    }

    /// Backward, per layer: the wo STE + the attn_sub rmsnorm backward
    /// (the hoisted ffn_norm gains loop runs on the host while this
    /// replays — the overlap, unchanged).
    fn win_bd(&self, l: usize) {
        let p_wo = &self.proj[l][3];
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.tern.ste_grad_segmented_wide_async_on(
                &slot_view_f32(&self.dl_dev, p_wo.lat_off, p_wo.n * p_wo.k),
                &self.d_xattn_dev,
                &self.n_o_dev[l],
                self.tokens,
                p_wo.n,
                p_wo.k,
                SEQ,
                W,
            )
        }
        .expect("offload wo ste");
        self.rms_bwd(
            &self.attn_raw_dev[l],
            self.gain_off[l][2],
            &self.d_no_dev,
            self.tokens,
            self.d,
        );
    }

    /// Backward, per layer: the v STE + the dqx readback (the q/k STEs
    /// stay eager — single-op runs between the capture-unsafe
    /// transposes).
    fn win_be(&self, l: usize, pins: &PinPtrs) {
        let (tokens, d) = (self.tokens, self.d);
        let p_v = &self.proj[l][2];
        // SAFETY: the graph-class replay contract = the async sweep's.
        unsafe {
            self.tern.ste_grad_segmented_wide_async_on(
                &slot_view_f32(&self.dl_dev, p_v.lat_off, p_v.n * p_v.k),
                &Arc::new(slot_view_f32(&self.dqv_dev, 2 * tokens * d, tokens * d)),
                &self.normed1_dev[l],
                tokens,
                p_v.n,
                p_v.k,
                SEQ,
                W,
            )
        }
        .expect("offload qkv ste");
        d2h_ptr(&self.stream, pins.dqx, &self.dqx_dev, 3 * tokens * d);
    }

    /// Backward, per layer: H2D the staged d_normed1 + the attn_norm
    /// rmsnorm backward + the dx/dw pair readback (one join).
    fn win_bf(&self, l: usize, pins: &PinPtrs) {
        h2d_ptr(&self.stream, &self.dn_dev, pins.dn, self.tokens * self.d);
        self.rms_bwd(
            &self.x_in_dev[l],
            self.gain_off[l][0],
            &self.dn_dev,
            self.tokens,
            self.d,
        );
        d2h_ptr(&self.stream, pins.dx, &self.dx_dev, self.tokens * self.d);
        d2h_ptr(&self.stream, pins.dw, &self.dw_dev, self.tokens * self.d);
    }

    /// Replay a captured window graph: async on its own stream, no
    /// per-graph sync — the step's joins (the 21 context syncs) are
    /// unchanged and own every completion.
    fn replay(graph: &CudaGraph<()>, stream: &Arc<cuda_core::Stream>) {
        // SAFETY: the graph-class contract — struct-owned buffers (the
        // baked pointers never dangle), single-threaded issuer, FIFO
        // within the stream, the 21 joins; the caller asserted the
        // baked scalars' invariants (dashi #4, the design note).
        unsafe { graph.launch().async_on(stream) }.expect("offload graph replay");
    }

    /// The one-time capture sweep (step 2's start, after the step-1
    /// eager warm-up): record the measured-winner graphs — the phase-0
    /// mega-graph and the hb window — sequentially, with nothing else
    /// in flight (the step-1 tail drained). Any failure returns None —
    /// the eager fallback, permanently (fail-closed; the eager path IS
    /// the pre-graph step, bit-identical).
    fn capture_graphs(&mut self, d_ce: f32) -> Option<Box<OffloadGraphs>> {
        let pins = self.pin_ptrs();
        let this = &*self;
        let ctx = this.stream.context();
        let fork_ev = ctx.new_event().ok()?;
        let join_evs: Vec<cuda_core::Event> = (0..this.terns.len())
            .map(|_| ctx.new_event().ok())
            .collect::<Option<Vec<_>>>()?;
        let n_chains = this.terns.len();
        // the phase-0 fork/join: the fork event on the main stream, each
        // chain waits it then records its own join event, the main
        // stream waits every join — the standard cross-stream capture
        // pattern; at replay ONE cuGraphLaunch executes the whole
        // overlapped fan (the chains stay concurrent — the only edges
        // are fork→chain→join)
        let phase0 = CudaGraph::scope(&this.stream, |_| {
            fork_ev.record(&this.stream)?;
            for s in 0..n_chains {
                let stream = this.terns[s].stream();
                stream.wait(&fork_ev)?;
                this.win_chain(s, &pins);
                join_evs[s].record(stream)?;
            }
            for ev in &join_evs {
                this.stream.wait(ev)?;
            }
            Ok(())
        })
        .ok()?;
        let hb = CudaGraph::scope(&this.stream, |_| {
            this.win_hb(d_ce, &pins);
            Ok(())
        })
        .ok()?;
        Some(Box::new(OffloadGraphs {
            d_ce,
            phase0,
            fork_ev,
            join_evs,
            hb,
        }))
    }

    /// The graph-class state for the battery's anti-vacuity arm: true
    /// iff the capture sweep succeeded and the replay path is live (a
    /// gate that never engaged must fail the battery, not pass it).
    pub fn capture_active(&self) -> bool {
        self.graphs.is_some()
    }

    /// The batched step: `seqs_tokens` holds `self.seqs` sequences of
    /// `SEQ` tokens each (the grokking harness's draw order). One
    /// forward + backward per the production op sequence, the ternary
    /// class on GPU. Returns `(batch_loss_sum, batch_grads)` — the loss
    /// summed sequences ascending, the gradients accumulated in the
    /// harness's own per-sequence grouping. Panics never: construction
    /// validated every shape; the batch asserts match the harness's own.
    #[allow(clippy::too_many_lines)]
    pub fn batch_step(
        &mut self,
        model: &TinyModel,
        seqs_tokens: &[Vec<u32>],
        d_loss: f32,
    ) -> (f32, Vec<f32>) {
        assert_eq!(
            seqs_tokens.len(),
            self.seqs,
            "batch size changed after construction"
        );
        let c = model.config();
        let (d, f) = (c.d_model, c.d_ff);
        let (hd, heads) = (d / c.n_heads, c.n_heads);
        let (seq, tokens) = (SEQ, self.tokens);
        let v = c.vocab;
        let positions = seq - 1;
        let n_params = model.params.param_count();
        assert_eq!(
            (d, f, v, heads),
            (self.d, self.f, self.v, self.heads),
            "model shape changed after construction"
        );
        let d_ce = d_loss / positions as f32;

        // the graph class (dashi #4 lever 1): step 1 runs eager (the
        // warm-up that pays the cutile JIT); at step 2's start the
        // capture sweep records every capture-safe window ONCE; steps
        // 2+ replay. A capture failure degrades to the eager path
        // permanently — fail-closed, never retried per step.
        if self.graphs.is_none() && self.steps == 1 {
            match self.capture_graphs(d_ce) {
                Some(g) => self.graphs = Some(g),
                None => eprintln!(
                    "dashi gpu-offload: graph capture FAILED — eager fallback for the run (recorded, not retried)"
                ),
            }
        }
        if let Some(g) = self.graphs.as_ref() {
            assert_eq!(
                d_ce.to_bits(),
                g.d_ce.to_bits(),
                "d_ce changed after capture — the baked CE scalar diverged"
            );
        }
        let pins = self.pin_ptrs();
        self.steps += 1;

        let mut tokens_flat: Vec<u32> = Vec::with_capacity(tokens);
        for s in seqs_tokens {
            assert_eq!(s.len(), seq, "sequence length changed after construction");
            tokens_flat.extend_from_slice(s);
        }

        // ---- phase 0: quantize ONCE per step (the 64× kill), OVERLAPPED
        // (the absmean overlap round): the 14 chains (l, j) are
        // data-independent — disjoint latent/scale/codes slots, no
        // atomics, no cross-launch reads (the dependency analysis on
        // #4) — so each runs on its OWN side stream: H2D of the latent
        // slice → P1 → P2 → D2H of the 1-element scale slot. The
        // grid=1 P1 bodies (one warp, the serial-chain-is-the-spec
        // class) overlap instead of stream-serializing; the gains
        // upload rides the main stream concurrently (disjoint bytes),
        // and the context sync below — the host scale read the
        // forward's launch scalars need — is the single join (the
        // step's sync count before the scalars is unchanged at 1).
        for (l, ps) in self.proj.iter().enumerate() {
            let idxs = model.layers[l].idxs();
            for (j, p) in ps.iter().enumerate() {
                let latent = model.params.view_at(idxs[j]);
                self.latents_pin.as_mut_slice()[p.lat_off..p.lat_off + latent.len()]
                    .copy_from_slice(latent);
            }
        }
        match self.graphs.as_ref() {
            Some(g) => Self::replay(&g.phase0, &self.stream),
            None => {
                for l in 0..self.proj.len() {
                    for s in l * 7..l * 7 + 7 {
                        self.win_chain(s, &pins);
                    }
                }
            }
        }

        // the rmsnorm gains: fixed within the step, ONE upload for every
        // stage's launch (the optimizer updates params between steps) —
        // issued while the side streams still run (the host fill and
        // the main-stream copy overlap the quantize chains)
        {
            let g = self.gains_pin.as_mut_slice();
            for l in 0..c.n_layers {
                let li = &model.layers[l];
                let base = self.gain_off[l][0];
                g[base..base + d].copy_from_slice(model.params.view_at(li.attn_norm));
                g[base + d..base + 2 * d].copy_from_slice(model.params.view_at(li.ffn_norm));
                let i_asub = li
                    .attn_sub_norm
                    .expect("ternary model carries attn_sub_norm");
                g[base + 2 * d..base + 3 * d].copy_from_slice(model.params.view_at(i_asub));
                let i_fsub = li.ffn_sub_norm.expect("ternary model carries ffn_sub_norm");
                g[base + 3 * d..base + 3 * d + f].copy_from_slice(model.params.view_at(i_fsub));
            }
            let fb = self.final_gain_off;
            g[fb..fb + d].copy_from_slice(model.params.view_at(model.final_norm));
            self.h2d(&self.gains_dev, &self.gains_pin);
        }

        // the join: after the context-wide sync every chain's scale
        // slot is host-visible and every stream is drained — the
        // main-stream forward launches that read codes/scales are
        // naturally ordered
        self.stream.context().synchronize().expect("offload sync");
        let scales: Vec<f32> = self.scales_pin.as_slice().to_vec();

        // ---- forward: stage-synchronized over the flat batch ----------
        let mut x = vec![0.0f32; tokens * d];
        embedding_forward(
            &tokens_flat,
            model.params.view_at(model.tok_emb),
            v,
            d,
            &mut x,
        );

        // host caches the backward needs (the STE x-operands and the
        // rmsnorm x-operands stay device)
        struct HostLayer {
            q: Vec<f32>,
            k: Vec<f32>,
            v_: Vec<f32>,
        }
        let mut host_layers: Vec<HostLayer> = Vec::with_capacity(c.n_layers);

        for l in 0..c.n_layers {
            let ps = &self.proj[l];
            // normed1: x → device (resident for the backward's attn_norm
            // site) → ONE rmsnorm launch (resident for the STE)
            self.x_pin.as_mut_slice().copy_from_slice(&x);
            self.win_fa(l, &pins);
            // q/k/v: three launches into the qkv slots (capture-UNSAFE:
            // the per-step scale arrives as a launch scalar — the census
            // on #4; stays eager)
            for j in 0..3 {
                let p = &ps[j];
                let out_view = slot_view_f32(&self.qkv_dev, j * tokens * d, tokens * d);
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site.
                unsafe {
                    self.tern.accumulate_batched_wide_async_on(
                        &out_view,
                        &self.normed1_dev[l],
                        &Arc::new(slot_view_i8(&self.codes_dev, p.lat_off, p.n * p.k)),
                        scales[l * 7 + j],
                        tokens,
                        p.n,
                        p.k,
                        W,
                    )
                }
                .expect("offload qkv fwd");
            }
            // attention + the qkv readback (no join — it rides the
            // wo_out join) + the attn_sub rmsnorm: the fb window
            self.win_fb(l, &pins);

            // attn sub-norm → n_o → wo → residual (resident n_o for the
            // STE; the rmsnorm launch reads attn_raw device-side)
            let p_wo = &ps[3];
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.tern.accumulate_batched_wide_async_on(
                    &slot_view_f32(&self.wo_out_dev, 0, tokens * d),
                    &self.n_o_dev[l],
                    &Arc::new(slot_view_i8(&self.codes_dev, p_wo.lat_off, p_wo.n * p_wo.k)),
                    scales[l * 7 + 3],
                    tokens,
                    p_wo.n,
                    p_wo.k,
                    W,
                )
            }
            .expect("offload wo fwd");
            d2h_nowait(&self.stream, &mut self.wo_out_pin, &self.wo_out_dev);
            sync_ctx(&self.stream);
            let q = self.qkv_pin.as_slice()[0..tokens * d].to_vec();
            let k = self.qkv_pin.as_slice()[tokens * d..2 * tokens * d].to_vec();
            let v_ = self.qkv_pin.as_slice()[2 * tokens * d..3 * tokens * d].to_vec();
            let mut x_attn = x.clone();
            for ti in 0..tokens {
                for e in 0..d {
                    x_attn[ti * d + e] =
                        x_attn[ti * d + e] + self.wo_out_pin.as_slice()[ti * d + e];
                }
            }

            // normed2 → gate/up → silu-glu → sub-norm → down → residual
            // (x_attn device-resident for the backward's ffn_norm site)
            self.x_pin.as_mut_slice().copy_from_slice(&x_attn);
            self.win_fc(l, &pins);
            for j in 0..2 {
                let p = &ps[4 + j];
                let out_view = slot_view_f32(&self.gu_dev[l], j * tokens * f, tokens * f);
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site.
                unsafe {
                    self.tern.accumulate_batched_wide_async_on(
                        &out_view,
                        &self.normed2_dev[l],
                        &Arc::new(slot_view_i8(&self.codes_dev, p.lat_off, p.n * p.k)),
                        scales[l * 7 + 4 + j],
                        tokens,
                        p.n,
                        p.k,
                        W,
                    )
                }
                .expect("offload gate/up fwd");
            }
            // silu-glu ON GPU (the silu-glu rung): gu stays
            // device-resident (the backward's glu kernel re-reads it),
            // h written device-side — the gu D2H / CPU silu-glu / h H2D
            // crossings die; the bitexact exp class, identical to the
            // CPU companion per GL1 — then h → the ffn_sub rmsnorm into
            // the n_d STE operand: the fd window
            self.win_fd(l);
            let p_down = &ps[6];
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.tern.accumulate_batched_wide_async_on(
                    &slot_view_f32(&self.down_out_dev, 0, tokens * d),
                    &self.n_d_dev[l],
                    &Arc::new(slot_view_i8(
                        &self.codes_dev,
                        p_down.lat_off,
                        p_down.n * p_down.k,
                    )),
                    scales[l * 7 + 6],
                    tokens,
                    p_down.n,
                    p_down.k,
                    W,
                )
            }
            .expect("offload down fwd");
            d2h_nowait(&self.stream, &mut self.down_out_pin, &self.down_out_dev);
            sync_ctx(&self.stream);
            let mut x_out = x_attn.clone();
            for ti in 0..tokens {
                for e in 0..d {
                    x_out[ti * d + e] =
                        x_out[ti * d + e] + self.down_out_pin.as_slice()[ti * d + e];
                }
            }

            host_layers.push(HostLayer { q, k, v_ });
            x = x_out;
        }

        // final norm + lm_head (the lm_head rung: the GEMV joins the
        // offload — w_lm up once per step, logits device-resident for
        // the CE launch, ONE D2H for the target staging; normed_f
        // NEVER crosses — the backward's d_w kernel reads it
        // device-side); x_final device-resident for the backward's
        // final-norm site. The hf window: [H2D x_final, rms normed_f,
        // H2D w_lm, lm fwd, D2H logits] — the pin fills hoisted to the
        // window start (the join above drained both pins' previous
        // readers; the w_lm fill's ~5 μs against rms normed_f is the
        // recorded lost micro-overlap)
        self.x_pin.as_mut_slice().copy_from_slice(&x);
        self.w_lm_pin
            .as_mut_slice()
            .copy_from_slice(model.params.view_at(model.lm_head));
        self.win_hf(&pins);
        sync_ctx(&self.stream);

        // per-sequence losses: ONE softmax-CE launch over all token rows
        // (the bitexact exp+ln class — the identity seam; the position-3
        // rows compute against a zeroed target row and stay unread),
        // summed per sequence positions-ascending, divided once, summed
        // sequences ascending — the harness's own forms. The cf window:
        // [H2D ce_target, CE fwd, D2H ce_loss]
        {
            let tp = self.ce_target_pin.as_mut_slice();
            let lg = self.logits_pin.as_slice();
            for ti in 0..tokens - 1 {
                let tgt = tokens_flat[ti + 1] as usize;
                tp[ti] = lg[ti * v + tgt];
            }
            tp[tokens - 1] = 0.0;
        }
        self.win_cf(&pins);
        sync_ctx(&self.stream);
        let mut batch_loss_sum = 0.0f32;
        for s in 0..self.seqs {
            let mut total = 0.0f32;
            for t in 0..positions {
                total += self.ce_loss_pin.as_slice()[s * seq + t];
            }
            let loss = total / positions as f32;
            batch_loss_sum += loss;
        }

        // ---- backward -------------------------------------------------
        let mut grads = vec![0.0f32; n_params];
        let off_lm = model.params.entry(model.lm_head).offset;
        let off_final = model.params.entry(model.final_norm).offset;
        let emb = model.params.entry(model.tok_emb);

        // head + embedding: per-sequence (the CPU-contributed ranges
        // grouped exactly like the harness's per-seq grads buffers).
        // The lm_head chain is now TWO GPU launches reading the CE
        // backward's device-resident d_logits (no D2H round trip):
        // d_x writes dn_dev device-side (the position-3 rows are
        // computed-but-unread — the CE kernels' own class; the
        // accumulation loops below read only the visited rows), and
        // d_w is the SEGMENTED two-level accumulation — the kernel
        // reproduces the harness's exact (s, t) chain from 0 with the
        // t bound at positions, so the copy into the disjoint range is
        // bit-equivalent to the s-ascending adds (the STE argument).
        // The final RMSNorm backward runs as ONE launch over all token
        // rows reading dn_dev device-side. The hb window: [H2D
        // ce_delta, CE bwd, lm dx, lm dw, rms_bwd final, D2H dx, D2H
        // dw, D2H lm_dw] — d_ce is the one baked per-run scalar
        // (asserted at every step above).
        let mut d_resid = vec![0.0f32; tokens * d];
        {
            // the CE backward: ONE GPU launch (grid rows·v, the one-hot
            // delta host-staged; the position-3 rows computed but
            // unread) — d_logits stays DEVICE-RESIDENT for the lm_head
            // launches
            {
                let dp = self.ce_delta_pin.as_mut_slice();
                for e in dp.iter_mut() {
                    *e = 0.0;
                }
                for ti in 0..tokens - 1 {
                    dp[ti * v + tokens_flat[ti + 1] as usize] = 1.0;
                }
            }
            match self.graphs.as_ref() {
                Some(g) => Self::replay(&g.hb, &self.stream),
                None => self.win_hb(d_ce, &pins),
            }
            // the three head-backward reads share ONE join (the L-B
            // sweep): the dx/dw row pair and the lm_dw batched read are
            // all consumed by the host loops below
            sync_ctx(&self.stream);
            let mut final_scratch = vec![0.0f32; d];
            for s in 0..self.seqs {
                for e in final_scratch.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..positions {
                    let ti = s * seq + t;
                    for e in 0..d {
                        final_scratch[e] += self.dw_pin.as_slice()[ti * d + e];
                    }
                    d_resid[ti * d..(ti + 1) * d]
                        .copy_from_slice(&self.dx_pin.as_slice()[ti * d..(ti + 1) * d]);
                }
                for e in 0..d {
                    grads[off_final + e] += final_scratch[e];
                }
            }
            // the lm_head d_w: ONE batched read, copied into the
            // (disjoint) range — the kernel already computed the
            // harness's exact accumulation chain from 0
            grads[off_lm..off_lm + v * d].copy_from_slice(&self.lm_dw_pin.as_slice()[..v * d]);
        }

        // layers, LAST to FIRST — the stage-synchronized mirror of the
        // production backward, gains grouped per sequence
        for l in (0..c.n_layers).rev() {
            let hl = &host_layers[l];
            let li = &model.layers[l];
            let ps = &self.proj[l];
            let i_fsub = li.ffn_sub_norm.expect("ternary");
            let i_asub = li.attn_sub_norm.expect("ternary");
            let off_ffn_sub = model.params.entry(i_fsub).offset;
            let off_attn_sub = model.params.entry(i_asub).offset;
            let off_ffn_norm = model.params.entry(li.ffn_norm).offset;
            let off_attn_norm = model.params.entry(li.attn_norm).offset;

            // -- FFN stage: down transpose (GPU) + STE, then the per-seq
            // CPU chain through silu-glu to the gate/up transposes
            self.d_resid_pin.as_mut_slice().copy_from_slice(&d_resid);
            self.h2d(&self.d_resid_dev, &self.d_resid_pin);
            let p_down = &ps[6];
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site. Capture-UNSAFE: the per-step
            // scale arrives as a launch scalar (the census on #4).
            unsafe {
                self.tern.transpose_batched_wide_async_on(
                    &slot_view_f32(&self.d_nd_dev, 0, tokens * f),
                    &self.d_resid_dev,
                    &Arc::new(slot_view_i8(
                        &self.codes_dev,
                        p_down.lat_off,
                        p_down.n * p_down.k,
                    )),
                    scales[l * 7 + 6],
                    tokens,
                    p_down.n,
                    p_down.k,
                    W,
                )
            }
            .expect("offload down transpose");
            // the ba window: [STE down, rms ffn_sub bwd, D2H dw, silu-glu
            // bwd] — the L-B hoist rides it unchanged: the whole
            // device-side chain below the ffn_sub rmsnorm is
            // independent of the host's fsub loop (the loop reads
            // dw_pin, which nothing below touches), so ONE join covers
            // both
            self.win_ba(l, &pins);
            for j in 0..2 {
                let p = &ps[4 + j];
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site. Capture-UNSAFE
                // (the transpose: the per-step scale scalar).
                unsafe {
                    self.tern.transpose_batched_wide_async_on(
                        &slot_view_f32(&self.dgx_ux_dev, j * tokens * d, tokens * d),
                        &Arc::new(slot_view_f32(&self.dgu_dev, j * tokens * f, tokens * f)),
                        &Arc::new(slot_view_i8(&self.codes_dev, p.lat_off, p.n * p.k)),
                        scales[l * 7 + 4 + j],
                        tokens,
                        p.n,
                        p.k,
                        W,
                    )
                }
                .expect("offload gate/up transpose");
                // the STEs split by the capture boundary: the single-op
                // gate STE stays eager; the up STE joins the dgx
                // readback in the bb window (the census on #4)
                match j {
                    0 => {
                        // SAFETY: same contract; single-op run — eager.
                        unsafe {
                            self.tern.ste_grad_segmented_wide_async_on(
                                &slot_view_f32(&self.dl_dev, p.lat_off, p.n * p.k),
                                &Arc::new(slot_view_f32(&self.dgu_dev, 0, tokens * f)),
                                &self.normed2_dev[l],
                                tokens,
                                p.n,
                                p.k,
                                seq,
                                W,
                            )
                        }
                        .expect("offload gate/up ste");
                    }
                    _ => self.win_bb(l, &pins),
                }
            }
            sync_ctx(&self.stream);

            let mut fsub_scratch = vec![0.0f32; f];
            for s in 0..self.seqs {
                for e in fsub_scratch.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..seq {
                    let ti = s * seq + t;
                    for e in 0..f {
                        fsub_scratch[e] += self.dw_pin.as_slice()[ti * f + e];
                    }
                }
                for e in 0..f {
                    grads[off_ffn_sub + e] += fsub_scratch[e];
                }
            }

            // d_normed2 = dg_x + du_x (gate first — the fixed order) staged
            // per row, ffn_norm backward as ONE launch over the
            // device-resident x_attn, then the per-seq accumulation and
            // residual loops (the harness's own order). The bc window:
            // [H2D dn, rms ffn_norm bwd, D2H dx, D2H dw] — one join
            {
                let dg = self.dgx_ux_pin.as_slice();
                let dn = self.dn_pin.as_mut_slice();
                for ti in 0..tokens {
                    let dgx = &dg[ti * d..(ti + 1) * d];
                    let dux = &dg[tokens * d + ti * d..tokens * d + (ti + 1) * d];
                    for e in 0..d {
                        dn[ti * d + e] = dgx[e] + dux[e];
                    }
                }
            }
            self.win_bc(l, &pins);
            sync_ctx(&self.stream);
            // L-B sweep: the residual (d_x_attn, reads dx_pin) precedes
            // the wo chain's H2D (a true data dependency), but the
            // gains loop below reads only dw_pin — it is hoisted below
            // the wo-chain launches so its host time overlaps the GPU
            // chain. The attn_sub pair memcpys that REWRITE dx/dw_pin
            // are enqueued only after the gains loop — the pin-rewrite
            // discipline (the dependency analysis on #4).
            let mut d_x_attn = d_resid.clone();
            for ti in 0..tokens {
                for e in 0..d {
                    d_x_attn[ti * d + e] =
                        d_x_attn[ti * d + e] + self.dx_pin.as_slice()[ti * d + e];
                }
            }

            // -- attention stage: wo transpose (GPU) + STE, sub-norm
            // backward per-seq, attention backward per-seq, then the
            // q/k/v transposes + STEs
            self.d_xattn_pin.as_mut_slice().copy_from_slice(&d_x_attn);
            self.h2d(&self.d_xattn_dev, &self.d_xattn_pin);
            let p_wo = &ps[3];
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site. Capture-UNSAFE (the per-step
            // scale scalar).
            unsafe {
                self.tern.transpose_batched_wide_async_on(
                    &slot_view_f32(&self.d_no_dev, 0, tokens * d),
                    &self.d_xattn_dev,
                    &Arc::new(slot_view_i8(&self.codes_dev, p_wo.lat_off, p_wo.n * p_wo.k)),
                    scales[l * 7 + 3],
                    tokens,
                    p_wo.n,
                    p_wo.k,
                    W,
                )
            }
            .expect("offload wo transpose");
            // the bd window: [STE wo, rms attn_sub bwd] — attn_raw
            // device-resident from the forward, d_no straight off the
            // transpose output; the d_attn_raw rows come back for the
            // CPU attention backward at the pair join below
            self.win_bd(l);
            // the hoisted ffn_norm gains loop (the harness's own
            // per-seq grouping, bit-identical to the interleaved form —
            // per-element op order unchanged by the split)
            let mut fnorm_scratch = vec![0.0f32; d];
            for s in 0..self.seqs {
                for e in fnorm_scratch.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..seq {
                    let ti = s * seq + t;
                    for e in 0..d {
                        fnorm_scratch[e] += self.dw_pin.as_slice()[ti * d + e];
                    }
                }
                for e in 0..d {
                    grads[off_ffn_norm + e] += fnorm_scratch[e];
                }
            }
            d2h_len_nowait(&self.stream, &mut self.dx_pin, &self.dx_dev, tokens * d);
            d2h_len_nowait(&self.stream, &mut self.dw_pin, &self.dw_dev, tokens * d);
            sync_ctx(&self.stream);

            let mut d_attn_raw = vec![0.0f32; tokens * d];
            let mut asub_scratch = vec![0.0f32; d];
            for s in 0..self.seqs {
                for e in asub_scratch.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..seq {
                    let ti = s * seq + t;
                    for e in 0..d {
                        asub_scratch[e] += self.dw_pin.as_slice()[ti * d + e];
                    }
                    d_attn_raw[ti * d..(ti + 1) * d]
                        .copy_from_slice(&self.dx_pin.as_slice()[ti * d..(ti + 1) * d]);
                }
                for e in 0..d {
                    grads[off_attn_sub + e] += asub_scratch[e];
                }
            }

            let mut dq = vec![0.0f32; tokens * d];
            let mut dk = vec![0.0f32; tokens * d];
            let mut dv = vec![0.0f32; tokens * d];
            for s in 0..self.seqs {
                let r = s * seq;
                attention_backward_bitexact(
                    seq,
                    heads,
                    hd,
                    &hl.q[r * d..(r + seq) * d],
                    &hl.k[r * d..(r + seq) * d],
                    &hl.v_[r * d..(r + seq) * d],
                    &d_attn_raw[r * d..(r + seq) * d],
                    &mut dq[r * d..(r + seq) * d],
                    &mut dk[r * d..(r + seq) * d],
                    &mut dv[r * d..(r + seq) * d],
                );
            }
            for j in 0..3 {
                let (src, off) = match j {
                    0 => (&dq, 0),
                    1 => (&dk, tokens * d),
                    _ => (&dv, 2 * tokens * d),
                };
                self.dqv_pin.as_mut_slice()[off..off + tokens * d].copy_from_slice(src);
            }
            self.h2d(&self.dqv_dev, &self.dqv_pin);
            for j in 0..3 {
                let p = &ps[j];
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site. Capture-UNSAFE
                // (the per-step scale scalar).
                unsafe {
                    self.tern.transpose_batched_wide_async_on(
                        &slot_view_f32(&self.dqx_dev, j * tokens * d, tokens * d),
                        &Arc::new(slot_view_f32(&self.dqv_dev, j * tokens * d, tokens * d)),
                        &Arc::new(slot_view_i8(&self.codes_dev, p.lat_off, p.n * p.k)),
                        scales[l * 7 + j],
                        tokens,
                        p.n,
                        p.k,
                        W,
                    )
                }
                .expect("offload qkv transpose");
                // the STEs split by the capture boundary: the single-op
                // q/k STEs stay eager; the v STE joins the dqx readback
                // in the be window (the census on #4)
                match j {
                    0 | 1 => {
                        // SAFETY: same contract; single-op run — eager.
                        unsafe {
                            self.tern.ste_grad_segmented_wide_async_on(
                                &slot_view_f32(&self.dl_dev, p.lat_off, p.n * p.k),
                                &Arc::new(slot_view_f32(&self.dqv_dev, j * tokens * d, tokens * d)),
                                &self.normed1_dev[l],
                                tokens,
                                p.n,
                                p.k,
                                seq,
                                W,
                            )
                        }
                        .expect("offload qkv ste");
                    }
                    _ => self.win_be(l, &pins),
                }
            }
            sync_ctx(&self.stream);

            // d_normed1 = (dq_x + dk_x) + dv_x (q/k/v order — fixed) staged
            // per row, attn_norm backward as ONE launch over the
            // device-resident x_in, then the per-seq accumulation and
            // residual loops (the harness's own order). The bf window:
            // [H2D dn, rms attn_norm bwd, D2H dx, D2H dw] — one join
            {
                let dq = self.dqx_pin.as_slice();
                let dn = self.dn_pin.as_mut_slice();
                for ti in 0..tokens {
                    let dqx = &dq[ti * d..(ti + 1) * d];
                    let dkx = &dq[tokens * d + ti * d..tokens * d + (ti + 1) * d];
                    let dvx = &dq[2 * tokens * d + ti * d..2 * tokens * d + (ti + 1) * d];
                    for e in 0..d {
                        dn[ti * d + e] = (dqx[e] + dkx[e]) + dvx[e];
                    }
                }
            }
            self.win_bf(l, &pins);
            sync_ctx(&self.stream);
            let mut anorm_scratch = vec![0.0f32; d];
            let mut d_x_in = d_x_attn;
            for s in 0..self.seqs {
                for e in anorm_scratch.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..seq {
                    let ti = s * seq + t;
                    for e in 0..d {
                        anorm_scratch[e] += self.dw_pin.as_slice()[ti * d + e];
                    }
                    for e in 0..d {
                        d_x_in[ti * d + e] =
                            d_x_in[ti * d + e] + self.dx_pin.as_slice()[ti * d + e];
                    }
                }
                for e in 0..d {
                    grads[off_attn_norm + e] += anorm_scratch[e];
                }
            }
            d_resid = d_x_in;
        }

        // ---- embedding: the FINAL d_resid (after every layer),
        // per-sequence — production's own placement and grouping
        {
            let mut emb_scratch = vec![0.0f32; v * d];
            for s in 0..self.seqs {
                for e in emb_scratch.iter_mut() {
                    *e = 0.0;
                }
                embedding_backward(
                    &tokens_flat[s * seq..(s + 1) * seq],
                    &d_resid[s * seq * d..(s + 1) * seq * d],
                    v,
                    d,
                    &mut emb_scratch,
                );
                for e in 0..v * d {
                    grads[emb.offset + e] += emb_scratch[e];
                }
            }
        }

        // ---- STE outputs: ONE batched read, copied into the (disjoint)
        // latent ranges — the segmented kernel already computed the
        // harness's exact accumulation chain from 0. This final join is
        // also the step's drain: the next step's phase-0 pin rewrites
        // ride on it (the dependency analysis on #4).
        d2h_nowait(&self.stream, &mut self.dl_pin, &self.dl_dev);
        sync_ctx(&self.stream);
        for ps in &self.proj {
            for p in ps {
                let len = p.n * p.k;
                grads[p.grad_off..p.grad_off + len]
                    .copy_from_slice(&self.dl_pin.as_slice()[p.lat_off..p.lat_off + len]);
            }
        }
        (batch_loss_sum, grads)
    }
}

impl LayerIdx {
    /// The seven ternary projections' manifest indices in the fixed
    /// order the offload's slot table uses (== the quantization order
    /// [`crate::tiny`]'s forward establishes).
    fn idxs(&self) -> [usize; 7] {
        [
            self.wq,
            self.wk,
            self.wv,
            self.wo,
            self.w_gate,
            self.w_up,
            self.w_down,
        ]
    }
}

/// Pinned→device async copy (stream-ordered; the producing code wrote
/// the pinned staging directly — the BR5 pattern).
fn h2d(stream: &Arc<cuda_core::Stream>, dev: &Arc<Tensor<f32>>, pin: &PinnedHostBuffer<f32>) {
    unsafe {
        cuda_core::memcpy_htod_async::<f32>(
            dev.device_pointer().cu_deviceptr(),
            pin.as_ptr(),
            pin.len(),
            stream,
        )
    }
    .expect("offload H2D");
}

/// Raw-pointer pinned→device copy for the captured window bodies (the
/// graph class): the pin's address is stable for the handle's life, so
/// the capture closures and the eager calls share one form.
fn h2d_ptr(stream: &Arc<cuda_core::Stream>, dev: &Arc<Tensor<f32>>, src: *const f32, len: usize) {
    unsafe {
        cuda_core::memcpy_htod_async::<f32>(dev.device_pointer().cu_deviceptr(), src, len, stream)
    }
    .expect("offload H2D");
}

/// Raw-pointer device→pinned copy for the captured window bodies — the
/// D2H twins of the same discipline (the host consumes the pin only
/// after the window's join).
fn d2h_ptr(stream: &Arc<cuda_core::Stream>, dst: *mut f32, dev: &Arc<Tensor<f32>>, len: usize) {
    unsafe {
        cuda_core::memcpy_dtoh_async::<f32>(dst, dev.device_pointer().cu_deviceptr(), len, stream)
    }
    .expect("offload D2H");
}

/// Device→pinned async copy, ENQUEUED WITHOUT a join (the whole-step L-B
/// sweep): the consuming host code syncs once — several reads may share
/// one join, and one join may serve several staged consumers (the
/// dependency analysis on #4 owns each site's placement).
fn d2h_nowait(
    stream: &Arc<cuda_core::Stream>,
    pin: &mut PinnedHostBuffer<f32>,
    dev: &Arc<Tensor<f32>>,
) {
    unsafe {
        cuda_core::memcpy_dtoh_async::<f32>(
            pin.as_mut_ptr(),
            dev.device_pointer().cu_deviceptr(),
            pin.len(),
            stream,
        )
    }
    .expect("offload D2H");
}

/// Length-aware device→pinned copy, ENQUEUED WITHOUT a join — the shared
/// rmsnorm row buffers are sized for the widest site; each site copies
/// exactly its rows·width elements.
fn d2h_len_nowait(
    stream: &Arc<cuda_core::Stream>,
    pin: &mut PinnedHostBuffer<f32>,
    dev: &Arc<Tensor<f32>>,
    len: usize,
) {
    unsafe {
        cuda_core::memcpy_dtoh_async::<f32>(
            pin.as_mut_ptr(),
            dev.device_pointer().cu_deviceptr(),
            len,
            stream,
        )
    }
    .expect("offload D2H");
}

/// The one join primitive (the whole-step L-B sweep): a context-wide
/// sync — every stream is drained, every enqueued memcpy complete, every
/// pinned buffer stable for host reads until the next enqueue.
fn sync_ctx(stream: &Arc<cuda_core::Stream>) {
    stream.context().synchronize().expect("offload sync");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The offload-vs-production first-step gradient comparison — the
    /// det-gate's localization arm: one batch, per-parameter-range bit
    /// compare, printing every diverging range (the driver-vs-production
    /// arm of the real gate already proved the harness side).
    #[test]
    fn offload_matches_production_first_step() {
        let c = crate::tiny::TinyConfig {
            vocab: 17,
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            d_ff: 64,
            max_seq: 8,
            seed: 0x5EED_0F,
            ternary: true,
        };
        let model = TinyModel::new(c);
        let seqs = 16usize;
        let d_loss = 1.0 / seqs as f32;
        let mut rng = dashi_data::SplitMix64::new(0xBADC_0DE);
        let batch: Vec<Vec<u32>> = (0..seqs)
            .map(|_| (0..SEQ).map(|_| (rng.uniform(0.0, 17.0)) as u32).collect())
            .collect();

        // the production per-sequence form
        let mut ref_grads = vec![0.0f32; model.params.param_count()];
        for s in 0..seqs {
            let (_, grads) = model.loss_and_backward(&batch[s], d_loss);
            for (acc, g) in ref_grads.iter_mut().zip(&grads) {
                *acc += *g;
            }
        }

        let mut off = GpuOffload::new(&model, seqs).expect("offload init");
        let (_, off_grads) = off.batch_step(&model, &batch, d_loss);

        // per-parameter-range compare (the manifest names the ranges)
        let mut total_mm = 0usize;
        for e in model.params.manifest() {
            let r = &ref_grads[e.offset..e.offset + e.shape.iter().product::<usize>()];
            let o = &off_grads[e.offset..e.offset + e.shape.iter().product::<usize>()];
            let mut mm = 0usize;
            let mut first: Option<usize> = None;
            for (i, (x, y)) in r.iter().zip(o.iter()).enumerate() {
                if x.to_bits() != y.to_bits() {
                    mm += 1;
                    if first.is_none() {
                        first = Some(i);
                    }
                }
            }
            if mm != 0 {
                println!(
                    "offload-vs-cpu grad range {:?}: {mm}/{} mismatched, first at {:?} (cpu {} vs gpu {})",
                    e.name,
                    r.len(),
                    first,
                    first.map(|i| r[i]).unwrap_or(0.0),
                    first.map(|i| o[i]).unwrap_or(0.0),
                );
                total_mm += mm;
            }
        }
        println!(
            "offload-vs-cpu grads: {total_mm}/{} mismatched elements",
            ref_grads.len()
        );
        assert_eq!(total_mm, 0, "offload diverged from the production path");
    }

    /// The graph-class anti-vacuity gate (dashi #4 lever 1): THREE
    /// steps — eager (the JIT warm-up), capture (the sweep runs between
    /// steps 1 and 2), replay (steps 2+3) — each step's gradients
    /// bit-compared against the production per-sequence form, with the
    /// model UPDATED between steps (AdamW lockstep) so a stale-data or
    /// baked-arg bug diverges instead of passing vacuously on a frozen
    /// model. The capture MUST have engaged — an unengaged graph path
    /// fails the test, never passes it.
    #[test]
    fn offload_graph_capture_three_steps_match_production() {
        use dashi_kernel_api::Optimizer;

        let c = crate::tiny::TinyConfig {
            vocab: 17,
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            d_ff: 64,
            max_seq: 8,
            seed: 0x5EED_0F,
            ternary: true,
        };
        let mut prod = TinyModel::new(c.clone());
        let mut off_m = TinyModel::new(c);
        let seqs = 16usize;
        let d_loss = 1.0 / seqs as f32;
        let mut rng = dashi_data::SplitMix64::new(0xBADC_0DE);
        let batch: Vec<Vec<u32>> = (0..seqs)
            .map(|_| (0..SEQ).map(|_| (rng.uniform(0.0, 17.0)) as u32).collect())
            .collect();

        let mut off = GpuOffload::new(&off_m, seqs).expect("offload init");
        let n = prod.params.param_count();
        let mut opt_prod = dashi_opt::AdamW::new(n, 1e-3, 0.9, 0.999, 1e-8, 0.0);
        let mut opt_off = dashi_opt::AdamW::new(n, 1e-3, 0.9, 0.999, 1e-8, 0.0);

        for step in 0..3 {
            // the production per-sequence form
            let mut ref_grads = vec![0.0f32; n];
            for s in 0..seqs {
                let (_, grads) = prod.loss_and_backward(&batch[s], d_loss);
                for (acc, g) in ref_grads.iter_mut().zip(&grads) {
                    *acc += *g;
                }
            }

            let (_, off_grads) = off.batch_step(&off_m, &batch, d_loss);
            let mut mm = 0usize;
            for (r, o) in ref_grads.iter().zip(&off_grads) {
                if r.to_bits() != o.to_bits() {
                    mm += 1;
                }
            }
            assert_eq!(
                mm, 0,
                "step {step}: offload diverged from production ({mm} elements)"
            );

            // the lockstep update — the arms share the (compared,
            // identical) gradients, so both models stay bit-identical
            opt_prod.step(prod.params.data_mut(), &ref_grads).unwrap();
            opt_off.step(off_m.params.data_mut(), &off_grads).unwrap();
        }

        assert!(
            off.capture_active(),
            "graph capture never engaged — the replay path ran vacuously"
        );
        println!("offload graph-capture: engaged after 3 steps, all gradients bit-identical");
    }
}
