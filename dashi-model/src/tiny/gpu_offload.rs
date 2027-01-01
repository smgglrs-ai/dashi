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

use cuda_core::{Device, PinnedHostBuffer};
use cutile::api;
use cutile::prelude::DeviceOp;
use cutile::tensor::Tensor;
use dashi_kernels::cutile_rung4::CutileRung4;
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
    /// PER-LAYER qkv (the spike-B fix): the forward overwrites one shared
    /// buffer per layer, but the REVERSE-order backward needs every
    /// layer's q/k/v — the CPU form kept per-layer host copies
    /// (`host_layers`); the GPU backward reads them device-side, so the
    /// buffers are per-layer (`attn_raw_dev`'s pattern). One shared
    /// buffer handed layer 0's backward layer 1's qkv — the det-gate
    /// caught it (AB6 was green: the kernels are bit-exact given right
    /// inputs; the wiring fed stale ones).
    qkv_dev: Vec<Arc<Tensor<f32>>>,
    qkv_pin: PinnedHostBuffer<f32>,
    /// the attention-backward STATS stash (dashi #4, the [W]-lane
    /// grammar round): [3·tokens·heads] — the per-row m/denom/rowdot
    /// the stats kernel computes once per layer-launch; ONE shared
    /// buffer is safe because the launches are single-stream FIFO
    /// (each layer's stats launch overwrites before its consumers
    /// read), and it carries no cross-step state
    attn_stats_dev: Arc<Tensor<f32>>,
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
    // the CE-bwd stats stash (dashi #4, the CE-bwd form round): the
    // per-row m/s the stats kernel computes once, the apply kernel
    // reads — [2·tokens], m at [0..tokens], s at [tokens..2·tokens]
    ce_stats_dev: Arc<Tensor<f32>>,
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
            qkv_dev: (0..c.n_layers)
                .map(|_| mk_dev(3 * tokens * d))
                .collect::<Result<Vec<_>, _>>()?,
            qkv_pin: mk_pin(3 * tokens * d)?,
            attn_stats_dev: mk_dev(3 * tokens * c.n_heads)?,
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
            ce_stats_dev: mk_dev(2 * tokens)?,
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
        for (l, ps) in self.proj.iter().enumerate() {
            for (j, p) in ps.iter().enumerate() {
                let len = p.n * p.k;
                let s = l * 7 + j;
                let stream = self.terns[s].stream();
                let scale_view = slot_view_f32(&self.scales_dev, s, 1);
                let codes_view = slot_view_i8(&self.codes_dev, p.lat_off, len);
                let lat_view = Arc::new(slot_view_f32(&self.latents_dev, p.lat_off, len));
                unsafe {
                    cuda_core::memcpy_htod_async::<f32>(
                        lat_view.device_pointer().cu_deviceptr(),
                        self.latents_pin.as_ptr().add(p.lat_off),
                        len,
                        stream,
                    )
                }
                .expect("offload H2D latent slice");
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
                unsafe {
                    cuda_core::memcpy_dtoh_async::<f32>(
                        self.scales_pin.as_mut_ptr().add(s),
                        scale_view.device_pointer().cu_deviceptr(),
                        1,
                        stream,
                    )
                }
                .expect("offload D2H scale slot");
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
        // SPIKE-B note: the qkv readback (D2H + host extraction) STAYS —
        // its elimination is the full round's follow-on, not this
        // spike's measurement window; the backward-window replacement
        // alone is what the A/B isolates.
        #[allow(dead_code)]
        struct HostLayer {
            q: Vec<f32>,
            k: Vec<f32>,
            v_: Vec<f32>,
        }
        #[allow(unused_mut, dead_code)]
        let mut host_layers: Vec<HostLayer> = Vec::with_capacity(c.n_layers);

        for l in 0..c.n_layers {
            let ps = &self.proj[l];
            // normed1: x → device (resident for the backward's attn_norm
            // site) → ONE rmsnorm launch (resident for the STE)
            self.x_pin.as_mut_slice().copy_from_slice(&x);
            self.h2d(&self.x_in_dev[l], &self.x_pin);
            self.rms_fwd(
                &self.normed1_dev[l],
                &self.x_in_dev[l],
                self.gain_off[l][0],
                tokens,
                d,
            );
            // q/k/v: three launches into the qkv slots
            for j in 0..3 {
                let p = &ps[j];
                let out_view = slot_view_f32(&self.qkv_dev[l], j * tokens * d, tokens * d);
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
            // attention: ONE batched launch over the causal
            // block-diagonal multi-head batch (the bitexact-exp class —
            // bit-identical to the production path's companion by the
            // AB gates; attn_raw device-resident for the backward's
            // attn_sub site)
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.rung4.attention_forward_batched_async_on(
                    &self.attn_raw_dev[l],
                    &Arc::new(slot_view_f32(&self.qkv_dev[l], 0, tokens * d)),
                    &Arc::new(slot_view_f32(&self.qkv_dev[l], tokens * d, tokens * d)),
                    &Arc::new(slot_view_f32(&self.qkv_dev[l], 2 * tokens * d, tokens * d)),
                    self.seqs,
                    seq,
                    heads,
                    hd,
                    d,
                )
            }
            .expect("offload attention fwd");
            // the qkv readback ENQUEUED without its own join (the L-B
            // sweep): the copy is stream-ordered after the accumulates,
            // and the host copy-out below rides the wo_out join — one
            // fewer sync per layer, same data
            d2h_nowait(&self.stream, &mut self.qkv_pin, &self.qkv_dev[l]);

            // attn sub-norm → n_o → wo → residual (resident n_o for the
            // STE; the rmsnorm launch reads attn_raw device-side)
            self.rms_fwd(
                &self.n_o_dev[l],
                &self.attn_raw_dev[l],
                self.gain_off[l][2],
                tokens,
                d,
            );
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
            self.h2d(&self.x_attn_dev[l], &self.x_pin);
            self.rms_fwd(
                &self.normed2_dev[l],
                &self.x_attn_dev[l],
                self.gain_off[l][1],
                tokens,
                d,
            );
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
            // CPU companion per GL1
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.rung4.silu_glu_forward_wide_async_on(
                    &self.h_dev[l],
                    &self.gu_dev[l],
                    tokens * f,
                    W,
                )
            }
            .expect("offload silu-glu fwd");
            // h device-resident for the backward's ffn_sub site → ONE
            // rmsnorm launch into the n_d STE operand
            self.rms_fwd(
                &self.n_d_dev[l],
                &self.h_dev[l],
                self.gain_off[l][3],
                tokens,
                f,
            );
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
        // final-norm site
        self.x_pin.as_mut_slice().copy_from_slice(&x);
        self.h2d(&self.x_final_dev, &self.x_pin);
        self.rms_fwd(
            &self.normed_f_dev,
            &self.x_final_dev,
            self.final_gain_off,
            tokens,
            d,
        );
        self.w_lm_pin
            .as_mut_slice()
            .copy_from_slice(model.params.view_at(model.lm_head));
        self.h2d(&self.w_lm_dev, &self.w_lm_pin);
        // SAFETY: whole-step dependency analysis (dashi #4): FIFO
        // same-stream order, struct-owned buffers, d2h joins at every
        // host-consumption site.
        unsafe {
            self.rung4.lm_head_forward_wide_async_on(
                &self.logits_dev,
                &self.normed_f_dev,
                &self.w_lm_dev,
                tokens,
                v,
                d,
                W,
            )
        }
        .expect("offload lm fwd");
        d2h_nowait(&self.stream, &mut self.logits_pin, &self.logits_dev);
        sync_ctx(&self.stream);

        // per-sequence losses: ONE softmax-CE launch over all token rows
        // (the bitexact exp+ln class — the identity seam; the position-3
        // rows compute against a zeroed target row and stay unread),
        // summed per sequence positions-ascending, divided once, summed
        // sequences ascending — the harness's own forms
        {
            let tp = self.ce_target_pin.as_mut_slice();
            let lg = self.logits_pin.as_slice();
            for ti in 0..tokens - 1 {
                let tgt = tokens_flat[ti + 1] as usize;
                tp[ti] = lg[ti * v + tgt];
            }
            tp[tokens - 1] = 0.0;
        }
        self.h2d(&self.ce_target_dev, &self.ce_target_pin);
        // SAFETY: whole-step dependency analysis (dashi #4): FIFO
        // same-stream order, struct-owned buffers, d2h joins at every
        // host-consumption site.
        unsafe {
            self.rung4.softmax_ce_forward_bitexact_async_on(
                &self.ce_loss_dev,
                &self.logits_dev,
                &self.ce_target_dev,
                tokens,
                v,
            )
        }
        .expect("offload ce fwd");
        d2h_nowait(&self.stream, &mut self.ce_loss_pin, &self.ce_loss_dev);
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
        let d_ce = d_loss / positions as f32;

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
        // rows reading dn_dev device-side.
        let mut d_resid = vec![0.0f32; tokens * d];
        {
            // the CE backward: the stats+apply split (dashi #4, the
            // CE-bwd form round) — the m/s chains computed ONCE per row
            // (the stats launch, grid = rows), then the per-element
            // apply launch (grid = rows·v) reading the stash; the
            // one-hot delta host-staged; the position-3 rows computed
            // but unread — d_logits stays DEVICE-RESIDENT for the
            // lm_head launches
            {
                let dp = self.ce_delta_pin.as_mut_slice();
                for e in dp.iter_mut() {
                    *e = 0.0;
                }
                for ti in 0..tokens - 1 {
                    dp[ti * v + tokens_flat[ti + 1] as usize] = 1.0;
                }
            }
            self.h2d(&self.ce_delta_dev, &self.ce_delta_pin);
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.rung4.softmax_ce_backward_bitexact_async_on(
                    &self.d_logits_dev,
                    &self.logits_dev,
                    &self.ce_delta_dev,
                    &self.ce_stats_dev,
                    d_ce,
                    tokens,
                    v,
                )
            }
            .expect("offload ce bwd");
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.rung4.lm_head_dx_wide_async_on(
                    &self.dn_dev,
                    &self.w_lm_dev,
                    &self.d_logits_dev,
                    tokens,
                    v,
                    d,
                    W,
                )
            }
            .expect("offload lm dx");
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.rung4.lm_head_dw_segmented_wide_async_on(
                    &self.lm_dw_dev,
                    &self.d_logits_dev,
                    &self.normed_f_dev,
                    tokens,
                    v,
                    d,
                    seq,
                    W,
                )
            }
            .expect("offload lm dw");
            self.rms_bwd(
                &self.x_final_dev,
                self.final_gain_off,
                &self.dn_dev,
                tokens,
                d,
            );
            // the three head-backward reads share ONE join (the L-B
            // sweep): the dx/dw row pair and the lm_dw batched read are
            // all consumed by the host loops below
            d2h_len_nowait(&self.stream, &mut self.dx_pin, &self.dx_dev, tokens * d);
            d2h_len_nowait(&self.stream, &mut self.dw_pin, &self.dw_dev, tokens * d);
            d2h_nowait(&self.stream, &mut self.lm_dw_pin, &self.lm_dw_dev);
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
            // every host-consumption site.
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
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.tern.ste_grad_segmented_wide_async_on(
                    &slot_view_f32(&self.dl_dev, p_down.lat_off, p_down.n * p_down.k),
                    &self.d_resid_dev,
                    &self.n_d_dev[l],
                    tokens,
                    p_down.n,
                    p_down.k,
                    seq,
                    W,
                )
            }
            .expect("offload down ste");
            // ffn_sub backward: ONE launch (h device-resident from the
            // forward, d_nd straight off the transpose output), then the
            // per-seq accumulation loop reads the precomputed rows
            self.rms_bwd(
                &self.h_dev[l],
                self.gain_off[l][3],
                &self.d_nd_dev,
                tokens,
                f,
            );
            d2h_len_nowait(&self.stream, &mut self.dw_pin, &self.dw_dev, tokens * f);

            // silu-glu backward ON GPU (the silu-glu rung): d_h reads
            // the rms backward's d_x output device-side, g/u are
            // device-resident from the forward, d_g/d_u written straight
            // into the dgu slots the gate/up transposes read — the dx
            // D2H / CPU per-(s,t) glu loop / dgu H2D crossings die;
            // ELEMENTWISE, so the whole-batch launch is bit-identical
            // to the companion's per-row form (GL2)
            //
            // L-B sweep: the silu-glu backward + the gate/up
            // transposes/STEs + the dgx readback are ENQUEUED BEFORE
            // the fsub join — the whole device-side chain below the
            // ffn_sub rmsnorm is independent of the host's fsub loop
            // (the loop reads dw_pin, which nothing below touches),
            // so ONE join covers both
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.rung4.silu_glu_backward_wide_async_on(
                    &self.dgu_dev,
                    &self.gu_dev[l],
                    &self.dx_dev,
                    tokens * f,
                    W,
                )
            }
            .expect("offload silu-glu bwd");
            for j in 0..2 {
                let p = &ps[4 + j];
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site.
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
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site.
                unsafe {
                    self.tern.ste_grad_segmented_wide_async_on(
                        &slot_view_f32(&self.dl_dev, p.lat_off, p.n * p.k),
                        &Arc::new(slot_view_f32(&self.dgu_dev, j * tokens * f, tokens * f)),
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
            d2h_nowait(&self.stream, &mut self.dgx_ux_pin, &self.dgx_ux_dev);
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
            // residual loops (the harness's own order)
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
            self.h2d(&self.dn_dev, &self.dn_pin);
            self.rms_bwd(
                &self.x_attn_dev[l],
                self.gain_off[l][1],
                &self.dn_dev,
                tokens,
                d,
            );
            d2h_len_nowait(&self.stream, &mut self.dx_pin, &self.dx_dev, tokens * d);
            d2h_len_nowait(&self.stream, &mut self.dw_pin, &self.dw_dev, tokens * d);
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
            // every host-consumption site.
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
            // SAFETY: whole-step dependency analysis (dashi #4): FIFO
            // same-stream order, struct-owned buffers, d2h joins at
            // every host-consumption site.
            unsafe {
                self.tern.ste_grad_segmented_wide_async_on(
                    &slot_view_f32(&self.dl_dev, p_wo.lat_off, p_wo.n * p_wo.k),
                    &self.d_xattn_dev,
                    &self.n_o_dev[l],
                    tokens,
                    p_wo.n,
                    p_wo.k,
                    seq,
                    W,
                )
            }
            .expect("offload wo ste");
            // attn_sub backward: ONE launch (attn_raw device-resident from
            // the forward, d_no straight off the transpose output); its
            // d_x output dx_dev IS the attention backward's d_out —
            // device-resident for the spike-B GPU backward below
            self.rms_bwd(
                &self.attn_raw_dev[l],
                self.gain_off[l][2],
                &self.d_no_dev,
                tokens,
                d,
            );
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
                }
                for e in 0..d {
                    grads[off_attn_sub + e] += asub_scratch[e];
                }
            }

            // THE [W]-LANE GRAMMAR ROUND (dashi #4): the GPU batched
            // attention backward in its stash-reading form replaces the
            // CPU per-seq companion window — the stats kernel computes
            // each row's m/denom/rowdot ONCE (the spike-B form
            // recomputed them per (i, j) pair at [1]-loads: dkv 485
            // μs/launch, the pair ~1.34 ms/step vs the ~0.55 ms CPU
            // window — the recorded negative), and the dq/dkv
            // consumers read the stash over [HD]-wide loads with
            // extract-serial dots (the lm_head L1-pinned pattern; the
            // AB6 arms are the live FMA-contraction tripwire).
            // d_attn_raw == dx_dev (the rms attn_sub backward's d_x
            // output, device-resident — the CPU form's staging copy was
            // the identity gather), q/k/v are the forward's qkv_dev
            // slots, and dq/dk/dv land device-side in the dqv slots the
            // transpose/STE launches already read — the CPU companion
            // loop, the dqv staging, and the H2D all die.
            // Bit-identity gate: the probe's AB6 arms (zero delta vs
            // the companion) + the det-gate ON≡OFF at both shapes.
            // SAFETY: whole-step dependency analysis (dashi #4): the
            // launches are stream-ordered after the rms attn_sub
            // backward that writes dx_dev (FIFO same-stream), and the
            // downstream transpose/STE launches are stream-ordered
            // after the chain (they read dqv_dev, struct-owned).
            unsafe {
                self.rung4.attention_backward_batched_async_on(
                    &slot_view_f32(&self.dqv_dev, 0, tokens * d),
                    &slot_view_f32(&self.dqv_dev, tokens * d, tokens * d),
                    &slot_view_f32(&self.dqv_dev, 2 * tokens * d, tokens * d),
                    &Arc::new(slot_view_f32(&self.qkv_dev[l], 0, tokens * d)),
                    &Arc::new(slot_view_f32(&self.qkv_dev[l], tokens * d, tokens * d)),
                    &Arc::new(slot_view_f32(&self.qkv_dev[l], 2 * tokens * d, tokens * d)),
                    &Arc::new(slot_view_f32(&self.dx_dev, 0, tokens * d)),
                    &self.attn_stats_dev,
                    self.seqs,
                    seq,
                    heads,
                    hd,
                    d,
                )
            }
            .expect("attn bwd [w]-lane");
            for j in 0..3 {
                let p = &ps[j];
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site.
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
                // SAFETY: whole-step dependency analysis (dashi #4):
                // FIFO same-stream order, struct-owned buffers, d2h
                // joins at every host-consumption site.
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
            d2h_nowait(&self.stream, &mut self.dqx_pin, &self.dqx_dev);
            sync_ctx(&self.stream);

            // d_normed1 = (dq_x + dk_x) + dv_x (q/k/v order — fixed) staged
            // per row, attn_norm backward as ONE launch over the
            // device-resident x_in, then the per-seq accumulation and
            // residual loops (the harness's own order)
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
            self.h2d(&self.dn_dev, &self.dn_pin);
            self.rms_bwd(
                &self.x_in_dev[l],
                self.gain_off[l][0],
                &self.dn_dev,
                tokens,
                d,
            );
            d2h_len_nowait(&self.stream, &mut self.dx_pin, &self.dx_dev, tokens * d);
            d2h_len_nowait(&self.stream, &mut self.dw_pin, &self.dw_dev, tokens * d);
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
}
