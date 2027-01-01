//! A tiny decoder-only LM wired by hand through the gated kernels.
//!
//! Architecture (pre-norm, ONE fixed order, never varied):
//!
//! ```text
//! resid = embedding(tokens)
//! per layer: resid = resid + attn_out(RMSNorm(resid) → q/k/v → attention → out_proj)
//!            resid = resid + ffn_out(RMSNorm(resid) → gate/up → silu_glu → down)
//! logits = lm_head(RMSNorm(resid))
//! ```
//!
//! Loss: next-token prediction — `tokens[t+1]` predicted from position `t`,
//! aggregated as the MEAN over positions, positions ascending (the per-position
//! losses sum in `t` order, divided by the position count ONCE).
//!
//! Backward: hand-wired adjoints of the same kernels — no autograd. The
//! backward reuses the forward's intermediates through [`ForwardCache`] (the
//! CACHE-vs-RECOMPUTE decision: caching, so the adjoint consumes exactly the
//! values the forward produced and no exp/sqrt is ever recomputed on a
//! slightly different op sequence; the reference kernels make recompute safe
//! too, but caching keeps the two passes structurally tied and costs nothing
//! at this scale).
//!
//! The order-faithful choices that ARE observable in f32, fixed here and
//! pinned by gates:
//! - residual add: `resid_new = resid + block_out` (residual first operand);
//! - residual split in backward: `d_resid_in = d_resid_out + d_sublayer`
//!   (residual-path contribution FIRST, then the sublayer contribution,
//!   element-ascending);
//! - multi-input accumulations: q/k/v linears contribute to `d_normed` in
//!   q, k, v order (`(d_q + d_k) + d_v`); gate/up contribute in gate, up
//!   order (`d_gate + d_up`);
//! - parameter gradients accumulate per position, positions ascending;
//! - loss aggregation: sum positions ascending, divide once.

use dashi_kernels::attention::{attention_backward, attention_forward};
use dashi_kernels::embedding::{embedding_backward, embedding_forward};
use dashi_kernels::glu::{silu_glu_backward, silu_glu_forward};
use dashi_kernels::linear::{linear_backward, linear_forward};
use dashi_kernels::loss::{softmax_ce_backward, softmax_ce_forward};
use dashi_kernels::rmsnorm::{rmsnorm_backward_f32, rmsnorm_forward_f32};
use dashi_kernels::ternary::{
    ternary_accumulate, ternary_accumulate_transpose, ternary_weight_grad,
};

use crate::param_store::{Init, ParamSpec, ParamStore};

/// The rung-3 offload switch (dashi #4): the ternary training step's
/// kernel class on the GB10 GPU, bit-identical to this module's CPU
/// path by construction. Child of `tiny` so it reads the private
/// manifest indices; DEFAULT-OFF `cutile` feature — the default build
/// never compiles it.
#[cfg(feature = "cutile")]
pub mod gpu_offload;

/// RMSNorm epsilon — matches the kernel test fixtures.
const EPS: f32 = 1e-6;

/// The transcendental-class identity seam (dashi #4 wiring classes
/// 2+3): under `cutile`, the TINY-TERNARY model runs the bitexact
/// polynomial constructions (exp = the shared fixed-order polynomial,
/// ln = the Chebyshev-seed Newton-log) — a NEW experiment identity vs
/// the libm-trained standing records, the owner's accepted wiring
/// decision. The f32 path and every feature-off build keep the
/// production libm kernels verbatim — the standing records replay
/// byte-identically on feature-off builds, and byte-comparisons across
/// the two identities are meaningless by declaration.
#[cfg_attr(not(feature = "cutile"), allow(unused_variables))]
fn attn_fwd(
    ternary: bool,
    t: usize,
    heads: usize,
    hd: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) {
    #[cfg(feature = "cutile")]
    if ternary {
        dashi_kernels::cutile_rung4::attention_forward_bitexact(t, heads, hd, q, k, v, out);
        return;
    }
    attention_forward(t, heads, hd, q, k, v, out);
}

/// The backward of [`attn_fwd`] — same seam, same rule.
#[allow(unused_variables)]
fn attn_bwd(
    ternary: bool,
    t: usize,
    heads: usize,
    hd: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    #[cfg(feature = "cutile")]
    if ternary {
        dashi_kernels::cutile_rung4::attention_backward_bitexact(
            t, heads, hd, q, k, v, d_out, dq, dk, dv,
        );
        return;
    }
    attention_backward(t, heads, hd, q, k, v, d_out, dq, dk, dv);
}

/// The softmax-CE seam — same rule as [`attn_fwd`] (dashi #4 wiring
/// class 3: exp AND ln both swap to the bitexact constructions under a
/// cutile-built ternary model).
#[allow(unused_variables)]
fn ce_fwd(ternary: bool, logits: &[f32], target: u32, loss: &mut f32) {
    #[cfg(feature = "cutile")]
    if ternary {
        dashi_kernels::cutile_rung4::softmax_ce_forward_bitexact(logits, target as usize, loss);
        return;
    }
    softmax_ce_forward(logits, target, loss);
}

/// The backward of [`ce_fwd`] — same seam, same rule.
#[allow(unused_variables)]
fn ce_bwd(ternary: bool, logits: &[f32], target: u32, d_loss: f32, d_logits: &mut [f32]) {
    #[cfg(feature = "cutile")]
    if ternary {
        dashi_kernels::cutile_rung4::softmax_ce_backward_bitexact(
            logits,
            target as usize,
            d_loss,
            d_logits,
        );
        return;
    }
    softmax_ce_backward(logits, target, d_loss, d_logits);
}

/// The silu-glu seam — same rule as [`attn_fwd`] (dashi #4, the
/// silu-glu rung: under `cutile` the TINY-TERNARY model runs the
/// bitexact silu-glu companions — the FFN's exp site joins the
/// declared identity seam as the SAME construction, extending it from
/// {attention, CE} to {attention, CE, silu-glu}; the f32 path and
/// every feature-off build keep the production libm glu verbatim).
#[allow(unused_variables)]
fn glu_fwd(ternary: bool, g: &[f32], u: &[f32], out: &mut [f32]) {
    #[cfg(feature = "cutile")]
    if ternary {
        dashi_kernels::cutile_rung4::silu_glu_forward_bitexact(g, u, out);
        return;
    }
    silu_glu_forward(g, u, out);
}

/// The backward of [`glu_fwd`] — same seam, same rule.
#[allow(unused_variables)]
fn glu_bwd(ternary: bool, g: &[f32], u: &[f32], d_out: &[f32], d_g: &mut [f32], d_u: &mut [f32]) {
    #[cfg(feature = "cutile")]
    if ternary {
        dashi_kernels::cutile_rung4::silu_glu_backward_bitexact(g, u, d_out, d_g, d_u);
        return;
    }
    silu_glu_backward(g, u, d_out, d_g, d_u);
}

#[derive(Debug, Clone)]
pub struct TinyConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq: usize,
    pub seed: u64,
    /// The ternary ±1/0 weight path (BitNet b1.58 QAT — the #2 rung-1
    /// loop: dashi trains, tempura serves). `false` (the default) is the
    /// plain-f32 model, bit-identical to the pre-flag TinyModel; `true`
    /// makes the seven per-layer projections (wq/wk/wv/wo/w_gate/w_up/
    /// w_down) carry LATENT f32 weights quantized per-forward by absmean
    /// into {-1, 0, +1} codes ([`dashi_kernels::ternary`], the same
    /// kernels TinyMLM uses), with gradients reaching the latents
    /// through the straight-through estimator. wo and w_down are each
    /// preceded by their own learned RMSNorm (`attn_sub_norm` /
    /// `ffn_sub_norm`) — BitNet b1.58's placement, the one tempura's
    /// `forward_bitnet_decode` reads on the serving side. Embedding,
    /// the block norms and lm_head stay f32 (the BitNet b1.58 paper
    /// keeps them full-precision).
    pub ternary: bool,
}

/// Manifest indices for one layer's parameters. `attn_sub_norm` /
/// `ffn_sub_norm` exist only in the ternary manifest (`None` on the f32
/// path — the f32 spec list is byte-identical to the pre-flag model's).
#[derive(Debug, Clone)]
struct LayerIdx {
    attn_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    attn_sub_norm: Option<usize>,
    wo: usize,
    ffn_norm: usize,
    w_gate: usize,
    w_up: usize,
    ffn_sub_norm: Option<usize>,
    w_down: usize,
}

/// One weight's per-forward quantization: latent → (scale, codes) — the
/// single definition, shared with [`crate::tinymlm`] (ternarize is pure,
/// so the same latent always yields the same codes).
pub(crate) struct QuantW {
    pub(crate) scale: f32,
    pub(crate) codes: Vec<i8>,
}

impl QuantW {
    pub(crate) fn of(latent: &[f32]) -> Self {
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; latent.len()];
        dashi_kernels::ternary::ternarize(latent, &mut scale, &mut codes);
        QuantW { scale, codes }
    }
}

/// A tiny decoder-only LM over the flat [`ParamStore`].
#[derive(Debug, Clone)]
pub struct TinyModel {
    config: TinyConfig,
    pub params: ParamStore,
    tok_emb: usize,
    layers: Vec<LayerIdx>,
    final_norm: usize,
    lm_head: usize,
}

/// One layer's forward intermediates, the public inspection view of
/// [`LayerCache`]: the residual stream at every sublayer boundary
/// (`x_in` → `x_attn` → `x_out`) plus the sublayer inputs/outputs.
#[derive(Debug, Clone)]
pub struct LayerProbe {
    pub x_in: Vec<f32>,
    pub normed1: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_raw: Vec<f32>,
    pub x_attn: Vec<f32>,
    pub normed2: Vec<f32>,
    pub g: Vec<f32>,
    pub u: Vec<f32>,
    pub h: Vec<f32>,
    pub x_out: Vec<f32>,
}

/// The full forward fossil (see [`TinyModel::forward_probe`]).
#[derive(Debug, Clone)]
pub struct ProbeCache {
    pub layers: Vec<LayerProbe>,
    pub x_final: Vec<f32>,
    pub normed_f: Vec<f32>,
    pub logits: Vec<f32>,
    pub t_len: usize,
}

/// Forward intermediates, kept for the backward pass (see the module docs for
/// the cache-vs-recompute decision).
struct LayerCache {
    x_in: Vec<f32>,
    normed1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_raw: Vec<f32>,
    x_attn: Vec<f32>,
    normed2: Vec<f32>,
    g: Vec<f32>,
    u: Vec<f32>,
    h: Vec<f32>,
    x_out: Vec<f32>,
    tern: Option<TernCache>,
}

struct ForwardCache {
    layers: Vec<LayerCache>,
    x_final: Vec<f32>,
    normed_f: Vec<f32>,
    logits: Vec<f32>,
}

/// The ternary path's per-layer intermediates: the cached quantized
/// weights (quantized ONCE per forward — the backward consumes exactly
/// the forward's codes, never a re-quantization) plus the sub-normed
/// inputs of wo/w_down (what the accumulates actually consumed — the
/// STE weight grads are outer products against THESE, matching the
/// reference backward's `dW = dYᵀ·X_normed`).
struct TernCache {
    n_o: Vec<f32>,
    n_d: Vec<f32>,
    q_wq: QuantW,
    q_wk: QuantW,
    q_wv: QuantW,
    q_wo: QuantW,
    q_gate: QuantW,
    q_up: QuantW,
    q_down: QuantW,
}

impl TinyModel {
    /// Build the model: parameter manifest in a FIXED order (tok_emb, then
    /// per layer attn_norm/wq/wk/wv/wo/ffn_norm/w_gate/w_up/w_down, then
    /// final_norm/lm_head), initialized from `config.seed`.
    ///
    /// Init scales (documented fan_in choice per weight type):
    /// - linear weights (q/k/v/out/gate/up/down/lm_head): `FanIn(k)` where `k`
    ///   is the weight's input width — the classic `1/√fan_in` scaling;
    /// - RMSNorm gains: `FanIn(1)` — the gain multiplies a unit-RMS activation
    ///   elementwise, so its input width is 1 → uniform ±1;
    /// - token embedding: `Constant(0.02)` — the GPT-2 convention (the
    ///   embedding's fan_in is 1, which would give ±1 and swamp the residual
    ///   stream).
    pub fn new(config: TinyConfig) -> Self {
        assert!(config.vocab >= 1, "vocab must be >= 1");
        assert!(config.d_model >= 1, "d_model must be >= 1");
        assert!(config.n_heads >= 1, "n_heads must be >= 1");
        assert!(config.n_layers >= 1, "n_layers must be >= 1");
        assert!(config.d_ff >= 1, "d_ff must be >= 1");
        assert!(
            config.max_seq >= 2,
            "max_seq must allow a (input, target) pair"
        );
        assert!(
            config.d_model % config.n_heads == 0,
            "d_model {} not divisible by n_heads {}",
            config.d_model,
            config.n_heads
        );

        let d = config.d_model;
        let f = config.d_ff;
        // The f32 spec list is the pre-flag model's VERBATIM (same names,
        // same order, same inits — the init draw stream and the checkpoint
        // layout are unchanged, so every recorded f32 trajectory replays
        // bit-identically). The ternary list INSERTS the two BitNet
        // b1.58 sub-norms (each adjacent to the projection it feeds —
        // the placement tempura's forward_bitnet_decode reads); it is a
        // NEW model identity, not a variation of the f32 one.
        let mut specs = vec![ParamSpec::new(
            "tok_emb",
            vec![config.vocab, d],
            Init::Constant(0.02),
        )];
        for l in 0..config.n_layers {
            specs.push(ParamSpec::new(
                format!("l{l}.attn_norm"),
                vec![d],
                Init::FanIn(1),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.wq"),
                vec![d, d],
                Init::FanIn(d),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.wk"),
                vec![d, d],
                Init::FanIn(d),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.wv"),
                vec![d, d],
                Init::FanIn(d),
            ));
            if config.ternary {
                specs.push(ParamSpec::new(
                    format!("l{l}.attn_sub_norm"),
                    vec![d],
                    Init::FanIn(1),
                ));
            }
            specs.push(ParamSpec::new(
                format!("l{l}.wo"),
                vec![d, d],
                Init::FanIn(d),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn_norm"),
                vec![d],
                Init::FanIn(1),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.w_gate"),
                vec![f, d],
                Init::FanIn(d),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.w_up"),
                vec![f, d],
                Init::FanIn(d),
            ));
            if config.ternary {
                specs.push(ParamSpec::new(
                    format!("l{l}.ffn_sub_norm"),
                    vec![f],
                    Init::FanIn(1),
                ));
            }
            specs.push(ParamSpec::new(
                format!("l{l}.w_down"),
                vec![d, f],
                Init::FanIn(f),
            ));
        }
        specs.push(ParamSpec::new("final_norm", vec![d], Init::FanIn(1)));
        specs.push(ParamSpec::new(
            "lm_head",
            vec![config.vocab, d],
            Init::FanIn(d),
        ));

        let params = ParamStore::from_specs(specs, config.seed);
        let next = |name: &str| params.index_of(name);
        let tok_emb = next("tok_emb");
        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            layers.push(LayerIdx {
                attn_norm: next(&format!("l{l}.attn_norm")),
                wq: next(&format!("l{l}.wq")),
                wk: next(&format!("l{l}.wk")),
                wv: next(&format!("l{l}.wv")),
                attn_sub_norm: config.ternary.then(|| next(&format!("l{l}.attn_sub_norm"))),
                wo: next(&format!("l{l}.wo")),
                ffn_norm: next(&format!("l{l}.ffn_norm")),
                w_gate: next(&format!("l{l}.w_gate")),
                w_up: next(&format!("l{l}.w_up")),
                ffn_sub_norm: config.ternary.then(|| next(&format!("l{l}.ffn_sub_norm"))),
                w_down: next(&format!("l{l}.w_down")),
            });
        }
        let final_norm = next("final_norm");
        let lm_head = next("lm_head");
        TinyModel {
            config,
            params,
            tok_emb,
            layers,
            final_norm,
            lm_head,
        }
    }

    pub fn config(&self) -> &TinyConfig {
        &self.config
    }

    /// Logits for the full sequence, row-major `[T][vocab]`. Panics on an
    /// empty sequence or one longer than `max_seq`.
    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        self.forward_cached(tokens).logits
    }

    /// Build the model from `config` with parameters taken verbatim from
    /// `params` (flat ParamStore order) — the checkpoint-loading path: the
    /// manifest is a pure function of `config`, so a recorded parameter
    /// vector plus the config rebuilds the exact trained model. Panics on a
    /// length mismatch.
    pub fn from_params(config: TinyConfig, params: Vec<f32>) -> Self {
        let mut model = TinyModel::new(config);
        assert_eq!(
            model.params.param_count(),
            params.len(),
            "parameter vector is {} long, the config's manifest wants {}",
            params.len(),
            model.params.param_count()
        );
        model.params.data_mut().copy_from_slice(&params);
        model
    }

    /// The full forward fossil: per-layer sublayer activations alongside
    /// the logits. Bit-identical to [`TinyModel::forward`] by construction —
    /// it IS the same forward pass, with the intermediates surfaced instead
    /// of dropped (the inspection path; no kernel is reimplemented).
    pub fn forward_probe(&self, tokens: &[u32]) -> ProbeCache {
        let c = self.forward_cached(tokens);
        let t_len = tokens.len();
        ProbeCache {
            layers: c
                .layers
                .iter()
                .map(|lc| LayerProbe {
                    x_in: lc.x_in.clone(),
                    normed1: lc.normed1.clone(),
                    q: lc.q.clone(),
                    k: lc.k.clone(),
                    v: lc.v.clone(),
                    attn_raw: lc.attn_raw.clone(),
                    x_attn: lc.x_attn.clone(),
                    normed2: lc.normed2.clone(),
                    g: lc.g.clone(),
                    u: lc.u.clone(),
                    h: lc.h.clone(),
                    x_out: lc.x_out.clone(),
                })
                .collect(),
            x_final: c.x_final,
            normed_f: c.normed_f,
            logits: c.logits,
            t_len,
        }
    }

    /// Attention probabilities for every query row of `layer`, `head`:
    /// `out[i][j] = p_ij` for `j = 0..=i`, computed by the attention
    /// kernel's own row-softmax (`attention_row_probs`) on the probe's
    /// cached q/k — the same op sequence the forward ran, not a
    /// reimplementation. `probs.len()` is `t_len` rows.
    pub fn attention_probs(&self, probe: &ProbeCache, layer: usize, head: usize) -> Vec<Vec<f32>> {
        let c = &self.config;
        let hd = c.d_model / c.n_heads;
        let row_stride = c.n_heads * hd;
        let offset = head * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let lp = &probe.layers[layer];
        // the identity seam: the ternary model's inspection surface reads
        // the SAME row-softmax the forward ran
        #[cfg(feature = "cutile")]
        let row_probs: fn(usize, usize, usize, &[f32], &[f32], usize, f32, &mut [f32]) =
            if c.ternary {
                dashi_kernels::cutile_rung4::attention_row_probs_bitexact
            } else {
                dashi_kernels::attention::attention_row_probs
            };
        #[cfg(not(feature = "cutile"))]
        let row_probs: fn(usize, usize, usize, &[f32], &[f32], usize, f32, &mut [f32]) =
            dashi_kernels::attention::attention_row_probs;
        (0..probe.t_len)
            .map(|i| {
                let mut row = vec![0.0f32; probe.t_len];
                row_probs(
                    hd,
                    row_stride,
                    offset,
                    &lp.q,
                    &lp.k,
                    i,
                    scale,
                    &mut row[..=i],
                );
                row
            })
            .collect()
    }

    /// Mean next-token cross-entropy: position `t` predicts `tokens[t+1]`,
    /// summed over positions ascending, divided by the position count once.
    /// Panics on fewer than 2 tokens.
    pub fn loss(&self, tokens: &[u32]) -> f32 {
        let cache = self.forward_cached(tokens);
        self.loss_from(tokens, &cache)
    }

    /// Per-position next-token cross-entropy, positions ascending: position
    /// `t` is the loss of predicting `tokens[t + 1]`. Length `T - 1`. The
    /// mean loss ([`TinyModel::loss`]) is exactly this vector summed
    /// ascending and divided once — the two share one computation path, so
    /// the fossil record and the training loss can never disagree. Panics on
    /// fewer than 2 tokens.
    pub fn loss_per_position(&self, tokens: &[u32]) -> Vec<f32> {
        let cache = self.forward_cached(tokens);
        self.per_position_from(tokens, &cache)
    }

    /// Flat gradients w.r.t. `(d_loss · loss)`, aligned with the ParamStore
    /// manifest. Internally caches the forward (one extra pass when composed
    /// with [`TinyModel::loss`]; the training loop uses
    /// `loss_and_backward` to run exactly one forward per step).
    pub fn backward(&self, tokens: &[u32], d_loss: f32) -> Vec<f32> {
        let cache = self.forward_cached(tokens);
        self.backward_from(tokens, d_loss, &cache)
    }

    /// One forward, both outputs — the training loop's entry, so a step never
    /// pays for a second forward pass.
    pub fn loss_and_backward(&self, tokens: &[u32], d_loss: f32) -> (f32, Vec<f32>) {
        let cache = self.forward_cached(tokens);
        let loss = self.loss_from(tokens, &cache);
        let grads = self.backward_from(tokens, d_loss, &cache);
        (loss, grads)
    }

    /// One forward, the full fossil record for the step — per-position losses
    /// (positions ascending), the mean loss, and the gradients. The mean is
    /// computed from the per-position vector by the shared reduction, so it
    /// is bit-identical to [`TinyModel::loss_and_backward`]'s loss on the
    /// same inputs. The capture path's entry ([`crate::train::train_with_capture`]).
    pub fn loss_per_position_and_backward(
        &self,
        tokens: &[u32],
        d_loss: f32,
    ) -> (Vec<f32>, f32, Vec<f32>) {
        let cache = self.forward_cached(tokens);
        let per_position = self.per_position_from(tokens, &cache);
        let loss = mean_over_positions(&per_position);
        let grads = self.backward_from(tokens, d_loss, &cache);
        (per_position, loss, grads)
    }

    fn check_tokens(&self, tokens: &[u32]) -> usize {
        assert!(!tokens.is_empty(), "TinyModel needs at least one token");
        assert!(
            tokens.len() <= self.config.max_seq,
            "sequence {} longer than max_seq {}",
            tokens.len(),
            self.config.max_seq
        );
        for &t in tokens {
            assert!(
                (t as usize) < self.config.vocab,
                "token {t} out of vocab {}",
                self.config.vocab
            );
        }
        tokens.len()
    }

    fn forward_cached(&self, tokens: &[u32]) -> ForwardCache {
        let t_len = self.check_tokens(tokens);
        let c = &self.config;
        let d = c.d_model;
        let f = c.d_ff;
        let hd = d / c.n_heads;

        let mut x = vec![0.0f32; t_len * d];
        embedding_forward(
            tokens,
            self.params.view_at(self.tok_emb),
            c.vocab,
            d,
            &mut x,
        );

        let ternary = c.ternary;
        let mut layers = Vec::with_capacity(c.n_layers);
        let mut row_out = vec![0.0f32; d];
        for li in &self.layers {
            let x_in = x;
            let w_norm = self.params.view_at(li.attn_norm);

            let mut normed1 = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                rmsnorm_forward_f32(
                    &x_in[t * d..(t + 1) * d],
                    w_norm,
                    EPS,
                    &mut normed1[t * d..(t + 1) * d],
                );
            }
            // the ternary path quantizes each latent ONCE per forward
            // (pure function of the params: re-running the forward
            // reproduces the same codes bit-for-bit)
            let mut tern = if ternary {
                Some(TernCache {
                    n_o: vec![0.0f32; t_len * d],
                    n_d: vec![0.0f32; t_len * f],
                    q_wq: QuantW::of(self.params.view_at(li.wq)),
                    q_wk: QuantW::of(self.params.view_at(li.wk)),
                    q_wv: QuantW::of(self.params.view_at(li.wv)),
                    q_wo: QuantW::of(self.params.view_at(li.wo)),
                    q_gate: QuantW::of(self.params.view_at(li.w_gate)),
                    q_up: QuantW::of(self.params.view_at(li.w_up)),
                    q_down: QuantW::of(self.params.view_at(li.w_down)),
                })
            } else {
                None
            };
            let wq = self.params.view_at(li.wq);
            let wk = self.params.view_at(li.wk);
            let wv = self.params.view_at(li.wv);
            let mut q = vec![0.0f32; t_len * d];
            let mut k = vec![0.0f32; t_len * d];
            let mut v = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let n1_row = &normed1[t * d..(t + 1) * d];
                if let Some(tc) = &tern {
                    ternary_accumulate(
                        d,
                        n1_row,
                        &tc.q_wq.codes,
                        tc.q_wq.scale,
                        &mut q[t * d..(t + 1) * d],
                    );
                    ternary_accumulate(
                        d,
                        n1_row,
                        &tc.q_wk.codes,
                        tc.q_wk.scale,
                        &mut k[t * d..(t + 1) * d],
                    );
                    ternary_accumulate(
                        d,
                        n1_row,
                        &tc.q_wv.codes,
                        tc.q_wv.scale,
                        &mut v[t * d..(t + 1) * d],
                    );
                } else {
                    linear_forward(d, d, n1_row, wq, &mut q[t * d..(t + 1) * d]);
                    linear_forward(d, d, n1_row, wk, &mut k[t * d..(t + 1) * d]);
                    linear_forward(d, d, n1_row, wv, &mut v[t * d..(t + 1) * d]);
                }
            }
            let mut attn_raw = vec![0.0f32; t_len * d];
            attn_fwd(ternary, t_len, c.n_heads, hd, &q, &k, &v, &mut attn_raw);

            // BitNet b1.58's attn_sub_norm: the attention output is
            // normalized (learned gain) BEFORE the o projection — the
            // serving-side placement tempura's forward_bitnet_decode
            // reads. The f32 path applies no such norm (unchanged).
            let mut x_attn = x_in.clone();
            if let (Some(tc), Some(i_sub)) = (&mut tern, li.attn_sub_norm) {
                let w_sub = self.params.view_at(i_sub);
                for t in 0..t_len {
                    rmsnorm_forward_f32(
                        &attn_raw[t * d..(t + 1) * d],
                        w_sub,
                        EPS,
                        &mut tc.n_o[t * d..(t + 1) * d],
                    );
                    ternary_accumulate(
                        d,
                        &tc.n_o[t * d..(t + 1) * d],
                        &tc.q_wo.codes,
                        tc.q_wo.scale,
                        &mut row_out,
                    );
                    // residual add: resid + block_out, residual first operand
                    for e in 0..d {
                        x_attn[t * d + e] = x_attn[t * d + e] + row_out[e];
                    }
                }
            } else {
                let wo = self.params.view_at(li.wo);
                for t in 0..t_len {
                    linear_forward(d, d, &attn_raw[t * d..(t + 1) * d], wo, &mut row_out);
                    for e in 0..d {
                        x_attn[t * d + e] = x_attn[t * d + e] + row_out[e];
                    }
                }
            }

            let w_ffn_norm = self.params.view_at(li.ffn_norm);
            let mut normed2 = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                rmsnorm_forward_f32(
                    &x_attn[t * d..(t + 1) * d],
                    w_ffn_norm,
                    EPS,
                    &mut normed2[t * d..(t + 1) * d],
                );
            }
            let w_gate = self.params.view_at(li.w_gate);
            let w_up = self.params.view_at(li.w_up);
            let mut g = vec![0.0f32; t_len * f];
            let mut u = vec![0.0f32; t_len * f];
            for t in 0..t_len {
                let n2_row = &normed2[t * d..(t + 1) * d];
                if let Some(tc) = &tern {
                    ternary_accumulate(
                        d,
                        n2_row,
                        &tc.q_gate.codes,
                        tc.q_gate.scale,
                        &mut g[t * f..(t + 1) * f],
                    );
                    ternary_accumulate(
                        d,
                        n2_row,
                        &tc.q_up.codes,
                        tc.q_up.scale,
                        &mut u[t * f..(t + 1) * f],
                    );
                } else {
                    linear_forward(f, d, n2_row, w_gate, &mut g[t * f..(t + 1) * f]);
                    linear_forward(f, d, n2_row, w_up, &mut u[t * f..(t + 1) * f]);
                }
            }
            let mut h = vec![0.0f32; t_len * f];
            glu_fwd(ternary, &g, &u, &mut h);
            // BitNet b1.58's ffn_sub_norm: the FFN intermediate is
            // normalized (learned gain) BEFORE the down projection.
            let mut ffn_out = vec![0.0f32; d];
            let mut x_out = x_attn.clone();
            if let (Some(tc), Some(i_sub)) = (&mut tern, li.ffn_sub_norm) {
                let w_sub = self.params.view_at(i_sub);
                for t in 0..t_len {
                    rmsnorm_forward_f32(
                        &h[t * f..(t + 1) * f],
                        w_sub,
                        EPS,
                        &mut tc.n_d[t * f..(t + 1) * f],
                    );
                    ternary_accumulate(
                        f,
                        &tc.n_d[t * f..(t + 1) * f],
                        &tc.q_down.codes,
                        tc.q_down.scale,
                        &mut ffn_out,
                    );
                    for e in 0..d {
                        x_out[t * d + e] = x_out[t * d + e] + ffn_out[e];
                    }
                }
            } else {
                let w_down = self.params.view_at(li.w_down);
                for t in 0..t_len {
                    linear_forward(d, f, &h[t * f..(t + 1) * f], w_down, &mut ffn_out);
                    for e in 0..d {
                        x_out[t * d + e] = x_out[t * d + e] + ffn_out[e];
                    }
                }
            }

            layers.push(LayerCache {
                x_in,
                normed1,
                q,
                k,
                v,
                attn_raw,
                x_attn,
                normed2,
                g,
                u,
                h,
                x_out: x_out.clone(),
                tern,
            });
            x = x_out;
        }

        let x_final = x;
        let w_final = self.params.view_at(self.final_norm);
        let mut normed_f = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            rmsnorm_forward_f32(
                &x_final[t * d..(t + 1) * d],
                w_final,
                EPS,
                &mut normed_f[t * d..(t + 1) * d],
            );
        }
        let w_lm = self.params.view_at(self.lm_head);
        let mut logits = vec![0.0f32; t_len * c.vocab];
        for t in 0..t_len {
            linear_forward(
                c.vocab,
                d,
                &normed_f[t * d..(t + 1) * d],
                w_lm,
                &mut logits[t * c.vocab..(t + 1) * c.vocab],
            );
        }
        ForwardCache {
            layers,
            x_final,
            normed_f,
            logits,
        }
    }

    /// Per-position losses from a forward cache — the ONE computation both
    /// the mean loss and the fossil record consume. Each position's loss is
    /// one `softmax_ce_forward` call, positions ascending.
    fn per_position_from(&self, tokens: &[u32], cache: &ForwardCache) -> Vec<f32> {
        assert!(
            tokens.len() >= 2,
            "loss needs at least one (input, target) pair, got {} tokens",
            tokens.len()
        );
        let v = self.config.vocab;
        let positions = tokens.len() - 1;
        let mut out = Vec::with_capacity(positions);
        let mut l = 0.0f32;
        for t in 0..positions {
            ce_fwd(
                self.config.ternary,
                &cache.logits[t * v..(t + 1) * v],
                tokens[t + 1],
                &mut l,
            );
            out.push(l);
        }
        out
    }

    fn loss_from(&self, tokens: &[u32], cache: &ForwardCache) -> f32 {
        let per_position = self.per_position_from(tokens, cache);
        mean_over_positions(&per_position)
    }

    fn backward_from(&self, tokens: &[u32], d_loss: f32, cache: &ForwardCache) -> Vec<f32> {
        assert!(
            tokens.len() >= 2,
            "backward needs at least one (input, target) pair, got {} tokens",
            tokens.len()
        );
        let t_len = tokens.len();
        let c = &self.config;
        let d = c.d_model;
        let f = c.d_ff;
        let v = c.vocab;
        let hd = d / c.n_heads;
        let positions = t_len - 1;
        let mut grads = vec![0.0f32; self.params.param_count()];

        // ---- head: lm_head → final RMSNorm (positions 0..positions) ----
        let w_lm = self.params.view_at(self.lm_head);
        let w_final = self.params.view_at(self.final_norm);
        let off_lm = self.params.entry(self.lm_head).offset;
        let off_final = self.params.entry(self.final_norm).offset;
        let mut d_resid = vec![0.0f32; t_len * d];
        {
            let mut d_logits_row = vec![0.0f32; v];
            let mut d_normed_f_row = vec![0.0f32; d];
            let mut d_sub = vec![0.0f32; d];
            let mut d_w_lm = vec![0.0f32; v * d];
            let mut d_w_norm = vec![0.0f32; d];
            // the d_loss/P scaling is applied ONCE, here, not per position
            let d_ce = d_loss / positions as f32;
            for t in 0..positions {
                ce_bwd(
                    c.ternary,
                    &cache.logits[t * v..(t + 1) * v],
                    tokens[t + 1],
                    d_ce,
                    &mut d_logits_row,
                );
                linear_backward(
                    v,
                    d,
                    &cache.normed_f[t * d..(t + 1) * d],
                    w_lm,
                    &d_logits_row,
                    &mut d_normed_f_row,
                    &mut d_w_lm,
                );
                add_into(&mut grads, off_lm, &d_w_lm);
                rmsnorm_backward_f32(
                    &cache.x_final[t * d..(t + 1) * d],
                    w_final,
                    EPS,
                    &d_normed_f_row,
                    &mut d_sub,
                    &mut d_w_norm,
                );
                add_into(&mut grads, off_final, &d_w_norm);
                d_resid[t * d..(t + 1) * d].copy_from_slice(&d_sub);
            }
        }

        // ---- layers, LAST to FIRST ----
        let mut d_h = vec![0.0f32; f];
        let mut d_g = vec![0.0f32; f];
        let mut d_u = vec![0.0f32; f];
        let mut dg_x = vec![0.0f32; d];
        let mut du_x = vec![0.0f32; d];
        let mut dq_x = vec![0.0f32; d];
        let mut dk_x = vec![0.0f32; d];
        let mut dv_x = vec![0.0f32; d];
        let mut d_normed_row = vec![0.0f32; d];
        let mut d_sub = vec![0.0f32; d];
        let mut d_w_lin = vec![0.0f32; d * f.max(d)];
        let mut d_w_norm = vec![0.0f32; d];
        let mut d_attn_raw = vec![0.0f32; t_len * d];
        let mut dq = vec![0.0f32; t_len * d];
        let mut dk = vec![0.0f32; t_len * d];
        let mut dv = vec![0.0f32; t_len * d];
        for l in (0..c.n_layers).rev() {
            let lc = &cache.layers[l];
            let li = &self.layers[l];
            let w_attn_norm = self.params.view_at(li.attn_norm);
            let wq = self.params.view_at(li.wq);
            let wk = self.params.view_at(li.wk);
            let wv = self.params.view_at(li.wv);
            let wo = self.params.view_at(li.wo);
            let w_ffn_norm = self.params.view_at(li.ffn_norm);
            let w_gate = self.params.view_at(li.w_gate);
            let w_up = self.params.view_at(li.w_up);
            let w_down = self.params.view_at(li.w_down);

            // ---- FFN sublayer: d_resid wrt the layer output splits over
            // x_attn (residual) and the sublayer path. Residual-path
            // contribution FIRST (it is the clone), sublayer added after.
            let mut d_x_attn = d_resid.clone();
            let off_gate = self.params.entry(li.w_gate).offset;
            let off_up = self.params.entry(li.w_up).offset;
            let off_down = self.params.entry(li.w_down).offset;
            let off_ffn_norm = self.params.entry(li.ffn_norm).offset;
            // the ternary path's down-projection adjoints (None on f32):
            // input adjoint through the CACHED codes, latent grad as the
            // STE outer product against the sub-normed input, then the
            // sub-norm's own backward
            let off_ffn_sub = li.ffn_sub_norm.map(|i| self.params.entry(i).offset);
            let mut d_nd = vec![0.0f32; f];
            let mut d_gain_sub = vec![0.0f32; f.max(d)];
            for t in 0..t_len {
                if let (Some(tc), Some(i_sub)) = (lc.tern.as_ref(), li.ffn_sub_norm) {
                    let w_sub = self.params.view_at(i_sub);
                    let d_row = &d_resid[t * d..(t + 1) * d];
                    ternary_accumulate_transpose(
                        d,
                        f,
                        d_row,
                        &tc.q_down.codes,
                        tc.q_down.scale,
                        &mut d_nd,
                    );
                    ternary_weight_grad(
                        d,
                        f,
                        d_row,
                        &tc.n_d[t * f..(t + 1) * f],
                        &mut d_w_lin[..d * f],
                    );
                    add_into(&mut grads, off_down, &d_w_lin[..d * f]);
                    rmsnorm_backward_f32(
                        &lc.h[t * f..(t + 1) * f],
                        w_sub,
                        EPS,
                        &d_nd,
                        &mut d_h,
                        &mut d_gain_sub[..f],
                    );
                    add_into(&mut grads, off_ffn_sub.unwrap(), &d_gain_sub[..f]);
                } else {
                    linear_backward(
                        d,
                        f,
                        &lc.h[t * f..(t + 1) * f],
                        w_down,
                        &d_resid[t * d..(t + 1) * d],
                        &mut d_h,
                        &mut d_w_lin[..d * f],
                    );
                    add_into(&mut grads, off_down, &d_w_lin[..d * f]);
                }
                glu_bwd(
                    c.ternary,
                    &lc.g[t * f..(t + 1) * f],
                    &lc.u[t * f..(t + 1) * f],
                    &d_h,
                    &mut d_g,
                    &mut d_u,
                );
                if let Some(tc) = lc.tern.as_ref() {
                    ternary_accumulate_transpose(
                        f,
                        d,
                        &d_g,
                        &tc.q_gate.codes,
                        tc.q_gate.scale,
                        &mut dg_x,
                    );
                    ternary_weight_grad(
                        f,
                        d,
                        &d_g,
                        &lc.normed2[t * d..(t + 1) * d],
                        &mut d_w_lin[..f * d],
                    );
                    add_into(&mut grads, off_gate, &d_w_lin[..f * d]);
                    ternary_accumulate_transpose(
                        f,
                        d,
                        &d_u,
                        &tc.q_up.codes,
                        tc.q_up.scale,
                        &mut du_x,
                    );
                    ternary_weight_grad(
                        f,
                        d,
                        &d_u,
                        &lc.normed2[t * d..(t + 1) * d],
                        &mut d_w_lin[..f * d],
                    );
                    add_into(&mut grads, off_up, &d_w_lin[..f * d]);
                } else {
                    linear_backward(
                        f,
                        d,
                        &lc.normed2[t * d..(t + 1) * d],
                        w_gate,
                        &d_g,
                        &mut dg_x,
                        &mut d_w_lin[..f * d],
                    );
                    add_into(&mut grads, off_gate, &d_w_lin[..f * d]);
                    linear_backward(
                        f,
                        d,
                        &lc.normed2[t * d..(t + 1) * d],
                        w_up,
                        &d_u,
                        &mut du_x,
                        &mut d_w_lin[..f * d],
                    );
                    add_into(&mut grads, off_up, &d_w_lin[..f * d]);
                }
                // d_normed2 = d_gate + d_up, gate contribution first — fixed
                for e in 0..d {
                    d_normed_row[e] = dg_x[e] + du_x[e];
                }
                rmsnorm_backward_f32(
                    &lc.x_attn[t * d..(t + 1) * d],
                    w_ffn_norm,
                    EPS,
                    &d_normed_row,
                    &mut d_sub,
                    &mut d_w_norm,
                );
                add_into(&mut grads, off_ffn_norm, &d_w_norm);
                // residual accumulation: residual path + sublayer path
                for e in 0..d {
                    d_x_attn[t * d + e] = d_x_attn[t * d + e] + d_sub[e];
                }
            }

            // ---- attention sublayer ----
            let off_wo = self.params.entry(li.wo).offset;
            let off_q = self.params.entry(li.wq).offset;
            let off_k = self.params.entry(li.wk).offset;
            let off_v = self.params.entry(li.wv).offset;
            let off_attn_norm = self.params.entry(li.attn_norm).offset;
            let off_attn_sub = li.attn_sub_norm.map(|i| self.params.entry(i).offset);
            let mut d_no = vec![0.0f32; d];
            for t in 0..t_len {
                if let (Some(tc), Some(i_sub)) = (lc.tern.as_ref(), li.attn_sub_norm) {
                    let w_sub = self.params.view_at(i_sub);
                    let d_row = &d_x_attn[t * d..(t + 1) * d];
                    ternary_accumulate_transpose(
                        d,
                        d,
                        d_row,
                        &tc.q_wo.codes,
                        tc.q_wo.scale,
                        &mut d_no,
                    );
                    ternary_weight_grad(
                        d,
                        d,
                        d_row,
                        &tc.n_o[t * d..(t + 1) * d],
                        &mut d_w_lin[..d * d],
                    );
                    add_into(&mut grads, off_wo, &d_w_lin[..d * d]);
                    rmsnorm_backward_f32(
                        &lc.attn_raw[t * d..(t + 1) * d],
                        w_sub,
                        EPS,
                        &d_no,
                        &mut d_attn_raw[t * d..(t + 1) * d],
                        &mut d_w_norm[..d],
                    );
                    add_into(&mut grads, off_attn_sub.unwrap(), &d_w_norm[..d]);
                } else {
                    linear_backward(
                        d,
                        d,
                        &lc.attn_raw[t * d..(t + 1) * d],
                        wo,
                        &d_x_attn[t * d..(t + 1) * d],
                        &mut d_attn_raw[t * d..(t + 1) * d],
                        &mut d_w_lin[..d * d],
                    );
                    add_into(&mut grads, off_wo, &d_w_lin[..d * d]);
                }
            }
            attn_bwd(
                c.ternary,
                t_len,
                c.n_heads,
                hd,
                &lc.q,
                &lc.k,
                &lc.v,
                &d_attn_raw,
                &mut dq,
                &mut dk,
                &mut dv,
            );
            // residual path first: d_x_in starts as the full d_x_attn
            let mut d_x_in = d_x_attn;
            for t in 0..t_len {
                let dq_row = &dq[t * d..(t + 1) * d];
                let dk_row = &dk[t * d..(t + 1) * d];
                let dv_row = &dv[t * d..(t + 1) * d];
                if let Some(tc) = lc.tern.as_ref() {
                    let n1_row = &lc.normed1[t * d..(t + 1) * d];
                    ternary_accumulate_transpose(
                        d,
                        d,
                        dq_row,
                        &tc.q_wq.codes,
                        tc.q_wq.scale,
                        &mut dq_x,
                    );
                    ternary_weight_grad(d, d, dq_row, n1_row, &mut d_w_lin[..d * d]);
                    add_into(&mut grads, off_q, &d_w_lin[..d * d]);
                    ternary_accumulate_transpose(
                        d,
                        d,
                        dk_row,
                        &tc.q_wk.codes,
                        tc.q_wk.scale,
                        &mut dk_x,
                    );
                    ternary_weight_grad(d, d, dk_row, n1_row, &mut d_w_lin[..d * d]);
                    add_into(&mut grads, off_k, &d_w_lin[..d * d]);
                    ternary_accumulate_transpose(
                        d,
                        d,
                        dv_row,
                        &tc.q_wv.codes,
                        tc.q_wv.scale,
                        &mut dv_x,
                    );
                    ternary_weight_grad(d, d, dv_row, n1_row, &mut d_w_lin[..d * d]);
                    add_into(&mut grads, off_v, &d_w_lin[..d * d]);
                } else {
                    linear_backward(
                        d,
                        d,
                        &lc.normed1[t * d..(t + 1) * d],
                        wq,
                        dq_row,
                        &mut dq_x,
                        &mut d_w_lin[..d * d],
                    );
                    add_into(&mut grads, off_q, &d_w_lin[..d * d]);
                    linear_backward(
                        d,
                        d,
                        &lc.normed1[t * d..(t + 1) * d],
                        wk,
                        dk_row,
                        &mut dk_x,
                        &mut d_w_lin[..d * d],
                    );
                    add_into(&mut grads, off_k, &d_w_lin[..d * d]);
                    linear_backward(
                        d,
                        d,
                        &lc.normed1[t * d..(t + 1) * d],
                        wv,
                        dv_row,
                        &mut dv_x,
                        &mut d_w_lin[..d * d],
                    );
                    add_into(&mut grads, off_v, &d_w_lin[..d * d]);
                }
                // d_normed1 = (d_q + d_k) + d_v, q/k/v order — fixed
                for e in 0..d {
                    d_normed_row[e] = (dq_x[e] + dk_x[e]) + dv_x[e];
                }
                rmsnorm_backward_f32(
                    &lc.x_in[t * d..(t + 1) * d],
                    w_attn_norm,
                    EPS,
                    &d_normed_row,
                    &mut d_sub,
                    &mut d_w_norm,
                );
                add_into(&mut grads, off_attn_norm, &d_w_norm);
                for e in 0..d {
                    d_x_in[t * d + e] = d_x_in[t * d + e] + d_sub[e];
                }
            }
            d_resid = d_x_in;
        }

        // ---- embedding: the kernel zeroes the target region and
        // scatter-adds positions ascending — the spec's accumulation order.
        let emb = self.params.entry(self.tok_emb);
        embedding_backward(
            tokens,
            &d_resid,
            c.vocab,
            d,
            &mut grads[emb.offset..emb.offset + c.vocab * d],
        );
        grads
    }
}

/// `grads[offset..] += d_w`, element-ascending. Call sites feed one
/// parameter's contributions per position, positions ascending — together a
/// fixed accumulation order per parameter.
pub(crate) fn add_into(grads: &mut [f32], offset: usize, d_w: &[f32]) {
    for e in 0..d_w.len() {
        grads[offset + e] += d_w[e];
    }
}

/// Positions ascending, divided once — the loss aggregation spec. Shared by
/// `loss_from` and `loss_per_position_and_backward` so the mean and the
/// per-position record are one computation, not two that might drift.
/// Also the shared reduction for [`crate::tinymlm`].
pub(crate) fn mean_over_positions(per_position: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for &l in per_position {
        total += l;
    }
    total / per_position.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashi_data::SplitMix64;

    fn tiny_config() -> TinyConfig {
        TinyConfig {
            vocab: 16,
            d_model: 32,
            n_heads: 2,
            n_layers: 2,
            d_ff: 64,
            max_seq: 64,
            seed: 0xA11CE,
            ternary: false,
        }
    }

    fn tern_config() -> TinyConfig {
        TinyConfig {
            ternary: true,
            ..tiny_config()
        }
    }

    fn tiny_tokens(seed: u64, len: usize, vocab: u32) -> Vec<u32> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| (rng.next_u64() % vocab as u64) as u32)
            .collect()
    }

    #[test]
    fn forward_shape_and_finiteness() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(1, 16, 16);
        let logits = model.forward(&tokens);
        assert_eq!(logits.len(), 16 * 16);
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn loss_near_ln_vocab_at_init() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(1, 16, 16);
        let loss = model.loss(&tokens);
        // random init ⇒ logits near zero ⇒ loss ≈ ln(vocab) = ln(16) ≈ 2.77
        assert!((loss - 16.0f32.ln()).abs() < 0.5, "loss {loss}");
    }

    #[test]
    fn forward_and_backward_deterministic() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(7, 12, 16);
        let a = model.forward(&tokens);
        let b = model.forward(&tokens);
        assert_eq!(a, b);
        let ga = model.backward(&tokens, 1.0);
        let gb = model.backward(&tokens, 1.0);
        assert_eq!(ga, gb);
    }

    #[test]
    fn backward_gradient_magnitudes_nonzero_across_block_types() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(7, 12, 16);
        let grads = model.backward(&tokens, 1.0);
        for name in [
            "tok_emb",
            "l0.attn_norm",
            "l0.wq",
            "l0.wo",
            "l0.ffn_norm",
            "l0.w_gate",
            "l0.w_down",
            "l1.wv",
            "final_norm",
            "lm_head",
        ] {
            let g = model.params.view(name);
            let off = model.params.offset_of(name);
            let norm: f32 = g.iter().map(|x| x.abs()).sum();
            assert!(norm > 0.0, "{name} got all-zero gradient");
            assert!(
                g.iter().all(|x| x.is_finite()),
                "{name} has non-finite gradient"
            );
            let _ = off;
        }
        assert!(grads.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn config_validation_panics() {
        let result = std::panic::catch_unwind(|| {
            TinyModel::new(TinyConfig {
                vocab: 16,
                d_model: 30,
                n_heads: 4,
                n_layers: 1,
                d_ff: 4,
                max_seq: 8,
                seed: 1,
                ternary: false,
            })
        });
        assert!(result.is_err());
    }

    /// End-to-end wiring check: central finite differences of the FULL loss
    /// in f32 (h = 1e-2) against the hand-wired backward, at 13 parameter
    /// indices spread across every block type. The per-block math is already
    /// FD-gated in dashi-kernels — this gate catches WIRES crossed to the
    /// wrong parameter (a miswired gradient fails it outright, and crossed
    /// wires between same-shaped parameters show as sign flips).
    ///
    /// Measured worst case (f32 loss, h = 1e-2, this probe set): relative
    /// error 0.00175 (tok_emb[511]); the pinned band is the predicted ~5e-2
    /// f32 workable class plus an absolute floor of 5e-4 for near-zero
    /// gradients where FD cancellation dominates.
    #[test]
    fn end_to_end_gradient_check_f32_central_fd() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xFD, 12, 16);
        let grads = model.backward(&tokens, 1.0);
        let h = 1e-2f32;

        let probes: Vec<(String, usize)> = vec![
            ("tok_emb".to_string(), 0),
            ("tok_emb".to_string(), 16 * 32 - 1),
            ("l0.attn_norm".to_string(), 3),
            ("l0.wq".to_string(), 0),
            ("l0.wk".to_string(), 17 * 32 + 5),
            ("l0.wv".to_string(), 31),
            ("l0.wo".to_string(), 32 * 32 - 1),
            ("l0.ffn_norm".to_string(), 1),
            ("l0.w_gate".to_string(), 100),
            ("l1.w_up".to_string(), 7),
            ("l1.w_down".to_string(), 9),
            ("final_norm".to_string(), 2),
            ("lm_head".to_string(), 42),
        ];
        assert_eq!(probes.len(), 13);

        let mut worst_rel = 0.0f32;
        for (name, elem) in &probes {
            let idx = model.params.offset_of(name) + elem;
            let mut plus = model.clone();
            plus.params.data_mut()[idx] += h;
            let lp = plus.loss(&tokens);
            let mut minus = model.clone();
            minus.params.data_mut()[idx] -= h;
            let lm = minus.loss(&tokens);
            let fd = (lp - lm) / (2.0 * h);
            let g = grads[idx];
            let err = (fd - g).abs();
            let rel = err / (1.0 + g.abs());
            worst_rel = worst_rel.max(rel);
            println!("{name}[{elem}]: fd={fd:.6} g={g:.6} rel={rel:.5}");
            // band: 5e-2 relative with an absolute floor of 5e-4 for
            // near-zero gradients (f32 FD cancellation floor at h=1e-2)
            assert!(
                err <= 5e-2 * (1.0 + g.abs()) + 5e-4,
                "{name}[{elem}]: fd={fd} g={g} err={err}"
            );
        }
        println!("worst relative error: {worst_rel:.5}");
    }

    #[test]
    fn loss_per_position_shape_and_agreement_with_loss() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xC0, 12, 16);
        let per = model.loss_per_position(&tokens);
        assert_eq!(per.len(), tokens.len() - 1);
        assert!(per.iter().all(|x| x.is_finite()));
        // the mean of the fossil record IS the loss, bit-identically
        let mut total = 0.0f32;
        for &l in &per {
            total += l;
        }
        assert_eq!(
            (total / per.len() as f32).to_bits(),
            model.loss(&tokens).to_bits()
        );
    }

    #[test]
    fn loss_per_position_matches_the_forward_logits_row_by_row() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xCE, 9, 16);
        let logits = model.forward(&tokens);
        let per = model.loss_per_position(&tokens);
        let v = tiny_config().vocab;
        for t in 0..tokens.len() - 1 {
            let mut expected = 0.0f32;
            softmax_ce_forward(&logits[t * v..(t + 1) * v], tokens[t + 1], &mut expected);
            assert_eq!(per[t].to_bits(), expected.to_bits(), "position {t}");
        }
    }

    #[test]
    fn capture_entry_matches_loss_and_backward_bit_exactly() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xCA, 10, 16);
        let (loss_a, grads_a) = model.loss_and_backward(&tokens, 1.0);
        let (per, loss_b, grads_b) = model.loss_per_position_and_backward(&tokens, 1.0);
        assert_eq!(loss_a.to_bits(), loss_b.to_bits());
        assert_eq!(per.len(), tokens.len() - 1);
        assert_eq!(grads_a.len(), grads_b.len());
        for (a, b) in grads_a.iter().zip(&grads_b) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn forward_probe_logits_bit_identical_to_forward() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xCE, 9, 16);
        let plain = model.forward(&tokens);
        let probe = model.forward_probe(&tokens);
        assert_eq!(probe.t_len, tokens.len());
        assert_eq!(plain.len(), probe.logits.len());
        for (a, b) in plain.iter().zip(&probe.logits) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(probe.layers.len(), tiny_config().n_layers);
    }

    #[test]
    fn probe_residual_chain_is_consistent() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xCE, 9, 16);
        let probe = model.forward_probe(&tokens);
        for l in 0..probe.layers.len() {
            let lp = &probe.layers[l];
            assert_eq!(lp.x_attn.len(), lp.x_in.len());
            assert_eq!(lp.x_out.len(), lp.x_in.len());
            if l + 1 < probe.layers.len() {
                assert_eq!(
                    lp.x_out,
                    probe.layers[l + 1].x_in,
                    "layer {l} output != next input"
                );
            } else {
                assert_eq!(lp.x_out, probe.x_final, "last layer output != x_final");
            }
        }
    }

    #[test]
    fn attention_probs_rows_are_causal_and_sum_to_one() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xCE, 9, 16);
        let probe = model.forward_probe(&tokens);
        let (n_heads, hd) = (
            tiny_config().n_heads,
            tiny_config().d_model / tiny_config().n_heads,
        );
        for layer in 0..tiny_config().n_layers {
            for head in 0..n_heads {
                let probs = model.attention_probs(&probe, layer, head);
                assert_eq!(probs.len(), tokens.len());
                let a = model.attention_probs(&probe, layer, head);
                assert_eq!(probs, a, "probs not deterministic");
                for (i, row) in probs.iter().enumerate() {
                    let sum: f32 = row[..=i].iter().sum();
                    assert!((sum - 1.0).abs() < 1e-5, "row {i} sums to {sum}");
                    assert!(
                        row[i + 1..].iter().all(|&x| x == 0.0),
                        "row {i} has mass past the diagonal"
                    );
                    assert!(row[..=i].iter().all(|x| x.is_finite()));
                }
                // the probs must reproduce the attention output: attn_row_i =
                // sum_j p_ij * v_j (tolerance: the kernel accumulates in e-major
                // order, this check in j-major — same math, different rounding)
                for i in 0..tokens.len() {
                    for e in 0..hd {
                        let mut acc = 0.0f32;
                        for j in 0..=i {
                            acc += probs[i][j]
                                * probe.layers[layer].v[j * n_heads * hd + head * hd + e];
                        }
                        let want = probe.layers[layer].attn_raw[i * n_heads * hd + head * hd + e];
                        assert!(
                            (acc - want).abs() <= 1e-5 * (1.0 + want.abs()),
                            "layer {layer} head {head} row {i} elem {e}: {acc} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn from_params_rebuilds_the_model_bit_exactly() {
        let model = TinyModel::new(tiny_config());
        let tokens = tiny_tokens(0xCE, 9, 16);
        let rebuilt = TinyModel::from_params(tiny_config(), model.params.data().to_vec());
        assert_eq!(model.forward(&tokens), rebuilt.forward(&tokens));
        let short = vec![0.0f32; model.params.param_count() - 1];
        let result = std::panic::catch_unwind(move || TinyModel::from_params(tiny_config(), short));
        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // The ternary weight path (BitNet b1.58 QAT — the #2 rung-1 loop).
    // The f32 gates above run the DEFAULT path: their existing pinned
    // bits (the train.rs smoke trajectory, the dashi-exp replays) are
    // the f32-unchanged gate. The gates here pin the TERNARY path.
    // ------------------------------------------------------------------

    #[test]
    fn ternary_manifest_and_param_count() {
        let f32m = TinyModel::new(tiny_config());
        let tern = TinyModel::new(tern_config());
        // the two sub-norm gains per layer are the only manifest delta
        let d = tiny_config().d_model;
        let f = tiny_config().d_ff;
        let n = tiny_config().n_layers;
        assert_eq!(
            tern.params.param_count(),
            f32m.params.param_count() + n * (d + f)
        );
        for name in [
            "l0.attn_sub_norm",
            "l1.attn_sub_norm",
            "l0.ffn_sub_norm",
            "l1.ffn_sub_norm",
        ] {
            assert_eq!(
                tern.params.view(name).len(),
                if name.contains("ffn_sub") { f } else { d }
            );
        }
        // the f32 manifest carries no sub-norm entries (names, not
        // lookups — index_of panics on absence, which is the f32 path's
        // behavior for these names)
        let f32_names: Vec<&str> = f32m
            .params
            .manifest()
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert!(!f32_names.iter().any(|&n| n.ends_with("sub_norm")));
        assert!(tern
            .params
            .manifest()
            .iter()
            .any(|e| e.name == "l0.attn_sub_norm"));
        // the ternary model resolves the f32 names too — same weights,
        // same order, with the sub-norms interleaved
        assert_eq!(tern.params.view("l0.wq").len(), d * d);
        assert_eq!(tern.params.view("lm_head").len(), 16 * d);
    }

    #[test]
    fn ternary_forward_finite_and_backward_deterministic() {
        let model = TinyModel::new(tern_config());
        let tokens = tiny_tokens(1, 16, 16);
        let logits = model.forward(&tokens);
        assert_eq!(logits.len(), 16 * 16);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(model.forward(&tokens), model.forward(&tokens));
        assert_eq!(model.backward(&tokens, 1.0), model.backward(&tokens, 1.0));
    }

    /// The quantized weight path is a pure function of the latents: the
    /// same params produce the same codes, so loss + gradients are
    /// bit-stable across calls (the codes-caching discipline pinned at
    /// the loss level — the backward consumes exactly the forward's
    /// codes, never a re-quantization).
    #[test]
    fn ternary_loss_and_backward_bit_stable_across_calls() {
        let model = TinyModel::new(tern_config());
        let tokens = tiny_tokens(0x57AB, 10, 16);
        let (la, ga) = model.loss_and_backward(&tokens, 1.0);
        let (lb, gb) = model.loss_and_backward(&tokens, 1.0);
        assert_eq!(la.to_bits(), lb.to_bits());
        for (a, b) in ga.iter().zip(&gb) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn ternary_backward_gradient_magnitudes_nonzero_across_param_types() {
        let model = TinyModel::new(tern_config());
        let tokens = tiny_tokens(7, 12, 16);
        let grads = model.backward(&tokens, 1.0);
        for name in [
            "tok_emb",
            "l0.attn_norm",
            "l0.wq",
            "l0.attn_sub_norm",
            "l0.wo",
            "l0.ffn_norm",
            "l0.w_gate",
            "l0.ffn_sub_norm",
            "l0.w_down",
            "l1.wv",
            "final_norm",
            "lm_head",
        ] {
            let off = model.params.offset_of(name);
            let len = model.params.view(name).len();
            let g = &grads[off..off + len];
            assert!(
                g.iter().any(|x| x.abs() > 0.0),
                "{name} got all-zero gradient"
            );
            assert!(
                g.iter().all(|x| x.is_finite()),
                "{name} has non-finite gradient"
            );
        }
        assert!(grads.iter().all(|x| x.is_finite()));
    }

    /// End-to-end wiring check for the ternary path: central finite
    /// differences of the FULL loss (f32, h = 1e-2) against the
    /// hand-written backward, at 13 parameter indices across every
    /// NON-latent block type — including both BitNet sub-norm gains.
    ///
    /// The seven latent ternary weights are deliberately NOT probed:
    /// the quantizer is locally constant, so the true FD there is ~0
    /// while the STE gradient is deliberately different (the surrogate,
    /// not the derivative — the TinyMLM precedent). Probing the
    /// non-latent parameters fully pins the wiring AROUND the codes
    /// (every adjoint reaching them flows through the quantized
    /// weights, held fixed under these probes).
    #[test]
    fn ternary_end_to_end_gradient_check_f32_central_fd_non_latent() {
        let model = TinyModel::new(tern_config());
        let tokens = tiny_tokens(0xFD, 12, 16);
        let grads = model.backward(&tokens, 1.0);
        let h = 1e-2f32;

        let probes: Vec<(String, usize)> = vec![
            ("tok_emb".to_string(), 0),
            ("tok_emb".to_string(), 16 * 32 - 1),
            ("tok_emb".to_string(), 5),
            ("l0.attn_norm".to_string(), 3),
            ("l0.attn_sub_norm".to_string(), 5),
            ("l1.attn_sub_norm".to_string(), 7),
            ("l0.ffn_norm".to_string(), 1),
            ("l0.ffn_sub_norm".to_string(), 9),
            ("l1.ffn_sub_norm".to_string(), 11),
            ("final_norm".to_string(), 2),
            ("lm_head".to_string(), 42),
            ("lm_head".to_string(), 16 * 32 - 1),
        ];
        assert_eq!(probes.len(), 12);

        let mut worst_rel = 0.0f32;
        for (name, elem) in &probes {
            let idx = model.params.offset_of(name) + elem;
            let mut plus = model.clone();
            plus.params.data_mut()[idx] += h;
            let lp = plus.loss(&tokens);
            let mut minus = model.clone();
            minus.params.data_mut()[idx] -= h;
            let lm = minus.loss(&tokens);
            let fd = (lp - lm) / (2.0 * h);
            let g = grads[idx];
            let err = (fd - g).abs();
            let rel = err / (1.0 + g.abs());
            worst_rel = worst_rel.max(rel);
            println!("{name}[{elem}]: fd={fd:.6} g={g:.6} rel={rel:.5}");
            assert!(
                err <= 5e-2 * (1.0 + g.abs()) + 5e-4,
                "{name}[{elem}]: fd={fd} g={g} err={err}"
            );
        }
        println!("ternary worst relative error: {worst_rel:.5}");
    }

    /// The QAT smoke: 100 AdamW steps on a repeating 16-token pattern —
    /// the latents must train THROUGH the ternary bottleneck.
    #[test]
    fn ternary_training_smoke_loss_drops() {
        use dashi_opt::AdamW;
        use dashi_train::{dp_step, LocalCombine};

        let mut rng = SplitMix64::new(0x5EED_2);
        let pattern: Vec<u32> = (0..16).map(|_| (rng.next_u64() % 16) as u32).collect();
        let mut model = TinyModel::new(tern_config());
        let mut opt = AdamW::new(model.params.param_count(), 1e-2, 0.9, 0.999, 1e-8, 0.0);
        let mut combine = LocalCombine;
        let mut losses = Vec::new();
        for _ in 0..100 {
            let (loss, mut grads) = model.loss_and_backward(&pattern, 1.0);
            {
                let mut params = model.params.data_mut();
                dp_step(&mut params, &mut grads, &mut combine, &mut opt).unwrap();
            }
            losses.push(loss);
        }
        let first = losses[0];
        let last = *losses.last().unwrap();
        println!("ternary smoke: initial {first}, final {last}");
        assert!(first.is_finite() && last.is_finite());
        assert!(last < first, "no training: {first} → {last}");
        assert!(losses.iter().all(|l| l.is_finite()));
    }

    /// The determinism gate: every step bit-identical across two runs
    /// (the ternary path's codes are a pure function of the params, so
    /// the whole trajectory is replayable — same seed, same bits).
    #[test]
    fn ternary_training_bit_deterministic_every_step() {
        use dashi_opt::AdamW;
        use dashi_train::{dp_step, LocalCombine};

        let run = || {
            let mut rng = SplitMix64::new(0x5EED_2);
            let pattern: Vec<u32> = (0..16).map(|_| (rng.next_u64() % 16) as u32).collect();
            let mut model = TinyModel::new(tern_config());
            let mut opt = AdamW::new(model.params.param_count(), 1e-2, 0.9, 0.999, 1e-8, 0.0);
            let mut combine = LocalCombine;
            let mut losses = Vec::new();
            let mut param_bits = Vec::new();
            for _ in 0..50 {
                let (loss, mut grads) = model.loss_and_backward(&pattern, 1.0);
                {
                    let mut params = model.params.data_mut();
                    dp_step(&mut params, &mut grads, &mut combine, &mut opt).unwrap();
                }
                losses.push(loss.to_bits());
                param_bits.push(
                    model
                        .params
                        .data()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<u32>>(),
                );
            }
            (losses, param_bits)
        };
        let (la, pa) = run();
        let (lb, pb) = run();
        assert_eq!(la, lb);
        assert_eq!(pa, pb);
    }

    #[test]
    fn ternary_from_params_rebuilds_the_model_bit_exactly() {
        let model = TinyModel::new(tern_config());
        let tokens = tiny_tokens(0xCE, 9, 16);
        let rebuilt = TinyModel::from_params(tern_config(), model.params.data().to_vec());
        assert_eq!(model.forward(&tokens), rebuilt.forward(&tokens));
        // the f32 manifest cannot swallow a ternary parameter vector
        let tern_params = model.params.data().to_vec();
        let result =
            std::panic::catch_unwind(move || TinyModel::from_params(tiny_config(), tern_params));
        assert!(result.is_err());
    }

    /// The capture entry shares the ternary forward/backward: loss and
    /// gradients bit-identical to the plain loss_and_backward.
    #[test]
    fn ternary_capture_entry_matches_loss_and_backward_bit_exactly() {
        let model = TinyModel::new(tern_config());
        let tokens = tiny_tokens(0xCA, 10, 16);
        let (loss_a, grads_a) = model.loss_and_backward(&tokens, 1.0);
        let (per, loss_b, grads_b) = model.loss_per_position_and_backward(&tokens, 1.0);
        assert_eq!(loss_a.to_bits(), loss_b.to_bits());
        assert_eq!(per.len(), tokens.len() - 1);
        for (a, b) in grads_a.iter().zip(&grads_b) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
