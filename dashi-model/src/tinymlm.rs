//! TinyMLM — dashi's first MatMul-free model (arXiv:2406.02528): an MLGRU
//! recurrent token mixer + ternary SwiGLU channel mixer, the architecture
//! round of the scale-ladder program.
//!
//! Architecture (pre-norm, ONE fixed order, the paper's §6.3 forms):
//!
//! ```text
//! resid = embedding(tokens)                        (f32)
//! per layer:
//!   n1   = RMSNorm_attn(resid)
//!   mixer (the paper's MLGRU, single-head, h_{-1} = 0):
//!     a_f[t] = BitLinear_f(n1[t]) + b_f;   f[t] = σ(a_f[t])
//!     a_c[t] = BitLinear_c(n1[t]) + b_c;   c[t] = τ(a_c[t])   (τ = SiLU)
//!     h[t]   = f[t] ⊙ h[t-1] + (1 − f[t]) ⊙ c[t]
//!     a_g[t] = BitLinear_g(n1[t]) + b_g
//!     op[t]  = a_g[t] ⊙ σ(h[t])
//!     o[t]   = BitLinear_o(op[t]) + b_o
//!   resid = resid + o                              (residual first)
//!   n2   = RMSNorm_ffn(resid)
//!   ffn (the paper's §6.3.2 channel mixer — no biases there):
//!     gt = BitLinear_gate(n2);  up = BitLinear_up(n2)
//!     p  = τ(gt) ⊙ up
//!     d  = BitLinear_down(p)
//!   resid = resid + d
//! logits = lm_head(RMSNorm_final(resid))           (f32)
//! ```
//!
//! where `BitLinear_x(y) = (RMSNorm_gain_x(y)) ⊛ W̃_x` is the paper's
//! fused BitLinear (Algorithm 1): a LEARNED RMSNorm before every ternary
//! projection (the BitNet stability requirement), latent full-precision
//! weights quantized per-forward by absmean —
//! `scale = mean(|W|)` (clamped ≥ 1e-5), `code = clamp(round(W/scale))`,
//! effective weight `code·scale ∈ {−scale, 0, +scale}` — and ⊛ the
//! add/sub/skip accumulate ([`dashi_kernels::ternary`]). The paper keeps
//! embedding + un-embedding f32; so does this model (the reference's
//! released checkpoints ternarize lm_head — a documented divergence; see
//! the module docs' fidelity notes).
//!
//! FIDELITY NOTES (paper = spec; ambiguity → choice, documented):
//! - The paper's τ is SiLU (not the original GRU's tanh) — implemented as
//!   SiLU.
//! - The paper's §6.3.1 last paragraph mentions a cummax/lower-bound on
//!   the forget gate "omitted for brevity"; OMITTED here too (single-digit
//!   layer counts at science scale — the deepest-layer stability it buys
//!   is not in play; revisitable at rung 1+).
//! - The reference `weight_quant` clamps the absmean away from zero
//!   (min 1e-5) and rounds half-to-even (torch); we clamp identically and
//!   round half-away-from-zero (`f32::round`) — exact-tie cases only.
//! - Activations stay f32 (the reference's vanilla BitLinear path; the
//!   int8 activation quant of its fused GPU path is a follow-up).
//! - Biases: the MLGRU equations carry b_f/b_c/b_g/b_o (implemented,
//!   zero-init like the reference); the channel mixer's equations carry
//!   none (none implemented).
//!
//! QAT/STE: training carries the LATENT weights; every forward quantizes
//! them (cached in the ForwardCache — the backward consumes exactly the
//! forward's codes, never a re-quantization). Gradients reach the latents
//! through the straight-through estimator: input adjoints flow through
//! the QUANTIZED weights (W̃ᵀ), latent grads are the outer product
//! `d_y ⊗ x_normed` as if round+clamp were the identity. The STE is a
//! definition, not the true derivative — the end-to-end FD gate therefore
//! probes the NON-latent parameters (where the quantized weights are
//! locally constant and the backward is the exact gradient); the latent
//! path is gated by the kernel-level adjoint tests + the training smoke.
//!
//! The order-faithful choices that ARE observable in f32, fixed here and
//! pinned by gates (mirroring [`crate::tiny`]):
//! - residual add `resid + block_out` (residual first); backward split
//!   `d_resid + d_sublayer` (residual first);
//! - mixer gate adjoints combine in f, c, g order (`(d_f + d_c) + d_g`);
//!   FFN in gate, up order;
//! - the recurrence forward unrolls t ASCENDING; the backward's state
//!   adjoint chain runs t DESCENDING (mathematically forced — `d_h_t`
//!   receives `f_{t+1}·d_h_{t+1}` from the future); every PARAMETER
//!   gradient accumulates t ASCENDING;
//! - loss aggregation: per-position sum ascending, divide once.

#[cfg(not(feature = "cutile"))]
use dashi_kernels::glu::{silu_glu_backward, silu_glu_forward};
use dashi_kernels::linear::{linear_backward, linear_forward};
#[cfg(not(feature = "cutile"))]
use dashi_kernels::loss::{softmax_ce_backward, softmax_ce_forward};
#[cfg(not(feature = "cutile"))]
use dashi_kernels::mlgru::{mlgru_backward, mlgru_forward};
use dashi_kernels::rmsnorm::{rmsnorm_backward_f32, rmsnorm_forward_f32};
use dashi_kernels::ternary::{
    ternary_accumulate, ternary_accumulate_transpose, ternary_weight_grad,
};

use crate::param_store::{Init, ParamSpec, ParamStore};
use crate::tiny::{add_into, mean_over_positions, QuantW};

/// The mixer recurrence dispatch (dashi #4 M1a): under `cutile` the
/// t-scan dispatcher (the G20-gated GPU kernels when the state is
/// initialized, the CPU bitexact companion otherwise — BOTH arms the
/// bitexact class, so ON≡OFF holds bit-for-bit; a cutile tinymlm run is
/// a NEW experiment identity by declaration); feature-off keeps the
/// production libm kernels verbatim. THE IDENTITY SWAP ROUND
/// (2027-01-02, the master's prioritization ruling) extends the
/// tinymlm seam set: the silu-glu + softmax-CE sites join the bitexact
/// class in BOTH arms (the glu/ce dispatch helpers below) — the
/// gen-2-mlm identity {MLGRU, silu-glu, softmax-CE}; the M-series
/// anchor is the OLD identity's record (preserved, never replayed
/// under this build).
#[cfg(feature = "cutile")]
fn mixer_fwd(
    layer: usize,
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h: &mut [f32],
    op: &mut [f32],
) {
    crate::tinymlm_gpu::forward_mixer(layer, t_len, d, a_f, a_c, a_g, h, op);
}

#[cfg(not(feature = "cutile"))]
fn mixer_fwd(
    _layer: usize,
    t_len: usize,
    d: usize,
    a_f: &[f32],
    a_c: &[f32],
    a_g: &[f32],
    h: &mut [f32],
    op: &mut [f32],
) {
    mlgru_forward(t_len, d, a_f, a_c, a_g, h, op);
}

/// The mixer backward dispatch — the twin of [`mixer_fwd`] (the
/// state-adjoint chain t-descending; the GPU arm reads the forward's
/// device-resident h, the host cache slot is never consulted).
#[cfg(feature = "cutile")]
#[allow(clippy::too_many_arguments)]
fn mixer_bwd(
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
    crate::tinymlm_gpu::backward_mixer(
        layer, t_len, d, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g,
    );
}

#[cfg(not(feature = "cutile"))]
#[allow(clippy::too_many_arguments)]
fn mixer_bwd(
    _layer: usize,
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
    mlgru_backward(t_len, d, a_f, a_c, a_g, h, d_op, d_a_f, d_a_c, d_a_g);
}

// The glu-site dispatch (dashi #4, the identity swap round, the
// master's prioritization): under `cutile` the bitexact companions
// (the silu-glu rung's construction — glu.rs's op sequences verbatim,
// the ONE exp site the shared fixed-order polynomial); feature-off
// keeps the production libm forms verbatim. BOTH arms of a cutile
// build run the same class, so ON≡OFF holds bit-for-bit — and a
// cutile tinymlm run is a NEW experiment identity BY DECLARATION (the
// seam set extends {MLGRU} -> {MLGRU, silu-glu, softmax-CE}; the
// M-series anchor is the OLD identity's record, preserved — never
// byte-compared across identities).
#[cfg(feature = "cutile")]
fn glu_fwd_site(g: &[f32], u: &[f32], out: &mut [f32]) {
    dashi_kernels::cutile_rung4::silu_glu_forward_bitexact(g, u, out);
}

#[cfg(not(feature = "cutile"))]
fn glu_fwd_site(g: &[f32], u: &[f32], out: &mut [f32]) {
    silu_glu_forward(g, u, out);
}

#[cfg(feature = "cutile")]
fn glu_bwd_site(g: &[f32], u: &[f32], d_out: &[f32], d_g: &mut [f32], d_u: &mut [f32]) {
    dashi_kernels::cutile_rung4::silu_glu_backward_bitexact(g, u, d_out, d_g, d_u);
}

#[cfg(not(feature = "cutile"))]
fn glu_bwd_site(g: &[f32], u: &[f32], d_out: &[f32], d_g: &mut [f32], d_u: &mut [f32]) {
    silu_glu_backward(g, u, d_out, d_g, d_u);
}

#[cfg(feature = "cutile")]
fn ce_fwd_site(logits: &[f32], target: u32, loss: &mut f32) {
    dashi_kernels::cutile_rung4::softmax_ce_forward_bitexact(logits, target as usize, loss);
}

#[cfg(not(feature = "cutile"))]
fn ce_fwd_site(logits: &[f32], target: u32, loss: &mut f32) {
    softmax_ce_forward(logits, target, loss);
}

#[cfg(feature = "cutile")]
fn ce_bwd_site(logits: &[f32], target: u32, d_loss: f32, d_logits: &mut [f32]) {
    dashi_kernels::cutile_rung4::softmax_ce_backward_bitexact(
        logits,
        target as usize,
        d_loss,
        d_logits,
    );
}

#[cfg(not(feature = "cutile"))]
fn ce_bwd_site(logits: &[f32], target: u32, d_loss: f32, d_logits: &mut [f32]) {
    softmax_ce_backward(logits, target, d_loss, d_logits);
}

/// RMSNorm epsilon — matches the kernel fixtures / the paper's 1e-6.
const EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct TinyMLMConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq: usize,
    pub seed: u64,
}

/// Manifest indices for one mixer's four BitLinears.
#[derive(Debug, Clone)]
struct MixerIdx {
    w_f: usize,
    gain_f: usize,
    b_f: usize,
    w_c: usize,
    gain_c: usize,
    b_c: usize,
    w_g: usize,
    gain_g: usize,
    b_g: usize,
    w_o: usize,
    gain_o: usize,
    b_o: usize,
}

/// Manifest indices for the channel mixer's three BitLinears.
#[derive(Debug, Clone)]
struct FfnIdx {
    w_gate: usize,
    gain_gate: usize,
    w_up: usize,
    gain_up: usize,
    w_down: usize,
    gain_down: usize,
}

#[derive(Debug, Clone)]
struct LayerIdx {
    attn_norm: usize,
    mixer: MixerIdx,
    ffn_norm: usize,
    ffn: FfnIdx,
}

/// The MatMul-free LM over the flat [`ParamStore`].
#[derive(Debug, Clone)]
pub struct TinyMLM {
    config: TinyMLMConfig,
    pub params: ParamStore,
    tok_emb: usize,
    layers: Vec<LayerIdx>,
    final_norm: usize,
    lm_head: usize,
}

/// One layer's forward intermediates (cache, not recompute — the backward
/// consumes exactly the forward's values, including the quantized codes).
struct LayerCache {
    x_in: Vec<f32>,
    n1: Vec<f32>,
    nf: Vec<f32>,
    nc: Vec<f32>,
    ng: Vec<f32>,
    a_f: Vec<f32>,
    a_c: Vec<f32>,
    a_g: Vec<f32>,
    h: Vec<f32>,
    op: Vec<f32>,
    no: Vec<f32>,
    x_attn: Vec<f32>,
    n2: Vec<f32>,
    ngate: Vec<f32>,
    nup: Vec<f32>,
    gt: Vec<f32>,
    up: Vec<f32>,
    p: Vec<f32>,
    nd: Vec<f32>,
    q_f: QuantW,
    q_c: QuantW,
    q_g: QuantW,
    q_o: QuantW,
    q_gate: QuantW,
    q_up: QuantW,
    q_down: QuantW,
}

struct ForwardCache {
    layers: Vec<LayerCache>,
    x_final: Vec<f32>,
    normed_f: Vec<f32>,
    logits: Vec<f32>,
}

impl TinyMLM {
    /// Build the model: manifest in a FIXED order (tok_emb, then per layer
    /// attn_norm / mixer f-c-g-o (w, gain, b each) / ffn_norm /
    /// ffn gate-up-down (w, gain each), then final_norm / lm_head),
    /// initialized from `config.seed`.
    ///
    /// Init scales (the house fan_in discipline):
    /// - latent ternary weights: `FanIn(k)` with k the weight's input
    ///   width — the classic `1/√fan_in` (a uniform latent at this scale
    ///   quantizes to ~50% ±1 / 50% 0 codes);
    /// - every RMSNorm gain (block norms + BitLinear-internal norms):
    ///   `FanIn(1)`;
    /// - mixer biases: `Constant(0.0)` — the reference zero-inits biases;
    /// - tok_emb: `Constant(0.02)` (GPT-2); lm_head: `FanIn(d)`.
    pub fn new(config: TinyMLMConfig) -> Self {
        assert!(config.vocab >= 1, "vocab must be >= 1");
        assert!(config.d_model >= 1, "d_model must be >= 1");
        assert!(config.n_layers >= 1, "n_layers must be >= 1");
        assert!(config.d_ff >= 1, "d_ff must be >= 1");
        assert!(
            config.max_seq >= 2,
            "max_seq must allow a (input, target) pair"
        );

        let d = config.d_model;
        let f = config.d_ff;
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
            for g in ["f", "c", "g", "o"] {
                specs.push(ParamSpec::new(
                    format!("l{l}.mixer.w_{g}"),
                    vec![d, d],
                    Init::FanIn(d),
                ));
                specs.push(ParamSpec::new(
                    format!("l{l}.mixer.gain_{g}"),
                    vec![d],
                    Init::FanIn(1),
                ));
                specs.push(ParamSpec::new(
                    format!("l{l}.mixer.b_{g}"),
                    vec![d],
                    Init::Constant(0.0),
                ));
            }
            specs.push(ParamSpec::new(
                format!("l{l}.ffn_norm"),
                vec![d],
                Init::FanIn(1),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn.w_gate"),
                vec![f, d],
                Init::FanIn(d),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn.gain_gate"),
                vec![d],
                Init::FanIn(1),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn.w_up"),
                vec![f, d],
                Init::FanIn(d),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn.gain_up"),
                vec![d],
                Init::FanIn(1),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn.w_down"),
                vec![d, f],
                Init::FanIn(f),
            ));
            specs.push(ParamSpec::new(
                format!("l{l}.ffn.gain_down"),
                vec![f],
                Init::FanIn(1),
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
                mixer: MixerIdx {
                    w_f: next(&format!("l{l}.mixer.w_f")),
                    gain_f: next(&format!("l{l}.mixer.gain_f")),
                    b_f: next(&format!("l{l}.mixer.b_f")),
                    w_c: next(&format!("l{l}.mixer.w_c")),
                    gain_c: next(&format!("l{l}.mixer.gain_c")),
                    b_c: next(&format!("l{l}.mixer.b_c")),
                    w_g: next(&format!("l{l}.mixer.w_g")),
                    gain_g: next(&format!("l{l}.mixer.gain_g")),
                    b_g: next(&format!("l{l}.mixer.b_g")),
                    w_o: next(&format!("l{l}.mixer.w_o")),
                    gain_o: next(&format!("l{l}.mixer.gain_o")),
                    b_o: next(&format!("l{l}.mixer.b_o")),
                },
                ffn_norm: next(&format!("l{l}.ffn_norm")),
                ffn: FfnIdx {
                    w_gate: next(&format!("l{l}.ffn.w_gate")),
                    gain_gate: next(&format!("l{l}.ffn.gain_gate")),
                    w_up: next(&format!("l{l}.ffn.w_up")),
                    gain_up: next(&format!("l{l}.ffn.gain_up")),
                    w_down: next(&format!("l{l}.ffn.w_down")),
                    gain_down: next(&format!("l{l}.ffn.gain_down")),
                },
            });
        }
        let final_norm = next("final_norm");
        let lm_head = next("lm_head");
        TinyMLM {
            config,
            params,
            tok_emb,
            layers,
            final_norm,
            lm_head,
        }
    }

    pub fn config(&self) -> &TinyMLMConfig {
        &self.config
    }

    /// Build the model from `config` with parameters taken verbatim from
    /// `params` (the checkpoint-loading path; the manifest is a pure
    /// function of config). Panics on a length mismatch.
    pub fn from_params(config: TinyMLMConfig, params: Vec<f32>) -> Self {
        let mut model = TinyMLM::new(config);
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

    /// Logits for the full sequence, row-major `[T][vocab]`. Panics on an
    /// empty sequence or one longer than `max_seq`.
    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        self.forward_cached(tokens).logits
    }

    /// Mean next-token cross-entropy (positions ascending, divided once).
    /// Panics on fewer than 2 tokens.
    pub fn loss(&self, tokens: &[u32]) -> f32 {
        let cache = self.forward_cached(tokens);
        self.loss_from(tokens, &cache)
    }

    /// Flat gradients w.r.t. `(d_loss · loss)`, aligned with the manifest.
    /// Internally caches the forward (one extra pass when composed with
    /// [`TinyMLM::loss`]; the training loop uses `loss_and_backward`).
    pub fn backward(&self, tokens: &[u32], d_loss: f32) -> Vec<f32> {
        let cache = self.forward_cached(tokens);
        self.backward_from(tokens, d_loss, &cache)
    }

    /// One forward, both outputs — the training loop's entry.
    pub fn loss_and_backward(&self, tokens: &[u32], d_loss: f32) -> (f32, Vec<f32>) {
        let cache = self.forward_cached(tokens);
        let loss = self.loss_from(tokens, &cache);
        let grads = self.backward_from(tokens, d_loss, &cache);
        (loss, grads)
    }

    fn check_tokens(&self, tokens: &[u32]) -> usize {
        assert!(!tokens.is_empty(), "TinyMLM needs at least one token");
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

        let mut x = vec![0.0f32; t_len * d];
        dashi_kernels::embedding::embedding_forward(
            tokens,
            self.params.view_at(self.tok_emb),
            c.vocab,
            d,
            &mut x,
        );

        let mut layers = Vec::with_capacity(c.n_layers);
        for (li_ix, li) in self.layers.iter().enumerate() {
            let x_in = x;
            let w_attn_norm = self.params.view_at(li.attn_norm);

            let mut n1 = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                rmsnorm_forward_f32(
                    &x_in[t * d..(t + 1) * d],
                    w_attn_norm,
                    EPS,
                    &mut n1[t * d..(t + 1) * d],
                );
            }

            // quantize the mixer's four latents ONCE per forward
            let q_f = QuantW::of(self.params.view_at(li.mixer.w_f));
            let q_c = QuantW::of(self.params.view_at(li.mixer.w_c));
            let q_g = QuantW::of(self.params.view_at(li.mixer.w_g));
            let q_o = QuantW::of(self.params.view_at(li.mixer.w_o));

            let mut nf = vec![0.0f32; t_len * d];
            let mut nc = vec![0.0f32; t_len * d];
            let mut ng = vec![0.0f32; t_len * d];
            let mut a_f = vec![0.0f32; t_len * d];
            let mut a_c = vec![0.0f32; t_len * d];
            let mut a_g = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let n1_row = &n1[t * d..(t + 1) * d];
                rmsnorm_forward_f32(
                    n1_row,
                    self.params.view_at(li.mixer.gain_f),
                    EPS,
                    &mut nf[t * d..(t + 1) * d],
                );
                rmsnorm_forward_f32(
                    n1_row,
                    self.params.view_at(li.mixer.gain_c),
                    EPS,
                    &mut nc[t * d..(t + 1) * d],
                );
                rmsnorm_forward_f32(
                    n1_row,
                    self.params.view_at(li.mixer.gain_g),
                    EPS,
                    &mut ng[t * d..(t + 1) * d],
                );
                ternary_accumulate(
                    d,
                    &nf[t * d..(t + 1) * d],
                    &q_f.codes,
                    q_f.scale,
                    &mut a_f[t * d..(t + 1) * d],
                );
                ternary_accumulate(
                    d,
                    &nc[t * d..(t + 1) * d],
                    &q_c.codes,
                    q_c.scale,
                    &mut a_c[t * d..(t + 1) * d],
                );
                ternary_accumulate(
                    d,
                    &ng[t * d..(t + 1) * d],
                    &q_g.codes,
                    q_g.scale,
                    &mut a_g[t * d..(t + 1) * d],
                );
                let b_f = self.params.view_at(li.mixer.b_f);
                let b_c = self.params.view_at(li.mixer.b_c);
                let b_g = self.params.view_at(li.mixer.b_g);
                for e in 0..d {
                    a_f[t * d + e] += b_f[e];
                    a_c[t * d + e] += b_c[e];
                    a_g[t * d + e] += b_g[e];
                }
            }

            let mut h = vec![0.0f32; t_len * d];
            let mut op = vec![0.0f32; t_len * d];
            mixer_fwd(li_ix, t_len, d, &a_f, &a_c, &a_g, &mut h, &mut op);

            let mut no = vec![0.0f32; t_len * d];
            let mut x_attn = x_in.clone();
            {
                let q_o = &q_o;
                let w_gain_o = self.params.view_at(li.mixer.gain_o);
                let b_o = self.params.view_at(li.mixer.b_o);
                let mut o_row = vec![0.0f32; d];
                for t in 0..t_len {
                    rmsnorm_forward_f32(
                        &op[t * d..(t + 1) * d],
                        w_gain_o,
                        EPS,
                        &mut no[t * d..(t + 1) * d],
                    );
                    ternary_accumulate(
                        d,
                        &no[t * d..(t + 1) * d],
                        &q_o.codes,
                        q_o.scale,
                        &mut o_row,
                    );
                    // residual add: resid + block_out, residual first operand
                    for e in 0..d {
                        x_attn[t * d + e] = x_attn[t * d + e] + (o_row[e] + b_o[e]);
                    }
                }
            }

            let w_ffn_norm = self.params.view_at(li.ffn_norm);
            let mut n2 = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                rmsnorm_forward_f32(
                    &x_attn[t * d..(t + 1) * d],
                    w_ffn_norm,
                    EPS,
                    &mut n2[t * d..(t + 1) * d],
                );
            }

            let q_gate = QuantW::of(self.params.view_at(li.ffn.w_gate));
            let q_up = QuantW::of(self.params.view_at(li.ffn.w_up));
            let q_down = QuantW::of(self.params.view_at(li.ffn.w_down));

            let mut ngate = vec![0.0f32; t_len * d];
            let mut nup = vec![0.0f32; t_len * d];
            let mut gt = vec![0.0f32; t_len * f];
            let mut up = vec![0.0f32; t_len * f];
            for t in 0..t_len {
                let n2_row = &n2[t * d..(t + 1) * d];
                rmsnorm_forward_f32(
                    n2_row,
                    self.params.view_at(li.ffn.gain_gate),
                    EPS,
                    &mut ngate[t * d..(t + 1) * d],
                );
                rmsnorm_forward_f32(
                    n2_row,
                    self.params.view_at(li.ffn.gain_up),
                    EPS,
                    &mut nup[t * d..(t + 1) * d],
                );
                ternary_accumulate(
                    d,
                    &ngate[t * d..(t + 1) * d],
                    &q_gate.codes,
                    q_gate.scale,
                    &mut gt[t * f..(t + 1) * f],
                );
                ternary_accumulate(
                    d,
                    &nup[t * d..(t + 1) * d],
                    &q_up.codes,
                    q_up.scale,
                    &mut up[t * f..(t + 1) * f],
                );
            }
            let mut p = vec![0.0f32; t_len * f];
            glu_fwd_site(&gt, &up, &mut p);

            let mut nd = vec![0.0f32; t_len * f];
            let mut x_out = x_attn.clone();
            {
                let q_down = &q_down;
                let w_gain_down = self.params.view_at(li.ffn.gain_down);
                let mut d_row = vec![0.0f32; d];
                for t in 0..t_len {
                    rmsnorm_forward_f32(
                        &p[t * f..(t + 1) * f],
                        w_gain_down,
                        EPS,
                        &mut nd[t * f..(t + 1) * f],
                    );
                    ternary_accumulate(
                        f,
                        &nd[t * f..(t + 1) * f],
                        &q_down.codes,
                        q_down.scale,
                        &mut d_row,
                    );
                    for e in 0..d {
                        x_out[t * d + e] = x_out[t * d + e] + d_row[e];
                    }
                }
            }

            layers.push(LayerCache {
                x_in,
                n1,
                nf,
                nc,
                ng,
                a_f,
                a_c,
                a_g,
                h,
                op,
                no,
                x_attn,
                n2,
                ngate,
                nup,
                gt,
                up,
                p,
                nd,
                q_f,
                q_c,
                q_g,
                q_o,
                q_gate,
                q_up,
                q_down,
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

    fn loss_from(&self, tokens: &[u32], cache: &ForwardCache) -> f32 {
        assert!(
            tokens.len() >= 2,
            "loss needs at least one (input, target) pair, got {} tokens",
            tokens.len()
        );
        let v = self.config.vocab;
        let positions = tokens.len() - 1;
        let mut per_position = Vec::with_capacity(positions);
        let mut l = 0.0f32;
        for t in 0..positions {
            ce_fwd_site(&cache.logits[t * v..(t + 1) * v], tokens[t + 1], &mut l);
            per_position.push(l);
        }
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
                ce_bwd_site(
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

        // scratch buffers, sized for the largest weight in a layer
        let w_scratch_len = (d * d).max(d * f);
        let mut d_nd = vec![0.0f32; f]; // down-BitLinear normed-input adjoint
        let mut d_p = vec![0.0f32; f];
        let mut d_gt = vec![0.0f32; f];
        let mut d_up = vec![0.0f32; f];
        let mut d_ngate = vec![0.0f32; d];
        let mut d_nup = vec![0.0f32; d];
        let mut d_n2 = vec![0.0f32; d];
        let mut d_gate_x = vec![0.0f32; d];
        let mut d_up_x = vec![0.0f32; d];
        let mut d_sub = vec![0.0f32; d];
        let mut d_no = vec![0.0f32; d];
        let mut d_nf = vec![0.0f32; d];
        let mut d_nc = vec![0.0f32; d];
        let mut d_ng = vec![0.0f32; d];
        let mut d_f_x = vec![0.0f32; d];
        let mut d_c_x = vec![0.0f32; d];
        let mut d_g_x = vec![0.0f32; d];
        let mut d_n1 = vec![0.0f32; d];
        let mut d_w_scratch = vec![0.0f32; w_scratch_len];
        let mut d_gain_scratch = vec![0.0f32; f.max(d)];
        let mut d_op = vec![0.0f32; t_len * d];
        let mut d_a_f = vec![0.0f32; t_len * d];
        let mut d_a_c = vec![0.0f32; t_len * d];
        let mut d_a_g = vec![0.0f32; t_len * d];

        // ---- layers, LAST to FIRST ----
        for l in (0..c.n_layers).rev() {
            let lc = &cache.layers[l];
            let li = &self.layers[l];
            let gain_gate = self.params.view_at(li.ffn.gain_gate);
            let gain_up = self.params.view_at(li.ffn.gain_up);
            let gain_down = self.params.view_at(li.ffn.gain_down);
            let w_ffn_norm = self.params.view_at(li.ffn_norm);
            let off_w_gate = self.params.entry(li.ffn.w_gate).offset;
            let off_gain_gate = self.params.entry(li.ffn.gain_gate).offset;
            let off_w_up = self.params.entry(li.ffn.w_up).offset;
            let off_gain_up = self.params.entry(li.ffn.gain_up).offset;
            let off_w_down = self.params.entry(li.ffn.w_down).offset;
            let off_gain_down = self.params.entry(li.ffn.gain_down).offset;
            let off_ffn_norm = self.params.entry(li.ffn_norm).offset;

            // ---- FFN sublayer backward: d_resid splits over x_attn
            // (residual, first) and the sublayer path. Positions ascending.
            let mut d_x_attn = d_resid.clone();
            for t in 0..t_len {
                let d_row = &d_resid[t * d..(t + 1) * d];
                // down BitLinear: adjoint through the forward's codes
                ternary_accumulate_transpose(
                    d,
                    f,
                    d_row,
                    &lc.q_down.codes,
                    lc.q_down.scale,
                    &mut d_nd,
                );
                ternary_weight_grad(
                    d,
                    f,
                    d_row,
                    &lc.nd[t * f..(t + 1) * f],
                    &mut d_w_scratch[..d * f],
                );
                add_into(&mut grads, off_w_down, &d_w_scratch[..d * f]);
                rmsnorm_backward_f32(
                    &lc.p[t * f..(t + 1) * f],
                    gain_down,
                    EPS,
                    &d_nd,
                    &mut d_p,
                    &mut d_gain_scratch[..f],
                );
                add_into(&mut grads, off_gain_down, &d_gain_scratch[..f]);
                glu_bwd_site(
                    &lc.gt[t * f..(t + 1) * f],
                    &lc.up[t * f..(t + 1) * f],
                    &d_p,
                    &mut d_gt,
                    &mut d_up,
                );
                // gate BitLinear
                ternary_accumulate_transpose(
                    f,
                    d,
                    &d_gt,
                    &lc.q_gate.codes,
                    lc.q_gate.scale,
                    &mut d_ngate,
                );
                ternary_weight_grad(
                    f,
                    d,
                    &d_gt,
                    &lc.ngate[t * d..(t + 1) * d],
                    &mut d_w_scratch[..f * d],
                );
                add_into(&mut grads, off_w_gate, &d_w_scratch[..f * d]);
                rmsnorm_backward_f32(
                    &lc.n2[t * d..(t + 1) * d],
                    gain_gate,
                    EPS,
                    &d_ngate,
                    &mut d_gate_x,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_gain_gate, &d_gain_scratch[..d]);
                // up BitLinear
                ternary_accumulate_transpose(
                    f,
                    d,
                    &d_up,
                    &lc.q_up.codes,
                    lc.q_up.scale,
                    &mut d_nup,
                );
                ternary_weight_grad(
                    f,
                    d,
                    &d_up,
                    &lc.nup[t * d..(t + 1) * d],
                    &mut d_w_scratch[..f * d],
                );
                add_into(&mut grads, off_w_up, &d_w_scratch[..f * d]);
                rmsnorm_backward_f32(
                    &lc.n2[t * d..(t + 1) * d],
                    gain_up,
                    EPS,
                    &d_nup,
                    &mut d_up_x,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_gain_up, &d_gain_scratch[..d]);
                // d_n2 = d_gate + d_up, gate contribution first — fixed
                for e in 0..d {
                    d_n2[e] = d_gate_x[e] + d_up_x[e];
                }
                rmsnorm_backward_f32(
                    &lc.x_attn[t * d..(t + 1) * d],
                    w_ffn_norm,
                    EPS,
                    &d_n2,
                    &mut d_sub,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_ffn_norm, &d_gain_scratch[..d]);
                // residual accumulation: residual path + sublayer path
                for e in 0..d {
                    d_x_attn[t * d + e] = d_x_attn[t * d + e] + d_sub[e];
                }
            }

            // ---- o_proj BitLinear backward, positions ascending: the
            // residual path of the mixer sublayer is d_x_attn itself.
            {
                let gain_o = self.params.view_at(li.mixer.gain_o);
                let off_w_o = self.params.entry(li.mixer.w_o).offset;
                let off_gain_o = self.params.entry(li.mixer.gain_o).offset;
                let off_b_o = self.params.entry(li.mixer.b_o).offset;
                for t in 0..t_len {
                    let d_o_row = &d_x_attn[t * d..(t + 1) * d];
                    ternary_accumulate_transpose(
                        d,
                        d,
                        d_o_row,
                        &lc.q_o.codes,
                        lc.q_o.scale,
                        &mut d_no,
                    );
                    ternary_weight_grad(
                        d,
                        d,
                        d_o_row,
                        &lc.no[t * d..(t + 1) * d],
                        &mut d_w_scratch[..d * d],
                    );
                    add_into(&mut grads, off_w_o, &d_w_scratch[..d * d]);
                    for e in 0..d {
                        grads[off_b_o + e] += d_o_row[e];
                    }
                    rmsnorm_backward_f32(
                        &lc.op[t * d..(t + 1) * d],
                        gain_o,
                        EPS,
                        &d_no,
                        &mut d_op[t * d..(t + 1) * d],
                        &mut d_gain_scratch[..d],
                    );
                    add_into(&mut grads, off_gain_o, &d_gain_scratch[..d]);
                }
            }

            // ---- the recurrence backward: state chain DESCENDING (forced
            // direction), producing the gate pre-activation adjoints ----
            mixer_bwd(
                l, t_len, d, &lc.a_f, &lc.a_c, &lc.a_g, &lc.h, &d_op, &mut d_a_f, &mut d_a_c,
                &mut d_a_g,
            );

            // ---- f/c/g BitLinears + attn_norm + residual assembly,
            // positions ascending (the parameter accumulation order) ----
            let gain_f = self.params.view_at(li.mixer.gain_f);
            let gain_c = self.params.view_at(li.mixer.gain_c);
            let gain_g = self.params.view_at(li.mixer.gain_g);
            let w_attn_norm = self.params.view_at(li.attn_norm);
            let off_w_f = self.params.entry(li.mixer.w_f).offset;
            let off_gain_f = self.params.entry(li.mixer.gain_f).offset;
            let off_b_f = self.params.entry(li.mixer.b_f).offset;
            let off_w_c = self.params.entry(li.mixer.w_c).offset;
            let off_gain_c = self.params.entry(li.mixer.gain_c).offset;
            let off_b_c = self.params.entry(li.mixer.b_c).offset;
            let off_w_g = self.params.entry(li.mixer.w_g).offset;
            let off_gain_g = self.params.entry(li.mixer.gain_g).offset;
            let off_b_g = self.params.entry(li.mixer.b_g).offset;
            let off_attn_norm = self.params.entry(li.attn_norm).offset;
            for t in 0..t_len {
                let d_a_f_row = &d_a_f[t * d..(t + 1) * d];
                let d_a_c_row = &d_a_c[t * d..(t + 1) * d];
                let d_a_g_row = &d_a_g[t * d..(t + 1) * d];
                // f
                ternary_accumulate_transpose(
                    d,
                    d,
                    d_a_f_row,
                    &lc.q_f.codes,
                    lc.q_f.scale,
                    &mut d_nf,
                );
                ternary_weight_grad(
                    d,
                    d,
                    d_a_f_row,
                    &lc.nf[t * d..(t + 1) * d],
                    &mut d_w_scratch[..d * d],
                );
                add_into(&mut grads, off_w_f, &d_w_scratch[..d * d]);
                for e in 0..d {
                    grads[off_b_f + e] += d_a_f_row[e];
                }
                rmsnorm_backward_f32(
                    &lc.n1[t * d..(t + 1) * d],
                    gain_f,
                    EPS,
                    &d_nf,
                    &mut d_f_x,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_gain_f, &d_gain_scratch[..d]);
                // c
                ternary_accumulate_transpose(
                    d,
                    d,
                    d_a_c_row,
                    &lc.q_c.codes,
                    lc.q_c.scale,
                    &mut d_nc,
                );
                ternary_weight_grad(
                    d,
                    d,
                    d_a_c_row,
                    &lc.nc[t * d..(t + 1) * d],
                    &mut d_w_scratch[..d * d],
                );
                add_into(&mut grads, off_w_c, &d_w_scratch[..d * d]);
                for e in 0..d {
                    grads[off_b_c + e] += d_a_c_row[e];
                }
                rmsnorm_backward_f32(
                    &lc.n1[t * d..(t + 1) * d],
                    gain_c,
                    EPS,
                    &d_nc,
                    &mut d_c_x,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_gain_c, &d_gain_scratch[..d]);
                // g
                ternary_accumulate_transpose(
                    d,
                    d,
                    d_a_g_row,
                    &lc.q_g.codes,
                    lc.q_g.scale,
                    &mut d_ng,
                );
                ternary_weight_grad(
                    d,
                    d,
                    d_a_g_row,
                    &lc.ng[t * d..(t + 1) * d],
                    &mut d_w_scratch[..d * d],
                );
                add_into(&mut grads, off_w_g, &d_w_scratch[..d * d]);
                for e in 0..d {
                    grads[off_b_g + e] += d_a_g_row[e];
                }
                rmsnorm_backward_f32(
                    &lc.n1[t * d..(t + 1) * d],
                    gain_g,
                    EPS,
                    &d_ng,
                    &mut d_g_x,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_gain_g, &d_gain_scratch[..d]);
                // d_n1 = (d_f + d_c) + d_g, f/c/g order — fixed
                for e in 0..d {
                    d_n1[e] = (d_f_x[e] + d_c_x[e]) + d_g_x[e];
                }
                rmsnorm_backward_f32(
                    &lc.x_in[t * d..(t + 1) * d],
                    w_attn_norm,
                    EPS,
                    &d_n1,
                    &mut d_sub,
                    &mut d_gain_scratch[..d],
                );
                add_into(&mut grads, off_attn_norm, &d_gain_scratch[..d]);
                // residual accumulation into the layer-input adjoint
                for e in 0..d {
                    d_x_attn[t * d + e] = d_x_attn[t * d + e] + d_sub[e];
                }
            }
            d_resid = d_x_attn;
        }

        // ---- embedding ----
        let emb = self.params.entry(self.tok_emb);
        dashi_kernels::embedding::embedding_backward(
            tokens,
            &d_resid,
            c.vocab,
            d,
            &mut grads[emb.offset..emb.offset + c.vocab * d],
        );
        grads
    }
}

// ---------------------------------------------------------------------------
// The M1b batched step (dashi #4, behind `cutile`): the whole batch's
// forward + backward with the mixer dispatched ONCE per layer per step
// (seqs=B) through the batched t-scan launch — the loop interchange
// (per-seq × per-layer → per-layer × per-seq) that amortizes the
// per-call host-API floor M1a measured at 88% of the per-seq mixer
// cost (~27 μs/call × 21k calls/step-class).
//
// BIT-INVISIBILITY (the design rule): every per-seq op chain below
// runs the OFF-arm loops VERBATIM on the seq's own flat slice (each
// value a pure function of the seq's inputs — no cross-seq
// reductions), the loss is summed and the gradients folded
// sequences ascending exactly like the OFF arm's accumulator (the
// (seq, position) contribution order is unchanged — the same
// left-fold), and the mixer values are MG6-gated batched ≡ per-seq
// at zero mismatches. The production per-seq `loss_and_backward`
// above stays untouched — this is a separate composition the
// det-gate's batched arm drives.
// ---------------------------------------------------------------------------

/// One layer's batched forward intermediates: the OFF-arm
/// [`LayerCache`] fields at their per-seq shapes, flattened SEQ-MAJOR
/// (seq s at `[s·m..(s+1)·m]`, `[s·tf..(s+1)·tf]` for the FFN-wide
/// fields) — the flat IS the mixer kernel's own batched layout, so
/// staging is one copy per tensor per phase. The QuantW codes are
/// shared across the batch (a pure function of the weights; the OFF
/// arm recomputes the identical values per seq).
#[cfg(feature = "cutile")]
struct BatchLayerCache {
    x_in: Vec<f32>,
    n1: Vec<f32>,
    nf: Vec<f32>,
    nc: Vec<f32>,
    ng: Vec<f32>,
    a_f: Vec<f32>,
    a_c: Vec<f32>,
    a_g: Vec<f32>,
    h: Vec<f32>,
    op: Vec<f32>,
    no: Vec<f32>,
    x_attn: Vec<f32>,
    n2: Vec<f32>,
    ngate: Vec<f32>,
    nup: Vec<f32>,
    gt: Vec<f32>,
    up: Vec<f32>,
    p: Vec<f32>,
    nd: Vec<f32>,
    q_f: QuantW,
    q_c: QuantW,
    q_g: QuantW,
    q_o: QuantW,
    q_gate: QuantW,
    q_up: QuantW,
    q_down: QuantW,
}

/// The batch's forward cache (the OFF-arm [`ForwardCache`] flattened).
#[cfg(feature = "cutile")]
struct BatchForwardCache {
    layers: Vec<BatchLayerCache>,
    x_final: Vec<f32>,
    normed_f: Vec<f32>,
    logits: Vec<f32>,
}

#[cfg(feature = "cutile")]
impl TinyMLM {
    /// The M1b batched step entry (see the block note above):
    /// `(loss_sum, grads)` — the loss summed sequences ascending, the
    /// gradients folded in the OFF arm's own per-seq order. The mixer
    /// GPU state must be initialized ([`crate::tinymlm_gpu::init`])
    /// for the batched launch; otherwise the batched dispatchers fall
    /// back to the per-seq companions (bit-identical, and the
    /// det-gate's anti-vacuity counter stays at zero — a silent
    /// fallback is a RED gate, not a pass).
    pub fn batch_loss_and_backward(
        &self,
        seqs_tokens: &[Vec<u32>],
        d_loss: f32,
    ) -> (f32, Vec<f32>) {
        assert!(
            !seqs_tokens.is_empty(),
            "the batched step needs at least one sequence"
        );
        let t_len = self.check_tokens(&seqs_tokens[0]);
        assert!(
            t_len >= 2,
            "the batched step needs at least one (input, target) pair per sequence"
        );
        for tokens in seqs_tokens {
            assert_eq!(
                tokens.len(),
                t_len,
                "the batched step needs uniform sequence lengths"
            );
            self.check_tokens(tokens);
        }
        let cache = self.batch_forward_cached(seqs_tokens);
        // the per-seq loss sum, sequences ascending — the OFF arm's
        // own fold (`acc += loss` per seq). The CE forward runs as ONE
        // GPU phase over the batch's rows since the identity-swap
        // round (the bitexact class; the per-row losses fold in the
        // OFF arm's own trees); the fallback folds the companion
        // per-position per-seq, VERBATIM.
        let b = seqs_tokens.len();
        let v = self.config.vocab;
        let positions = t_len - 1;
        let mut loss_sum = 0.0f32;
        if crate::tinymlm_gpu::head_side_ready(t_len, self.config.d_model, b, v) {
            let mut row_losses = vec![0.0f32; b * t_len];
            let tokens_flat: Vec<u32> =
                seqs_tokens.iter().flat_map(|t| t.iter().copied()).collect();
            let ok = crate::tinymlm_gpu::forward_ce_batched(
                t_len,
                b,
                v,
                &tokens_flat,
                &cache.logits,
                &mut row_losses,
            );
            assert!(ok, "the pre-decided CE forward arm must not fall back");
            for s in 0..b {
                let mut per_position = Vec::with_capacity(positions);
                for t in 0..positions {
                    per_position.push(row_losses[s * t_len + t]);
                }
                loss_sum += mean_over_positions(&per_position);
            }
        } else {
            for (s, tokens) in seqs_tokens.iter().enumerate() {
                let mut per_position = Vec::with_capacity(positions);
                let mut l = 0.0f32;
                for t in 0..positions {
                    ce_fwd_site(
                        &cache.logits[s * t_len * v + t * v..s * t_len * v + (t + 1) * v],
                        tokens[t + 1],
                        &mut l,
                    );
                    per_position.push(l);
                }
                loss_sum += mean_over_positions(&per_position);
            }
        }
        let grads = self.batch_backward_from(seqs_tokens, d_loss, &cache);
        (loss_sum, grads)
    }

    /// The batched eval forward (dashi #4, the eval-path round): the
    /// M1b batched composition's forward half STANDALONE — no
    /// backward, no gradient work, the SAME phase dispatchers and
    /// fallbacks the batched step drives (a chunk whose width != the
    /// init-validated `seqs` runs the per-seq companion loops,
    /// bit-identical). Returns the full logits flat
    /// `[b][t_len][vocab]` — the harness's eval fold reads the
    /// response rows on host (the harness's own fold — the bitexact
    /// transcendentals under `cutile`, the identity-swap round). The
    /// per-value bit-identity argument is
    /// the batched step's own: every site is a zero-delta kernel or a
    /// verbatim CPU loop, each value a pure function of its own
    /// sequence's inputs — no cross-seq reductions — so the logits
    /// are bit-identical to the per-seq `forward`'s at every probe.
    pub fn batch_logits(&self, seqs_tokens: &[Vec<u32>]) -> Vec<f32> {
        assert!(
            !seqs_tokens.is_empty(),
            "the batched forward needs at least one sequence"
        );
        let t_len = self.check_tokens(&seqs_tokens[0]);
        assert!(
            t_len >= 2,
            "the batched forward needs at least one (input, target) pair per sequence"
        );
        for tokens in seqs_tokens {
            assert_eq!(
                tokens.len(),
                t_len,
                "the batched forward needs uniform sequence lengths"
            );
            self.check_tokens(tokens);
        }
        self.batch_forward_cached(seqs_tokens).logits
    }

    /// The batched forward: per layer, the input side runs per seq
    /// (the OFF-arm loops verbatim on the seq's flat slices), then
    /// ONE batched mixer launch, then the output side + FFN per seq
    /// (verbatim). The head (final norm + lm_head) runs per seq.
    #[allow(clippy::too_many_lines)]
    fn batch_forward_cached(&self, seqs_tokens: &[Vec<u32>]) -> BatchForwardCache {
        let b = seqs_tokens.len();
        let t_len = seqs_tokens[0].len();
        let c = &self.config;
        let d = c.d_model;
        let f = c.d_ff;
        let m = t_len * d;
        let tf = t_len * f;
        let bm = b * m;
        let btf = b * tf;

        // the embedding, per seq (verbatim)
        let mut x = vec![0.0f32; bm];
        for (s, tokens) in seqs_tokens.iter().enumerate() {
            dashi_kernels::embedding::embedding_forward(
                tokens,
                self.params.view_at(self.tok_emb),
                c.vocab,
                d,
                &mut x[s * m..(s + 1) * m],
            );
        }

        let mut layers = Vec::with_capacity(c.n_layers);
        for (li_ix, li) in self.layers.iter().enumerate() {
            let x_in = x;
            // the flats: seq-major, the kernel's own batched layout
            let mut n1 = vec![0.0f32; bm];
            let mut nf = vec![0.0f32; bm];
            let mut nc = vec![0.0f32; bm];
            let mut ng = vec![0.0f32; bm];
            let mut a_f = vec![0.0f32; bm];
            let mut a_c = vec![0.0f32; bm];
            let mut a_g = vec![0.0f32; bm];
            // quantize the mixer's four latents ONCE per layer (a pure
            // function of the weights — the OFF arm recomputes the
            // identical values per seq)
            let q_f = QuantW::of(self.params.view_at(li.mixer.w_f));
            let q_c = QuantW::of(self.params.view_at(li.mixer.w_c));
            let q_g = QuantW::of(self.params.view_at(li.mixer.w_g));
            let q_o = QuantW::of(self.params.view_at(li.mixer.w_o));

            // ---- the input side (the M1b class-2 form): ONE batched
            // GPU phase per layer — attn_norm rmsnorm, the 3 gain
            // rmsnorms, the 3 ternary accumulates, all over the
            // batch's 256-token rows — with the per-seq CPU loops as
            // the fallback (the arms agree through the dispatcher's
            // own liveness check) ----
            if !crate::tinymlm_gpu::forward_input_batched(
                li_ix,
                t_len,
                d,
                b,
                EPS,
                &x_in,
                self.params.view_at(li.attn_norm),
                self.params.view_at(li.mixer.gain_f),
                self.params.view_at(li.mixer.gain_c),
                self.params.view_at(li.mixer.gain_g),
                self.params.view_at(li.mixer.b_f),
                self.params.view_at(li.mixer.b_c),
                self.params.view_at(li.mixer.b_g),
                &q_f.codes,
                q_f.scale,
                &q_c.codes,
                q_c.scale,
                &q_g.codes,
                q_g.scale,
                &mut a_f,
                &mut a_c,
                &mut a_g,
            ) {
                // the fallback: the OFF-arm loops verbatim on the seq's
                // slices (in the GPU arm n1/nf/nc/ng stay ZERO — the
                // state is device-resident, the backward's own sites
                // read it; the host cache slots are never read)
                for s in 0..b {
                    let x_in = &x_in[s * m..(s + 1) * m];
                    let n1 = &mut n1[s * m..(s + 1) * m];
                    let nf = &mut nf[s * m..(s + 1) * m];
                    let nc = &mut nc[s * m..(s + 1) * m];
                    let ng = &mut ng[s * m..(s + 1) * m];
                    let a_f = &mut a_f[s * m..(s + 1) * m];
                    let a_c = &mut a_c[s * m..(s + 1) * m];
                    let a_g = &mut a_g[s * m..(s + 1) * m];
                    let w_attn_norm = self.params.view_at(li.attn_norm);
                    for t in 0..t_len {
                        rmsnorm_forward_f32(
                            &x_in[t * d..(t + 1) * d],
                            w_attn_norm,
                            EPS,
                            &mut n1[t * d..(t + 1) * d],
                        );
                    }
                    for t in 0..t_len {
                        let n1_row = &n1[t * d..(t + 1) * d];
                        rmsnorm_forward_f32(
                            n1_row,
                            self.params.view_at(li.mixer.gain_f),
                            EPS,
                            &mut nf[t * d..(t + 1) * d],
                        );
                        rmsnorm_forward_f32(
                            n1_row,
                            self.params.view_at(li.mixer.gain_c),
                            EPS,
                            &mut nc[t * d..(t + 1) * d],
                        );
                        rmsnorm_forward_f32(
                            n1_row,
                            self.params.view_at(li.mixer.gain_g),
                            EPS,
                            &mut ng[t * d..(t + 1) * d],
                        );
                        ternary_accumulate(
                            d,
                            &nf[t * d..(t + 1) * d],
                            &q_f.codes,
                            q_f.scale,
                            &mut a_f[t * d..(t + 1) * d],
                        );
                        ternary_accumulate(
                            d,
                            &nc[t * d..(t + 1) * d],
                            &q_c.codes,
                            q_c.scale,
                            &mut a_c[t * d..(t + 1) * d],
                        );
                        ternary_accumulate(
                            d,
                            &ng[t * d..(t + 1) * d],
                            &q_g.codes,
                            q_g.scale,
                            &mut a_g[t * d..(t + 1) * d],
                        );
                        let b_f = self.params.view_at(li.mixer.b_f);
                        let b_c = self.params.view_at(li.mixer.b_c);
                        let b_g = self.params.view_at(li.mixer.b_g);
                        for e in 0..d {
                            a_f[t * d + e] += b_f[e];
                            a_c[t * d + e] += b_c[e];
                            a_g[t * d + e] += b_g[e];
                        }
                    }
                }
            }

            // ---- ONE batched mixer launch per layer (the M1b form) ----
            let mut h = vec![0.0f32; bm];
            let mut op = vec![0.0f32; bm];
            crate::tinymlm_gpu::forward_mixer_batched(
                li_ix, t_len, d, b, &a_f, &a_c, &a_g, &mut h, &mut op,
            );

            // ---- the output side (the M1b class-2 form): gain_o
            // rmsnorm + w_o accumulate + the residual add as ONE
            // batched GPU phase (the per-seq loops as the fallback),
            // then the FFN per seq (verbatim) ----
            let mut no = vec![0.0f32; bm];
            let mut x_attn = vec![0.0f32; bm];
            if !crate::tinymlm_gpu::forward_output_batched(
                li_ix,
                t_len,
                d,
                b,
                EPS,
                &x_in,
                self.params.view_at(li.mixer.gain_o),
                self.params.view_at(li.mixer.b_o),
                &q_o.codes,
                q_o.scale,
                &mut x_attn,
            ) {
                // the fallback: the OFF-arm o-site loop verbatim on the
                // seq's slices (in the GPU arm no stays ZERO — the
                // device twin is the backward o-site STE's own operand)
                for s in 0..b {
                    let x_in = &x_in[s * m..(s + 1) * m];
                    let op = &op[s * m..(s + 1) * m];
                    let no = &mut no[s * m..(s + 1) * m];
                    let x_attn = &mut x_attn[s * m..(s + 1) * m];
                    // the residual base: x_attn starts as x_in (the OFF
                    // arm's `x_in.clone()`)
                    x_attn.copy_from_slice(x_in);
                    {
                        let q_o = &q_o;
                        let w_gain_o = self.params.view_at(li.mixer.gain_o);
                        let b_o = self.params.view_at(li.mixer.b_o);
                        let mut o_row = vec![0.0f32; d];
                        for t in 0..t_len {
                            rmsnorm_forward_f32(
                                &op[t * d..(t + 1) * d],
                                w_gain_o,
                                EPS,
                                &mut no[t * d..(t + 1) * d],
                            );
                            ternary_accumulate(
                                d,
                                &no[t * d..(t + 1) * d],
                                &q_o.codes,
                                q_o.scale,
                                &mut o_row,
                            );
                            // residual add: resid + block_out, residual first operand
                            for e in 0..d {
                                x_attn[t * d + e] = x_attn[t * d + e] + (o_row[e] + b_o[e]);
                            }
                        }
                    }
                }
            }
            // ---- the FFN (the M1b stretch): the identity-neutral sites
            // batched around the CPU silu-glu seam (the exp boundary —
            // the bitexact-companion swap is the recorded next-decision,
            // NOT this round), the per-seq loop as the all-or-nothing
            // fallback ----
            let mut n2 = vec![0.0f32; bm];
            let q_gate = QuantW::of(self.params.view_at(li.ffn.w_gate));
            let q_up = QuantW::of(self.params.view_at(li.ffn.w_up));
            let q_down = QuantW::of(self.params.view_at(li.ffn.w_down));
            let mut ngate = vec![0.0f32; bm];
            let mut nup = vec![0.0f32; bm];
            let mut gt = vec![0.0f32; btf];
            let mut up = vec![0.0f32; btf];
            let mut p = vec![0.0f32; btf];
            let mut nd = vec![0.0f32; btf];
            let mut x_out = vec![0.0f32; bm];
            if crate::tinymlm_gpu::ffn_side_ready(li_ix, t_len, d, f, b) {
                // the pre-glu + glu sites: n2 + gate/up rmsnorms +
                // accumulates into the PER-LAYER device `gu`, then the
                // glu forward writing `p` device-side (ONE batched GPU
                // phase, 6 launches; n2/ngate/nup/gt/up/p stay ZERO on
                // host — device-resident, the backward's own sites read
                // the twins; the identity-swap round killed the CPU
                // seam and its gt/up D2H + p H2D crossings)
                let ok = crate::tinymlm_gpu::forward_ffn_pre_glu_batched(
                    li_ix,
                    t_len,
                    d,
                    f,
                    b,
                    EPS,
                    &x_attn,
                    self.params.view_at(li.ffn_norm),
                    self.params.view_at(li.ffn.gain_gate),
                    self.params.view_at(li.ffn.gain_up),
                    &q_gate.codes,
                    q_gate.scale,
                    &q_up.codes,
                    q_up.scale,
                );
                assert!(ok, "the pre-decided FFN forward arm must not fall back");
                // the post-glu sites: nd rmsnorm reading the
                // device-resident p + down accumulate + the residual
                // add (ONE batched GPU phase; nd stays ZERO on host —
                // the device twin is the down STE's own operand)
                let ok = crate::tinymlm_gpu::forward_ffn_post_glu_batched(
                    li_ix,
                    t_len,
                    d,
                    f,
                    b,
                    EPS,
                    self.params.view_at(li.ffn.gain_down),
                    &q_down.codes,
                    q_down.scale,
                    &x_attn,
                    &mut x_out,
                );
                assert!(ok, "the pre-decided FFN forward arm must not fall back");
            } else {
                // the fallback: the OFF-arm FFN loop verbatim on the seq's
                // slices
                for s in 0..b {
                    let x_attn = &x_attn[s * m..(s + 1) * m];
                    let w_ffn_norm = self.params.view_at(li.ffn_norm);
                    let n2 = &mut n2[s * m..(s + 1) * m];
                    for t in 0..t_len {
                        rmsnorm_forward_f32(
                            &x_attn[t * d..(t + 1) * d],
                            w_ffn_norm,
                            EPS,
                            &mut n2[t * d..(t + 1) * d],
                        );
                    }
                    let ngate = &mut ngate[s * m..(s + 1) * m];
                    let nup = &mut nup[s * m..(s + 1) * m];
                    let gt = &mut gt[s * tf..(s + 1) * tf];
                    let up = &mut up[s * tf..(s + 1) * tf];
                    for t in 0..t_len {
                        let n2_row = &n2[t * d..(t + 1) * d];
                        rmsnorm_forward_f32(
                            n2_row,
                            self.params.view_at(li.ffn.gain_gate),
                            EPS,
                            &mut ngate[t * d..(t + 1) * d],
                        );
                        rmsnorm_forward_f32(
                            n2_row,
                            self.params.view_at(li.ffn.gain_up),
                            EPS,
                            &mut nup[t * d..(t + 1) * d],
                        );
                        ternary_accumulate(
                            d,
                            &ngate[t * d..(t + 1) * d],
                            &q_gate.codes,
                            q_gate.scale,
                            &mut gt[t * f..(t + 1) * f],
                        );
                        ternary_accumulate(
                            d,
                            &nup[t * d..(t + 1) * d],
                            &q_up.codes,
                            q_up.scale,
                            &mut up[t * f..(t + 1) * f],
                        );
                    }
                    let p = &mut p[s * tf..(s + 1) * tf];
                    glu_fwd_site(&gt, &up, p);
                    let nd = &mut nd[s * tf..(s + 1) * tf];
                    let x_out = &mut x_out[s * m..(s + 1) * m];
                    // x_out starts as x_attn (the OFF arm's `x_attn.clone()`)
                    x_out.copy_from_slice(x_attn);
                    {
                        let q_down = &q_down;
                        let w_gain_down = self.params.view_at(li.ffn.gain_down);
                        let mut d_row = vec![0.0f32; d];
                        for t in 0..t_len {
                            rmsnorm_forward_f32(
                                &p[t * f..(t + 1) * f],
                                w_gain_down,
                                EPS,
                                &mut nd[t * f..(t + 1) * f],
                            );
                            ternary_accumulate(
                                f,
                                &nd[t * f..(t + 1) * f],
                                &q_down.codes,
                                q_down.scale,
                                &mut d_row,
                            );
                            for e in 0..d {
                                x_out[t * d + e] = x_out[t * d + e] + d_row[e];
                            }
                        }
                    }
                }
            }

            layers.push(BatchLayerCache {
                x_in,
                n1,
                nf,
                nc,
                ng,
                a_f,
                a_c,
                a_g,
                h,
                op,
                no,
                x_attn,
                n2,
                ngate,
                nup,
                gt,
                up,
                p,
                nd,
                q_f,
                q_c,
                q_g,
                q_o,
                q_gate,
                q_up,
                q_down,
            });
            x = x_out;
        }

        let x_final = x;
        let mut normed_f = vec![0.0f32; bm];
        let mut logits = vec![0.0f32; b * t_len * c.vocab];
        // ---- the head (the M1c form): the final norm + the lm_head as
        // ONE batched GPU phase (2 launches over the batch's token
        // rows) when the state is live + matched, the per-seq loop
        // verbatim otherwise. Since the identity-swap round the CE
        // site is a SEPARATE GPU phase (the train fold reads the
        // per-row losses; the eval fold keeps the host logits), so
        // the phase still D2Hs the logits for the target gather + the
        // eval fold; in the GPU arm `normed_f`
        // stays ZERO (the device twin is the backward's own operand —
        // the M1a h-slot contract; both arms consult the same liveness
        // condition), while `logits` is ALWAYS written by whichever
        // arm ran ----
        if crate::tinymlm_gpu::head_side_ready(t_len, d, b, c.vocab) {
            let ok = crate::tinymlm_gpu::forward_head_batched(
                t_len,
                d,
                b,
                c.vocab,
                EPS,
                &x_final,
                self.params.view_at(self.final_norm),
                self.params.view_at(self.lm_head),
                &mut logits,
            );
            assert!(ok, "the pre-decided head forward arm must not fall back");
        } else {
            for s in 0..b {
                let x_final_s = &x_final[s * m..(s + 1) * m];
                let normed_f_s = &mut normed_f[s * m..(s + 1) * m];
                let w_final = self.params.view_at(self.final_norm);
                for t in 0..t_len {
                    rmsnorm_forward_f32(
                        &x_final_s[t * d..(t + 1) * d],
                        w_final,
                        EPS,
                        &mut normed_f_s[t * d..(t + 1) * d],
                    );
                }
                let w_lm = self.params.view_at(self.lm_head);
                let logits_s = &mut logits[s * t_len * c.vocab..(s + 1) * t_len * c.vocab];
                for t in 0..t_len {
                    linear_forward(
                        c.vocab,
                        d,
                        &normed_f_s[t * d..(t + 1) * d],
                        w_lm,
                        &mut logits_s[t * c.vocab..(t + 1) * c.vocab],
                    );
                }
            }
        }
        BatchForwardCache {
            layers,
            x_final,
            normed_f,
            logits,
        }
    }

    /// The batched backward: the head per seq (verbatim), then per
    /// layer LAST to FIRST — the FFN + o_proj side per seq producing
    /// the batched `d_op`, ONE batched mixer backward launch, then
    /// the f/c/g input side per seq — then the embedding per seq.
    /// Every kernel WRITES its scratch before the caller reads it
    /// (overwrite semantics, gate-pinned), so the OFF arm's scratch
    /// set is reused at batch level value-safely. The gradient fold
    /// is the OFF arm's own TWO-LEVEL discipline: each seq's site
    /// accumulations complete in their own slab (the per-seq
    /// `loss_and_backward` gradient vector, bit-identical by
    /// construction), then the slabs fold sequences ascending — the
    /// harness caller's own `grad_acc += grads_s` loop, verbatim.
    #[allow(clippy::too_many_lines)]
    fn batch_backward_from(
        &self,
        seqs_tokens: &[Vec<u32>],
        d_loss: f32,
        cache: &BatchForwardCache,
    ) -> Vec<f32> {
        let b = seqs_tokens.len();
        let t_len = seqs_tokens[0].len();
        let c = &self.config;
        let d = c.d_model;
        let f = c.d_ff;
        let v = c.vocab;
        let m = t_len * d;
        let tf = t_len * f;
        let bm = b * m;
        let btf = b * tf;
        let positions = t_len - 1;
        let mut grads = vec![0.0f32; self.params.param_count()];
        // The OFF arm's own two-level fold (the harness discipline the
        // det-gate's OFF arm and the rig's train_batch share): each
        // seq's site accumulations complete in ITS OWN slab —
        // bit-identical by construction to the per-seq
        // `loss_and_backward` gradient vector (same adds, same order,
        // zeroed start) — and only then do the slabs fold into the
        // batch accumulator sequences ascending, exactly the OFF
        // arm's `grad_acc += grads_s` loop. Folding the (seq,
        // position) contributions interleaved instead would be a
        // DIFFERENT reduction tree ((G_0 + G_1) vs
        // ((g_{0,0} + …) + g_{1,0}) + …) — the bug the composition
        // gate caught at its first run.
        let mut slab: Vec<Vec<f32>> = (0..b)
            .map(|_| vec![0.0f32; self.params.param_count()])
            .collect();
        let mut d_resid = vec![0.0f32; bm];

        // ---- head: lm_head → final RMSNorm (positions 0..positions).
        // The M1c form: the softmax-CE site hoisted (CPU in BOTH arms —
        // the libm exp seam, per-position rows into the batch d_logits
        // flat; the position-(t_len−1) rows stay ZERO by the OFF arm's
        // own bound), then the lm_head d_x/d_w + the final-norm
        // backward as ONE batched GPU phase (3 launches reading the
        // forward's device-resident state); the per-seq loop verbatim
        // as the fallback. The head's gradient pieces fold AFTER the
        // slab fold (below) — the harness's own trees, the
        // off_lm/off_final ranges disjoint from every layer site ----
        let off_lm = self.params.entry(self.lm_head).offset;
        let off_final = self.params.entry(self.final_norm).offset;
        // the head's GPU-arm pieces (None in the fallback arm)
        let mut head_final_dw_rows: Option<Vec<f32>> = None;
        let mut head_lm_dw: Option<Vec<f32>> = None;
        if crate::tinymlm_gpu::head_side_ready(t_len, d, b, v) {
            // the one-hot delta (the identity-swap round: the CE
            // backward runs on the GPU as the stats+apply pair — the
            // host CE-bwd loop died with the CPU seam). The d_loss/P
            // scaling is applied ONCE via d_ce, exactly like the OFF
            // arm; the seq-boundary rows ride the next seq's token —
            // computed-but-unread (the position-(t_len−1) bound).
            let d_ce = d_loss / positions as f32;
            let mut delta = vec![0.0f32; b * t_len * v];
            let tokens_flat: Vec<u32> =
                seqs_tokens.iter().flat_map(|t| t.iter().copied()).collect();
            for ti in 0..b * t_len - 1 {
                delta[ti * v + tokens_flat[ti + 1] as usize] = 1.0;
            }
            let mut final_dw_rows = vec![0.0f32; bm];
            let mut lm_dw = vec![0.0f32; v * d];
            let ok = crate::tinymlm_gpu::backward_head_batched(
                t_len,
                d,
                b,
                v,
                EPS,
                &delta,
                d_ce,
                &mut d_resid,
                &mut final_dw_rows,
                &mut lm_dw,
            );
            assert!(ok, "the pre-decided head backward arm must not fall back");
            head_final_dw_rows = Some(final_dw_rows);
            head_lm_dw = Some(lm_dw);
        } else {
            let w_lm = self.params.view_at(self.lm_head);
            let w_final = self.params.view_at(self.final_norm);
            for s in 0..b {
                let tokens = &seqs_tokens[s];
                let d_resid = &mut d_resid[s * m..(s + 1) * m];
                let logits = &cache.logits[s * t_len * v..(s + 1) * t_len * v];
                let normed_f = &cache.normed_f[s * m..(s + 1) * m];
                let x_final = &cache.x_final[s * m..(s + 1) * m];
                let mut d_logits_row = vec![0.0f32; v];
                let mut d_normed_f_row = vec![0.0f32; d];
                let mut d_sub = vec![0.0f32; d];
                let mut d_w_lm = vec![0.0f32; v * d];
                let mut d_w_norm = vec![0.0f32; d];
                // the d_loss/P scaling is applied ONCE, here, not per position
                let d_ce = d_loss / positions as f32;
                for t in 0..positions {
                    ce_bwd_site(
                        &logits[t * v..(t + 1) * v],
                        tokens[t + 1],
                        d_ce,
                        &mut d_logits_row,
                    );
                    linear_backward(
                        v,
                        d,
                        &normed_f[t * d..(t + 1) * d],
                        w_lm,
                        &d_logits_row,
                        &mut d_normed_f_row,
                        &mut d_w_lm,
                    );
                    add_into(&mut slab[s], off_lm, &d_w_lm);
                    rmsnorm_backward_f32(
                        &x_final[t * d..(t + 1) * d],
                        w_final,
                        EPS,
                        &d_normed_f_row,
                        &mut d_sub,
                        &mut d_w_norm,
                    );
                    add_into(&mut slab[s], off_final, &d_w_norm);
                    d_resid[t * d..(t + 1) * d].copy_from_slice(&d_sub);
                }
            }
        }

        // scratch buffers, sized for the largest weight in a layer —
        // the OFF arm's own set at batch level (every kernel WRITES
        // its scratch before the caller reads it, so reuse across
        // layers/seqs/positions is value-safe)
        let w_scratch_len = (d * d).max(d * f);
        let mut d_nd = vec![0.0f32; f]; // down-BitLinear normed-input adjoint
        let mut d_p = vec![0.0f32; f];
        let mut d_gt = vec![0.0f32; f];
        let mut d_up = vec![0.0f32; f];
        let mut d_ngate = vec![0.0f32; d];
        let mut d_nup = vec![0.0f32; d];
        let mut d_n2 = vec![0.0f32; d];
        let mut d_gate_x = vec![0.0f32; d];
        let mut d_up_x = vec![0.0f32; d];
        let mut d_sub = vec![0.0f32; d];
        let mut d_no = vec![0.0f32; d];
        let mut d_nf = vec![0.0f32; d];
        let mut d_nc = vec![0.0f32; d];
        let mut d_ng = vec![0.0f32; d];
        let mut d_f_x = vec![0.0f32; d];
        let mut d_c_x = vec![0.0f32; d];
        let mut d_g_x = vec![0.0f32; d];
        let mut d_n1 = vec![0.0f32; d];
        let mut d_w_scratch = vec![0.0f32; w_scratch_len];
        let mut d_gain_scratch = vec![0.0f32; f.max(d)];
        let mut d_op = vec![0.0f32; bm];
        let mut d_a_f = vec![0.0f32; bm];
        let mut d_a_c = vec![0.0f32; bm];
        let mut d_a_g = vec![0.0f32; bm];

        // ---- layers, LAST to FIRST ----
        for l in (0..c.n_layers).rev() {
            let lc = &cache.layers[l];
            let li = &self.layers[l];
            let gain_gate = self.params.view_at(li.ffn.gain_gate);
            let gain_up = self.params.view_at(li.ffn.gain_up);
            let gain_down = self.params.view_at(li.ffn.gain_down);
            let w_ffn_norm = self.params.view_at(li.ffn_norm);
            let off_w_gate = self.params.entry(li.ffn.w_gate).offset;
            let off_gain_gate = self.params.entry(li.ffn.gain_gate).offset;
            let off_w_up = self.params.entry(li.ffn.w_up).offset;
            let off_gain_up = self.params.entry(li.ffn.gain_up).offset;
            let off_w_down = self.params.entry(li.ffn.w_down).offset;
            let off_gain_down = self.params.entry(li.ffn.gain_down).offset;
            let off_ffn_norm = self.params.entry(li.ffn_norm).offset;

            // ---- FFN backward per seq (the OFF-arm loop verbatim):
            // the residual split + the sublayer adjoints, positions
            // ascending. The o-site follows as its own phase (the
            // M1b class-2 batched form) — it needs the WHOLE batch's
            // d_x_attn, so it hoists out of the per-seq loop ----
            // ---- FFN backward per seq (the OFF-arm loop verbatim):
            // the residual split + the sublayer adjoints, positions
            // ascending. The o-site follows as its own phase (the
            // M1b class-2 batched form) — it needs the WHOLE batch's
            // d_x_attn, so it hoists out of the per-seq loop ----
            let mut d_x_attn = d_resid.clone();
            if crate::tinymlm_gpu::ffn_side_ready(l, t_len, d, f, b) {
                // ---- the down site + the glu backward (GPU): ONE
                // transpose + ONE segmented STE + ONE f-wide gain
                // rmsnorm backward (d_p DEVICE-RESIDENT into the glu
                // backward's own operand slot), then ONE glu backward
                // launch writing d_g/d_u device-side into the packed
                // ffn_dgu — the identity-swap round killed the CPU
                // seam and its d_p D2H + dgu H2D crossings ----
                let mut gain_down_dw = vec![0.0f32; btf];
                let mut down_ste = vec![0.0f32; d * f];
                let ok = crate::tinymlm_gpu::backward_ffn_down_batched(
                    l,
                    t_len,
                    d,
                    f,
                    b,
                    EPS,
                    &d_resid,
                    lc.q_down.scale,
                    &mut gain_down_dw,
                    &mut down_ste,
                );
                assert!(ok, "the pre-decided FFN backward arm must not fall back");
                // the folds — the OFF arm's own two-level trees
                fold_dw_rows(&mut grads, off_gain_down, &gain_down_dw, t_len, f, b);
                for (g, x) in grads[off_w_down..off_w_down + d * f]
                    .iter_mut()
                    .zip(&down_ste)
                {
                    *g += *x;
                }
                // ---- the gate/up + ffn_norm sites (GPU): reading the
                // glu backward's device-resident dgu output ----
                let mut gain_gate_dw = vec![0.0f32; bm];
                let mut gain_up_dw = vec![0.0f32; bm];
                let mut ste_gate = vec![0.0f32; f * d];
                let mut ste_up = vec![0.0f32; f * d];
                let mut d_sub_rows = vec![0.0f32; bm];
                let mut ffn_norm_dw = vec![0.0f32; bm];
                let ok = crate::tinymlm_gpu::backward_ffn_gateup_batched(
                    l,
                    t_len,
                    d,
                    f,
                    b,
                    EPS,
                    lc.q_gate.scale,
                    lc.q_up.scale,
                    &mut gain_gate_dw,
                    &mut gain_up_dw,
                    &mut ste_gate,
                    &mut ste_up,
                    &mut d_sub_rows,
                    &mut ffn_norm_dw,
                );
                assert!(ok, "the pre-decided FFN backward arm must not fall back");
                // the folds — the OFF arm's own two-level trees
                fold_dw_rows(&mut grads, off_gain_gate, &gain_gate_dw, t_len, d, b);
                fold_dw_rows(&mut grads, off_gain_up, &gain_up_dw, t_len, d, b);
                for (g, x) in grads[off_w_gate..off_w_gate + f * d]
                    .iter_mut()
                    .zip(&ste_gate)
                {
                    *g += *x;
                }
                for (g, x) in grads[off_w_up..off_w_up + f * d].iter_mut().zip(&ste_up) {
                    *g += *x;
                }
                fold_dw_rows(&mut grads, off_ffn_norm, &ffn_norm_dw, t_len, d, b);
                // the residual accumulation into the layer's residual
                // adjoint — the OFF arm's own per-element order
                for r in 0..bm {
                    d_x_attn[r] = d_x_attn[r] + d_sub_rows[r];
                }
            } else {
                // the fallback: the OFF-arm loop verbatim, per seq positions
                // ascending
                for s in 0..b {
                    let d_resid_s = &d_resid[s * m..(s + 1) * m];
                    let d_x_attn = &mut d_x_attn[s * m..(s + 1) * m];
                    let x_attn = &lc.x_attn[s * m..(s + 1) * m];
                    let n2 = &lc.n2[s * m..(s + 1) * m];
                    let ngate = &lc.ngate[s * m..(s + 1) * m];
                    let nup = &lc.nup[s * m..(s + 1) * m];
                    let gt = &lc.gt[s * tf..(s + 1) * tf];
                    let up = &lc.up[s * tf..(s + 1) * tf];
                    let p = &lc.p[s * tf..(s + 1) * tf];
                    let nd = &lc.nd[s * tf..(s + 1) * tf];
                    // ---- FFN sublayer backward: d_resid splits over
                    // x_attn (residual, first) and the sublayer path.
                    // Positions ascending (verbatim) ----
                    for t in 0..t_len {
                        let d_row = &d_resid_s[t * d..(t + 1) * d];
                        // down BitLinear: adjoint through the forward's codes
                        ternary_accumulate_transpose(
                            d,
                            f,
                            d_row,
                            &lc.q_down.codes,
                            lc.q_down.scale,
                            &mut d_nd,
                        );
                        ternary_weight_grad(
                            d,
                            f,
                            d_row,
                            &nd[t * f..(t + 1) * f],
                            &mut d_w_scratch[..d * f],
                        );
                        add_into(&mut slab[s], off_w_down, &d_w_scratch[..d * f]);
                        rmsnorm_backward_f32(
                            &p[t * f..(t + 1) * f],
                            gain_down,
                            EPS,
                            &d_nd,
                            &mut d_p,
                            &mut d_gain_scratch[..f],
                        );
                        add_into(&mut slab[s], off_gain_down, &d_gain_scratch[..f]);
                        glu_bwd_site(
                            &gt[t * f..(t + 1) * f],
                            &up[t * f..(t + 1) * f],
                            &d_p,
                            &mut d_gt,
                            &mut d_up,
                        );
                        // gate BitLinear
                        ternary_accumulate_transpose(
                            f,
                            d,
                            &d_gt,
                            &lc.q_gate.codes,
                            lc.q_gate.scale,
                            &mut d_ngate,
                        );
                        ternary_weight_grad(
                            f,
                            d,
                            &d_gt,
                            &ngate[t * d..(t + 1) * d],
                            &mut d_w_scratch[..f * d],
                        );
                        add_into(&mut slab[s], off_w_gate, &d_w_scratch[..f * d]);
                        rmsnorm_backward_f32(
                            &n2[t * d..(t + 1) * d],
                            gain_gate,
                            EPS,
                            &d_ngate,
                            &mut d_gate_x,
                            &mut d_gain_scratch[..d],
                        );
                        add_into(&mut slab[s], off_gain_gate, &d_gain_scratch[..d]);
                        // up BitLinear
                        ternary_accumulate_transpose(
                            f,
                            d,
                            &d_up,
                            &lc.q_up.codes,
                            lc.q_up.scale,
                            &mut d_nup,
                        );
                        ternary_weight_grad(
                            f,
                            d,
                            &d_up,
                            &nup[t * d..(t + 1) * d],
                            &mut d_w_scratch[..f * d],
                        );
                        add_into(&mut slab[s], off_w_up, &d_w_scratch[..f * d]);
                        rmsnorm_backward_f32(
                            &n2[t * d..(t + 1) * d],
                            gain_up,
                            EPS,
                            &d_nup,
                            &mut d_up_x,
                            &mut d_gain_scratch[..d],
                        );
                        add_into(&mut slab[s], off_gain_up, &d_gain_scratch[..d]);
                        // d_n2 = d_gate + d_up, gate contribution first — fixed
                        for e in 0..d {
                            d_n2[e] = d_gate_x[e] + d_up_x[e];
                        }
                        rmsnorm_backward_f32(
                            &x_attn[t * d..(t + 1) * d],
                            w_ffn_norm,
                            EPS,
                            &d_n2,
                            &mut d_sub,
                            &mut d_gain_scratch[..d],
                        );
                        add_into(&mut slab[s], off_ffn_norm, &d_gain_scratch[..d]);
                        // residual accumulation: residual path + sublayer path
                        for e in 0..d {
                            d_x_attn[t * d + e] = d_x_attn[t * d + e] + d_sub[e];
                        }
                    }
                }
            }

            // ---- the o_proj site (the M1b class-2 form): ONE batched
            // GPU phase — the o transpose, the w_o STE (the segmented
            // two-level tree), the gain_o rmsnorm backward — with the
            // per-seq CPU loops as the fallback ----
            {
                let off_w_o = self.params.entry(li.mixer.w_o).offset;
                let off_gain_o = self.params.entry(li.mixer.gain_o).offset;
                let off_b_o = self.params.entry(li.mixer.b_o).offset;
                let mut gain_o_dw = vec![0.0f32; bm];
                let mut o_ste = vec![0.0f32; d * d];
                if crate::tinymlm_gpu::backward_output_batched(
                    l,
                    t_len,
                    d,
                    b,
                    EPS,
                    &d_x_attn,
                    lc.q_o.scale,
                    &mut gain_o_dw,
                    &mut o_ste,
                ) {
                    // the folds — the OFF arm's own two-level trees
                    // (per-seq t-ascending sums folded s-ascending;
                    // each parameter offset is touched by exactly one
                    // site, so per-element the trees are identical —
                    // gated bit-equal by the fold test + the det-gate)
                    fold_dw_rows(&mut grads, off_gain_o, &gain_o_dw, t_len, d, b);
                    for (g, x) in grads[off_w_o..off_w_o + d * d].iter_mut().zip(&o_ste) {
                        *g += *x;
                    }
                    fold_dw_rows(&mut grads, off_b_o, &d_x_attn, t_len, d, b);
                } else {
                    // the fallback: the OFF-arm o-site loop verbatim on
                    // the seq's slices (positions ascending — the
                    // parameter accumulation order)
                    let gain_o = self.params.view_at(li.mixer.gain_o);
                    for s in 0..b {
                        let d_x_attn = &d_x_attn[s * m..(s + 1) * m];
                        let op = &lc.op[s * m..(s + 1) * m];
                        let no = &lc.no[s * m..(s + 1) * m];
                        let d_op = &mut d_op[s * m..(s + 1) * m];
                        for t in 0..t_len {
                            let d_o_row = &d_x_attn[t * d..(t + 1) * d];
                            ternary_accumulate_transpose(
                                d,
                                d,
                                d_o_row,
                                &lc.q_o.codes,
                                lc.q_o.scale,
                                &mut d_no,
                            );
                            ternary_weight_grad(
                                d,
                                d,
                                d_o_row,
                                &no[t * d..(t + 1) * d],
                                &mut d_w_scratch[..d * d],
                            );
                            add_into(&mut slab[s], off_w_o, &d_w_scratch[..d * d]);
                            for e in 0..d {
                                slab[s][off_b_o + e] += d_o_row[e];
                            }
                            rmsnorm_backward_f32(
                                &op[t * d..(t + 1) * d],
                                gain_o,
                                EPS,
                                &d_no,
                                &mut d_op[t * d..(t + 1) * d],
                                &mut d_gain_scratch[..d],
                            );
                            add_into(&mut slab[s], off_gain_o, &d_gain_scratch[..d]);
                        }
                    }
                }
            }

            // ---- ONE batched mixer backward per layer (the M1b form;
            // the launch reads the forward's device-resident a_*/h
            // twins — the host `lc.h` flat is the fallback path's own
            // input) ----
            crate::tinymlm_gpu::backward_mixer_batched(
                l, t_len, d, b, &lc.a_f, &lc.a_c, &lc.a_g, &lc.h, &d_op, &mut d_a_f, &mut d_a_c,
                &mut d_a_g,
            );

            // ---- f/c/g BitLinears + attn_norm + residual assembly
            // (the M1b class-2 form): ONE batched GPU phase — the 3
            // transposes, the 3 segmented STEs, the 3 gain rmsnorm
            // backwards, the host d_n1 assembly (the OFF arm's own
            // `(d_f + d_c) + d_g` order), the attn_norm backward —
            // with the per-seq CPU loops as the fallback ----
            {
                let off_w_f = self.params.entry(li.mixer.w_f).offset;
                let off_gain_f = self.params.entry(li.mixer.gain_f).offset;
                let off_b_f = self.params.entry(li.mixer.b_f).offset;
                let off_w_c = self.params.entry(li.mixer.w_c).offset;
                let off_gain_c = self.params.entry(li.mixer.gain_c).offset;
                let off_b_c = self.params.entry(li.mixer.b_c).offset;
                let off_w_g = self.params.entry(li.mixer.w_g).offset;
                let off_gain_g = self.params.entry(li.mixer.gain_g).offset;
                let off_b_g = self.params.entry(li.mixer.b_g).offset;
                let off_attn_norm = self.params.entry(li.attn_norm).offset;
                let mut gain_f_dw = vec![0.0f32; bm];
                let mut gain_c_dw = vec![0.0f32; bm];
                let mut gain_g_dw = vec![0.0f32; bm];
                let mut ste_f = vec![0.0f32; d * d];
                let mut ste_c = vec![0.0f32; d * d];
                let mut ste_g = vec![0.0f32; d * d];
                let mut d_x_in = vec![0.0f32; bm];
                let mut attn_norm_dw = vec![0.0f32; bm];
                if crate::tinymlm_gpu::backward_input_batched(
                    l,
                    t_len,
                    d,
                    b,
                    EPS,
                    lc.q_f.scale,
                    lc.q_c.scale,
                    lc.q_g.scale,
                    &mut gain_f_dw,
                    &mut gain_c_dw,
                    &mut gain_g_dw,
                    &mut ste_f,
                    &mut ste_c,
                    &mut ste_g,
                    &mut d_x_in,
                    &mut attn_norm_dw,
                ) {
                    // the folds — the OFF arm's own two-level trees
                    // (gated bit-equal by the fold test + the det-gate)
                    fold_dw_rows(&mut grads, off_gain_f, &gain_f_dw, t_len, d, b);
                    fold_dw_rows(&mut grads, off_gain_c, &gain_c_dw, t_len, d, b);
                    fold_dw_rows(&mut grads, off_gain_g, &gain_g_dw, t_len, d, b);
                    for (g, x) in grads[off_w_f..off_w_f + d * d].iter_mut().zip(&ste_f) {
                        *g += *x;
                    }
                    for (g, x) in grads[off_w_c..off_w_c + d * d].iter_mut().zip(&ste_c) {
                        *g += *x;
                    }
                    for (g, x) in grads[off_w_g..off_w_g + d * d].iter_mut().zip(&ste_g) {
                        *g += *x;
                    }
                    fold_dw_rows(&mut grads, off_b_f, &d_a_f, t_len, d, b);
                    fold_dw_rows(&mut grads, off_b_c, &d_a_c, t_len, d, b);
                    fold_dw_rows(&mut grads, off_b_g, &d_a_g, t_len, d, b);
                    fold_dw_rows(&mut grads, off_attn_norm, &attn_norm_dw, t_len, d, b);
                    // the residual accumulation into the layer-input
                    // adjoint — the OFF arm's own per-element order
                    for r in 0..bm {
                        d_x_attn[r] = d_x_attn[r] + d_x_in[r];
                    }
                } else {
                    // the fallback: the OFF-arm loop verbatim, per seq
                    // positions ascending (the parameter accumulation
                    // order)
                    let gain_f = self.params.view_at(li.mixer.gain_f);
                    let gain_c = self.params.view_at(li.mixer.gain_c);
                    let gain_g = self.params.view_at(li.mixer.gain_g);
                    let w_attn_norm = self.params.view_at(li.attn_norm);
                    for s in 0..b {
                        let d_x_attn = &mut d_x_attn[s * m..(s + 1) * m];
                        let d_a_f = &d_a_f[s * m..(s + 1) * m];
                        let d_a_c = &d_a_c[s * m..(s + 1) * m];
                        let d_a_g = &d_a_g[s * m..(s + 1) * m];
                        let n1 = &lc.n1[s * m..(s + 1) * m];
                        let nf = &lc.nf[s * m..(s + 1) * m];
                        let nc = &lc.nc[s * m..(s + 1) * m];
                        let ng = &lc.ng[s * m..(s + 1) * m];
                        let x_in = &lc.x_in[s * m..(s + 1) * m];
                        for t in 0..t_len {
                            let d_a_f_row = &d_a_f[t * d..(t + 1) * d];
                            let d_a_c_row = &d_a_c[t * d..(t + 1) * d];
                            let d_a_g_row = &d_a_g[t * d..(t + 1) * d];
                            // f
                            ternary_accumulate_transpose(
                                d,
                                d,
                                d_a_f_row,
                                &lc.q_f.codes,
                                lc.q_f.scale,
                                &mut d_nf,
                            );
                            ternary_weight_grad(
                                d,
                                d,
                                d_a_f_row,
                                &nf[t * d..(t + 1) * d],
                                &mut d_w_scratch[..d * d],
                            );
                            add_into(&mut slab[s], off_w_f, &d_w_scratch[..d * d]);
                            for e in 0..d {
                                slab[s][off_b_f + e] += d_a_f_row[e];
                            }
                            rmsnorm_backward_f32(
                                &n1[t * d..(t + 1) * d],
                                gain_f,
                                EPS,
                                &d_nf,
                                &mut d_f_x,
                                &mut d_gain_scratch[..d],
                            );
                            add_into(&mut slab[s], off_gain_f, &d_gain_scratch[..d]);
                            // c
                            ternary_accumulate_transpose(
                                d,
                                d,
                                d_a_c_row,
                                &lc.q_c.codes,
                                lc.q_c.scale,
                                &mut d_nc,
                            );
                            ternary_weight_grad(
                                d,
                                d,
                                d_a_c_row,
                                &nc[t * d..(t + 1) * d],
                                &mut d_w_scratch[..d * d],
                            );
                            add_into(&mut slab[s], off_w_c, &d_w_scratch[..d * d]);
                            for e in 0..d {
                                slab[s][off_b_c + e] += d_a_c_row[e];
                            }
                            rmsnorm_backward_f32(
                                &n1[t * d..(t + 1) * d],
                                gain_c,
                                EPS,
                                &d_nc,
                                &mut d_c_x,
                                &mut d_gain_scratch[..d],
                            );
                            add_into(&mut slab[s], off_gain_c, &d_gain_scratch[..d]);
                            // g
                            ternary_accumulate_transpose(
                                d,
                                d,
                                d_a_g_row,
                                &lc.q_g.codes,
                                lc.q_g.scale,
                                &mut d_ng,
                            );
                            ternary_weight_grad(
                                d,
                                d,
                                d_a_g_row,
                                &ng[t * d..(t + 1) * d],
                                &mut d_w_scratch[..d * d],
                            );
                            add_into(&mut slab[s], off_w_g, &d_w_scratch[..d * d]);
                            for e in 0..d {
                                slab[s][off_b_g + e] += d_a_g_row[e];
                            }
                            rmsnorm_backward_f32(
                                &n1[t * d..(t + 1) * d],
                                gain_g,
                                EPS,
                                &d_ng,
                                &mut d_g_x,
                                &mut d_gain_scratch[..d],
                            );
                            add_into(&mut slab[s], off_gain_g, &d_gain_scratch[..d]);
                            // d_n1 = (d_f + d_c) + d_g, f/c/g order — fixed
                            for e in 0..d {
                                d_n1[e] = (d_f_x[e] + d_c_x[e]) + d_g_x[e];
                            }
                            rmsnorm_backward_f32(
                                &x_in[t * d..(t + 1) * d],
                                w_attn_norm,
                                EPS,
                                &d_n1,
                                &mut d_sub,
                                &mut d_gain_scratch[..d],
                            );
                            add_into(&mut slab[s], off_attn_norm, &d_gain_scratch[..d]);
                            // residual accumulation into the layer-input adjoint
                            for e in 0..d {
                                d_x_attn[t * d + e] = d_x_attn[t * d + e] + d_sub[e];
                            }
                        }
                    }
                }
            }
            d_resid = d_x_attn;
        }

        // ---- embedding, per seq: the kernel ZEROES its table first,
        // so the per-seq scratch + the slab write reproduce the OFF
        // arm's per-seq `grads_s[emb]` exactly (the kernel's own
        // zero-then-scatter fold) ----
        {
            let emb = self.params.entry(self.tok_emb);
            let mut d_emb = vec![0.0f32; c.vocab * d];
            for s in 0..b {
                dashi_kernels::embedding::embedding_backward(
                    &seqs_tokens[s],
                    &d_resid[s * m..(s + 1) * m],
                    c.vocab,
                    d,
                    &mut d_emb,
                );
                add_into(&mut slab[s], emb.offset, &d_emb);
            }
        }
        // the cross-seq fold: the slabs' completed per-seq sums fold
        // sequences ascending — the OFF arm caller's own loop,
        // verbatim (`grad_acc += grads_s` per seq)
        for s in 0..b {
            for (acc, g) in grads.iter_mut().zip(&slab[s]) {
                *acc += *g;
            }
        }
        // the head's GPU-arm folds (the harness's own trees; the
        // off_lm/off_final ranges are disjoint from every layer site,
        // so the slab fold above left them ZERO): the final-norm gain
        // grads per seq (t-ascending adds from zero, the per-seq sums
        // folded s-ascending — the OFF arm's own two-level tree, the t
        // bound at positions EXACTLY, matching its head loop), and the
        // lm_head d_w as the disjoint-range copy (the SEGMENTED kernel
        // already computed the harness's exact (s,t) chain from zero —
        // bit-equivalent to the slab's per-position adds + the fold)
        if let Some(rows) = head_final_dw_rows {
            let mut scratch = vec![0.0f32; d];
            for s in 0..b {
                for e in scratch.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..positions {
                    let ti = s * t_len + t;
                    for e in 0..d {
                        scratch[e] += rows[ti * d + e];
                    }
                }
                for e in 0..d {
                    grads[off_final + e] += scratch[e];
                }
            }
        }
        if let Some(lm_dw) = head_lm_dw {
            grads[off_lm..off_lm + v * d].copy_from_slice(&lm_dw);
        }
        grads
    }
}

/// The OFF arm's own two-level gradient fold for a per-row gradient
/// buffer (`rows` = the batch's per-token rows, seq-major): each seq's
/// rows sum positions-ascending from zero (the per-position `add_into`
/// chain into the per-seq slab), and the per-seq sums fold
/// sequences-ascending into the accumulator (the harness caller's own
/// `grad_acc += grads_s` loop) — the exact reduction tree the per-seq
/// composition performs. Used by the M1b class-2 GPU arms (the gain
/// `d_w` row folds, the bias-grad folds); each parameter offset is
/// touched by exactly ONE site, so per-element this tree is identical
/// to the slab path's. Gated bit-equal by
/// `fold_dw_rows_matches_per_position_slab_fold` plus the det-gate's
/// ON≡OFF bit-identity.
#[cfg(feature = "cutile")]
fn fold_dw_rows(grads: &mut [f32], off: usize, rows: &[f32], t_len: usize, d: usize, seqs: usize) {
    let m = t_len * d;
    let mut scratch = vec![0.0f32; d];
    for s in 0..seqs {
        for e in scratch.iter_mut() {
            *e = 0.0;
        }
        for t in 0..t_len {
            for e in 0..d {
                scratch[e] += rows[s * m + t * d + e];
            }
        }
        for e in 0..d {
            grads[off + e] += scratch[e];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashi_data::SplitMix64;
    use dashi_opt::AdamW;
    use dashi_train::{dp_step, LocalCombine};

    fn mlm_config() -> TinyMLMConfig {
        TinyMLMConfig {
            vocab: 16,
            d_model: 32,
            n_layers: 2,
            d_ff: 64,
            max_seq: 64,
            seed: 0x7175CE,
        }
    }

    fn mlm_tokens(seed: u64, len: usize, vocab: u32) -> Vec<u32> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| (rng.next_u64() % vocab as u64) as u32)
            .collect()
    }

    #[test]
    fn forward_shape_and_finiteness() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(1, 16, 16);
        let logits = model.forward(&tokens);
        assert_eq!(logits.len(), 16 * 16);
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn loss_near_ln_vocab_at_init() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(1, 16, 16);
        let loss = model.loss(&tokens);
        assert!((loss - 16.0f32.ln()).abs() < 0.5, "loss {loss}");
    }

    #[test]
    fn forward_and_backward_deterministic() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(7, 12, 16);
        assert_eq!(model.forward(&tokens), model.forward(&tokens));
        assert_eq!(model.backward(&tokens, 1.0), model.backward(&tokens, 1.0));
    }

    #[test]
    fn backward_gradient_magnitudes_nonzero_across_param_types() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(7, 12, 16);
        let grads = model.backward(&tokens, 1.0);
        for name in [
            "tok_emb",
            "l0.attn_norm",
            "l0.mixer.w_f",
            "l0.mixer.gain_c",
            "l0.mixer.b_o",
            "l0.ffn_norm",
            "l0.ffn.w_gate",
            "l0.ffn.gain_down",
            "l1.mixer.w_o",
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

    #[test]
    fn config_validation_panics() {
        let result = std::panic::catch_unwind(|| {
            TinyMLM::new(TinyMLMConfig {
                vocab: 16,
                d_model: 0,
                n_layers: 1,
                d_ff: 4,
                max_seq: 8,
                seed: 1,
            })
        });
        assert!(result.is_err());
        let result = std::panic::catch_unwind(|| {
            TinyMLM::new(TinyMLMConfig {
                vocab: 16,
                d_model: 8,
                n_layers: 1,
                d_ff: 4,
                max_seq: 1,
                seed: 1,
            })
        });
        assert!(result.is_err());
    }

    /// End-to-end wiring check: central finite differences of the FULL loss
    /// in f32 (h = 1e-2) against the hand-written backward, at 12 parameter
    /// indices across every NON-TERNARY block type.
    ///
    /// The latent ternary weights are deliberately NOT probed: the
    /// quantizer is locally constant, so the true FD there is ~0 while the
    /// STE gradient is deliberately different — the STE is a surrogate,
    /// not the derivative. Probing the non-latent parameters fully pins
    /// the wiring AROUND the codes (every adjoint that reaches them flows
    /// through the quantized weights, held fixed under these probes).
    #[test]
    fn end_to_end_gradient_check_f32_central_fd_non_ternary() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(0xFD, 12, 16);
        let grads = model.backward(&tokens, 1.0);
        let h = 1e-2f32;

        let probes: Vec<(String, usize)> = vec![
            ("tok_emb".to_string(), 0),
            ("tok_emb".to_string(), 16 * 32 - 1),
            ("l0.attn_norm".to_string(), 3),
            ("l0.mixer.gain_f".to_string(), 5),
            ("l0.mixer.b_f".to_string(), 7),
            ("l0.mixer.b_c".to_string(), 9),
            ("l0.mixer.gain_o".to_string(), 11),
            ("l0.mixer.b_o".to_string(), 13),
            ("l0.ffn_norm".to_string(), 1),
            ("l0.ffn.gain_gate".to_string(), 2),
            ("l0.ffn.gain_down".to_string(), 17),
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
            assert!(
                err <= 5e-2 * (1.0 + g.abs()) + 5e-4,
                "{name}[{elem}]: fd={fd} g={g} err={err}"
            );
        }
        println!("worst relative error: {worst_rel:.5}");
    }

    #[test]
    fn from_params_rebuilds_the_model_bit_exactly() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(0xCE, 9, 16);
        let rebuilt = TinyMLM::from_params(mlm_config(), model.params.data().to_vec());
        assert_eq!(model.forward(&tokens), rebuilt.forward(&tokens));
        let short = vec![0.0f32; model.params.param_count() - 1];
        let result = std::panic::catch_unwind(move || TinyMLM::from_params(mlm_config(), short));
        assert!(result.is_err());
    }

    /// The QAT smoke: 100 AdamW steps on a repeating 16-token pattern —
    /// the latent weights must train THROUGH the ternary bottleneck.
    #[test]
    fn training_smoke_loss_drops() {
        let mut rng = SplitMix64::new(0x5EED_2);
        let pattern: Vec<u32> = (0..16).map(|_| (rng.next_u64() % 16) as u32).collect();
        let mut model = TinyMLM::new(mlm_config());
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
        println!("tinymlm smoke: initial {first}, final {last}");
        assert!(first.is_finite() && last.is_finite());
        assert!(last < first, "no training: {first} → {last}");
        assert!(losses.iter().all(|l| l.is_finite()));
    }

    /// The determinism gate: every step bit-identical across two runs.
    #[test]
    fn training_bit_deterministic_every_step() {
        let run = || {
            let mut rng = SplitMix64::new(0x5EED_2);
            let pattern: Vec<u32> = (0..16).map(|_| (rng.next_u64() % 16) as u32).collect();
            let mut model = TinyMLM::new(mlm_config());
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

    /// The quantized weight path is a pure function of the latents: same
    /// params → same codes → bit-identical forward (also implied by
    /// `forward_and_backward_deterministic`, pinned here at the loss level
    /// for the training-loop composition).
    #[test]
    fn loss_and_backward_bit_stable_across_calls() {
        let model = TinyMLM::new(mlm_config());
        let tokens = mlm_tokens(0x57AB, 10, 16);
        let (la, ga) = model.loss_and_backward(&tokens, 1.0);
        let (lb, gb) = model.loss_and_backward(&tokens, 1.0);
        assert_eq!(la.to_bits(), lb.to_bits());
        for (a, b) in ga.iter().zip(&gb) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// The M1b batched composition vs the production per-seq fold
    /// (dashi #4, behind `cutile`): with the mixer GPU state
    /// UNINITIALIZED the batched dispatchers take the per-seq
    /// companion fallback, so this gates the LOOP INTERCHANGE itself
    /// (the flat restructure, the per-layer phases, the seq-order
    /// loss/grad folds) against the OFF arm's own composition —
    /// bit-exact, at the test shape AND the science shape.
    #[cfg(feature = "cutile")]
    #[test]
    fn batched_composition_bit_matches_per_seq_fold() {
        for cfg in [mlm_config(), {
            let mut c = mlm_config();
            c.d_model = 128;
            c.d_ff = 512;
            c.max_seq = 8;
            c
        }] {
            let model = TinyMLM::new(cfg);
            let b = 8usize;
            let seqs: Vec<Vec<u32>> = (0..b)
                .map(|s| mlm_tokens(0xBA7C5 + s as u64, 4, model.config.vocab as u32))
                .collect();
            let d_loss = 1.0 / b as f32;
            // the OFF arm's own per-seq fold, verbatim
            let mut loss_ref = 0.0f32;
            let mut grads_ref = vec![0.0f32; model.params.param_count()];
            for tokens in &seqs {
                let (loss, grads) = model.loss_and_backward(tokens, d_loss);
                loss_ref += loss;
                for (a, g) in grads_ref.iter_mut().zip(&grads) {
                    *a += *g;
                }
            }
            let (loss_b, grads_b) = model.batch_loss_and_backward(&seqs, d_loss);
            assert_eq!(
                loss_ref.to_bits(),
                loss_b.to_bits(),
                "batched loss sum diverged (d_model={})",
                model.config.d_model
            );
            let mut mm = 0usize;
            let mut first: Option<usize> = None;
            for (i, (a, g)) in grads_ref.iter().zip(&grads_b).enumerate() {
                if a.to_bits() != g.to_bits() {
                    mm += 1;
                    if first.is_none() {
                        first = Some(i);
                    }
                }
            }
            assert_eq!(
                mm,
                0,
                "batched grads diverged at {mm}/{} elements (first at {:?}, d_model={})",
                grads_ref.len(),
                first,
                model.config.d_model
            );
        }
    }

    /// The M1b class-2 GPU arms' gradient-fold tree vs the OFF arm's
    /// own per-position slab accumulation + the s-ascending harness
    /// fold (dashi #4): `fold_dw_rows` must reproduce the two-level
    /// tree BIT-EXACTLY — per-seq positions-ascending sums from zero,
    /// folded sequences-ascending into the accumulator — because the
    /// GPU arms bypass the slabs (each parameter offset is touched by
    /// exactly one site, so per-element the trees are identical). A
    /// random-row check at an awkward shape (odd t_len, non-power d).
    #[cfg(feature = "cutile")]
    #[test]
    fn fold_dw_rows_matches_per_position_slab_fold() {
        let (t_len, d, seqs) = (3usize, 5usize, 7usize);
        let mut rng = dashi_data::SplitMix64::new(0xF01D);
        let rows: Vec<f32> = (0..seqs * t_len * d)
            .map(|_| (rng.uniform(-3.0, 3.0) as f64) as f32)
            .collect();
        // the OFF arm's tree: per-seq slabs accumulated per position
        // (the `add_into` chain), then folded s-ascending
        let mut slab: Vec<Vec<f32>> = (0..seqs).map(|_| vec![0.0f32; d]).collect();
        for s in 0..seqs {
            for t in 0..t_len {
                for e in 0..d {
                    slab[s][e] += rows[s * t_len * d + t * d + e];
                }
            }
        }
        let mut expected = vec![0.0f32; d];
        for s in 0..seqs {
            for e in 0..d {
                expected[e] += slab[s][e];
            }
        }
        let mut got = vec![0.0f32; d];
        fold_dw_rows(&mut got, 0, &rows, t_len, d, seqs);
        for e in 0..d {
            assert_eq!(
                expected[e].to_bits(),
                got[e].to_bits(),
                "fold diverged at element {e}"
            );
        }
    }
}
