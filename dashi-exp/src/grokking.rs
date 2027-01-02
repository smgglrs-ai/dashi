//! The grokking pilot: modular arithmetic (Power et al. 2022 class).
//!
//! Task: all pairs `(a, b) ∈ [0, p)²`, label `(a + b) mod p`, encoded as
//! the token sequence `[a, b, '=', s]` where `'='` is token id `p` (vocab
//! = `p + 1`). The position of interest is index 2 (`'='`), whose
//! next-token target is `s`.
//!
//! Determinism contract: the train/val split is a pure function of
//! `(a, b, split_seed)`; the batch at step `s` is a pure function of
//! `(s, batch_seed)`; the model init is a pure function of `model_seed`.
//! Two runs with the same config produce bit-identical chronologies —
//! gated by the `det-gate` subcommand and a unit test.
//!
//! The recorded stream is DSHK v2 (the `train_with_capture` machinery):
//! the append-only `chronology.dshl` sidecar (one record per step, the
//! same losses the run reports), dense model-only `step-<n>.dshk` every
//! `checkpoint_every`, sparse resume-grade `resume-<n>.dshk` (AdamW
//! moments as exact bits) every `resume_every`, and the BOM manifest at
//! launch. Resume ([`start_resumed`]/[`run_resumed`]) is bit-identical to
//! an uninterrupted run — the batch schedule is a pure function of the
//! step, so a mid-run resume lands on exactly the same batches — and a
//! resume under a MODIFIED config is the step-N BRANCH primitive
//! ([`crate::branch`]). The pre-v2 minimal `.bin` stream (the recorded
//! grok-long fossil and the fishtank arms) still loads through the
//! inspection harness's magic-dispatching [`crate::inspect::StreamCheckpoint`].
//!
//! The mix function re-declares dashi-data's (private there) SplitMix64
//! finalizer so the split can be a pure integer function of the pair id
//! without growing dashi-data's public surface for one experiment.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use dashi_data::SplitMix64;
use dashi_model::checkpoint::{
    read_range, Checkpoint, CheckpointSchedule, ChronRef, ChronologyError, ChronologyLog,
    LoadedCheckpoint,
};
use dashi_model::chronology::StepRecord;
use dashi_model::lm::Lm;
use dashi_model::tiny::{TinyConfig, TinyModel};
use dashi_model::tinymlm::{TinyMLM, TinyMLMConfig};
use dashi_opt::{AdamW, LrSchedule};
use dashi_train::{dp_step, LocalCombine};

use crate::branch::ParentProvenance;

/// The standard prime (Power et al. 2022).
pub const P: u32 = 97;
pub const SEQ_LEN: usize = 4;
/// The position whose next-token prediction is the answer.
pub const RESPONSE_POS: usize = 2;

const MEMORIZE_TRAIN_ACC: f32 = 0.99;
const MEMORIZE_VAL_ACC_BELOW: f32 = 0.20;
const GROK_VAL_ACC: f32 = 0.90;

/// Which model the experiment drives. The default (`Tiny`) keeps every
/// recorded trajectory's identity byte-for-byte; `TinyMLM` is the
/// MatMul-free architecture round (arXiv:2406.02528 — MLGRU token mixer +
/// ternary FFN, QAT with latent weights + STE); `TinyTernary` is
/// TinyModel with the ternary ±1/0 weight path (dashi #2 rung 1: BitNet
/// b1.58 QAT linears in the SAME grokking transformer — same task,
/// same recipe, one variable: the weight path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Tiny,
    TinyMLM,
    TinyTernary,
}

impl Default for ModelKind {
    fn default() -> Self {
        ModelKind::Tiny
    }
}

impl ModelKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "tiny" => Ok(ModelKind::Tiny),
            "tinymlm" => Ok(ModelKind::TinyMLM),
            "tiny-ternary" => Ok(ModelKind::TinyTernary),
            _ => Err(format!(
                "unknown model {s:?} (expected tiny|tinymlm|tiny-ternary)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Tiny => "tiny",
            ModelKind::TinyMLM => "tinymlm",
            ModelKind::TinyTernary => "tiny-ternary",
        }
    }
}

/// The production offload mode (dashi #4 rung 3.5, behind `cutile`).
/// `Auto` — the production default on GPU hosts: offload the ternary
/// class's batch step AND (the production flip, owner-ruled 2027-01-02
/// "flip to the best option") the tinymlm batched arm — train step
/// AND eval path, one launch per site per layer per step — to the GPU
/// whenever one is present at runtime, falling back to the CPU
/// companion path otherwise (a HOST capability: the fallback is
/// silent and bit-identical). `Off` — `--no-gpu-offload`: force the
/// CPU arm (the det-gate's explicit control). NOT recorded in the
/// manifest's config line: the offload is bit-identical to the CPU
/// path (det-gated ON-vs-OFF across the train step AND the eval
/// path, 8/64 steps + the 200-step anchor + the resume machinery),
/// so it is a host capability, not part of the experiment's
/// numerical identity — recorded trajectories replay byte-identically
/// either way.
#[cfg(feature = "cutile")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OffloadMode {
    Auto,
    Off,
    /// `--gpu-offload` on the run path (the M1b round, dashi #4): the
    /// tinymlm BATCHED arm's EXPLICIT driver — same composition `Auto`
    /// runs since the production flip (the mixer bridge + the input
    /// side + the FFN sites + the head + the batched eval, one launch
    /// per site per layer per step, the det-gate-proven bit-identical
    /// GPU composition), but FAILS CLOSED on any CUDA error instead of
    /// falling back (an explicitly requested ON arm that silently fell
    /// back to the companion path would be a VACUOUS PASS; the run's
    /// closing anti-vacuity assert is the tripwire). The anchor's
    /// ON-arm driver + the det-gate's arm C. For the ternary model it
    /// behaves as `Auto`.
    MlmBatched,
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Which LR schedule the experiment drives. `Constant` (the default)
/// keeps every recorded trajectory's identity byte-for-byte; `Cosine`
/// (the paper §6.4 recipe: linear warmup then cosine decay to `lr_min`)
/// and `Halving` (the §6.4 fallback: `lr0 · 0.5^(step/halve_every)`,
/// floored at `lr_min`) grow the config line only when selected — the
/// model-flag round's trick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedKind {
    Constant,
    Cosine,
    Halving,
}

impl Default for SchedKind {
    fn default() -> Self {
        SchedKind::Constant
    }
}

impl SchedKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "constant" => Ok(SchedKind::Constant),
            "cosine" => Ok(SchedKind::Cosine),
            "halving" => Ok(SchedKind::Halving),
            _ => Err(format!(
                "unknown lr schedule {s:?} (expected constant|cosine|halving)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            SchedKind::Constant => "constant",
            SchedKind::Cosine => "cosine",
            SchedKind::Halving => "halving",
        }
    }
}

/// One experiment's complete identity — every knob that can change a bit
/// of the trajectory, recorded with the run.
#[derive(Debug, Clone)]
pub struct GrokConfig {
    pub model: ModelKind,
    pub p: u32,
    pub train_frac: f64,
    pub split_seed: u64,
    pub batch_seed: u64,
    pub model_seed: u64,
    pub batch: usize,
    pub steps: usize,
    pub eval_every: usize,
    pub checkpoint_every: usize,
    /// Resume-grade checkpoints (with the AdamW moments) every this many
    /// completed steps — the step-N branch/resume points. Default 5000;
    /// recorded in the config line only when non-default (the one_line
    /// trick — recorded CSVs' headers keep matching).
    pub resume_every: usize,
    pub eval_train_pairs: usize,
    pub eval_val_pairs: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub lr: f32,
    pub lr_schedule: SchedKind,
    pub lr_min: f32,
    pub warmup_steps: u64,
    pub halve_every: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// The production offload mode — exists only in `cutile` builds
    /// (see [`OffloadMode`]); the CPU-only build's config is unchanged,
    /// and the mode is never part of the recorded config line.
    #[cfg(feature = "cutile")]
    pub gpu_offload: OffloadMode,
}

impl Default for GrokConfig {
    fn default() -> Self {
        GrokConfig {
            model: ModelKind::Tiny,
            p: P,
            train_frac: 0.4,
            split_seed: 0x5EED_5411,
            batch_seed: 0xBA7C_E5,
            model_seed: 0x900D_5EED,
            batch: 64,
            steps: 30_000,
            eval_every: 250,
            checkpoint_every: 500,
            resume_every: 5_000,
            eval_train_pairs: 2000,
            eval_val_pairs: 3000,
            d_model: 128,
            n_heads: 4,
            n_layers: 2,
            d_ff: 512,
            lr: 1e-3,
            lr_schedule: SchedKind::Constant,
            lr_min: 1e-8,
            warmup_steps: 0,
            halve_every: 1000,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-2,
            #[cfg(feature = "cutile")]
            gpu_offload: OffloadMode::Auto,
        }
    }
}

impl GrokConfig {
    pub fn tiny_config(&self) -> TinyConfig {
        TinyConfig {
            vocab: (self.p + 1) as usize,
            d_model: self.d_model,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            d_ff: self.d_ff,
            max_seq: 8,
            seed: self.model_seed,
            ternary: self.model == ModelKind::TinyTernary,
        }
    }

    /// The TinyMLM shape: single-head (the paper's stated MLGRU form —
    /// `n_heads` is a Tiny-model field, unused here).
    pub fn tinymlm_config(&self) -> TinyMLMConfig {
        TinyMLMConfig {
            vocab: (self.p + 1) as usize,
            d_model: self.d_model,
            n_layers: self.n_layers,
            d_ff: self.d_ff,
            max_seq: 8,
            seed: self.model_seed,
        }
    }

    pub fn build_model(&self) -> Box<dyn Lm> {
        match self.model {
            ModelKind::Tiny => Box::new(TinyModel::new(self.tiny_config())),
            ModelKind::TinyTernary => Box::new(TinyModel::new(self.tiny_config())),
            ModelKind::TinyMLM => Box::new(TinyMLM::new(self.tinymlm_config())),
        }
    }

    /// Rebuild the model from a recorded parameter vector (the
    /// resume/branch path). Errors — never panics — when the vector's
    /// length disagrees with the config's manifest: a branch may change
    /// optimizer hyperparameters freely, but not the model SHAPE (the
    /// param vector is manifest-addressed; a shape change would silently
    /// scramble it).
    pub fn build_model_from(&self, params: Vec<f32>) -> Result<Box<dyn Lm>, String> {
        let want = self.build_model().param_count();
        if params.len() != want {
            return Err(format!(
                "the checkpoint carries {} parameters, this config's model wants {} — a \
                 branch may not change model shape",
                params.len(),
                want
            ));
        }
        match self.model {
            ModelKind::Tiny | ModelKind::TinyTernary => {
                Ok(Box::new(TinyModel::from_params(self.tiny_config(), params)))
            }
            ModelKind::TinyMLM => Ok(Box::new(TinyMLM::from_params(
                self.tinymlm_config(),
                params,
            ))),
        }
    }

    /// The [`dashi_opt::LrSchedule`] this run trains under. `lr` is the
    /// peak; the cosine's horizon is the run's own `steps`.
    pub fn lr_schedule(&self) -> LrSchedule {
        match self.lr_schedule {
            SchedKind::Constant => LrSchedule::Constant(self.lr),
            SchedKind::Cosine => LrSchedule::Cosine {
                lr0: self.lr,
                lr_min: self.lr_min,
                warmup_steps: self.warmup_steps,
                total_steps: self.steps as u64,
            },
            SchedKind::Halving => LrSchedule::Halving {
                lr0: self.lr,
                lr_min: self.lr_min,
                halve_every: self.halve_every,
            },
        }
    }

    pub fn one_line(&self) -> String {
        let mut s = format!(
            "p={} train_frac={} split_seed={:#x} batch_seed={:#x} model_seed={:#x} \
             B={} steps={} eval_every={} ckpt_every={} eval_train={} eval_val={} \
             d_model={} n_heads={} n_layers={} d_ff={} lr={} beta1={} beta2={} \
             eps={} wd={}",
            self.p,
            self.train_frac,
            self.split_seed,
            self.batch_seed,
            self.model_seed,
            self.batch,
            self.steps,
            self.eval_every,
            self.checkpoint_every,
            self.eval_train_pairs,
            self.eval_val_pairs,
            self.d_model,
            self.n_heads,
            self.n_layers,
            self.d_ff,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            self.weight_decay,
        );
        // appended ONLY for non-default models: the default arm's line is
        // byte-identical to the pre-TinyMLM recorded configs, so their
        // replay gates keep passing unchanged.
        if self.model != ModelKind::Tiny {
            s.push_str(&format!(" model={}", self.model.as_str()));
        }
        // appended ONLY for non-default schedules: the default arm's line
        // is byte-identical to the pre-schedule recorded configs (the same
        // trick) — the BOM carries the schedule exactly when it changes
        // the trajectory.
        if self.lr_schedule != SchedKind::Constant {
            s.push_str(&format!(" lr_schedule={}", self.lr_schedule.as_str()));
            s.push_str(&format!(" lr_min={}", self.lr_min));
            match self.lr_schedule {
                SchedKind::Cosine => s.push_str(&format!(" warmup={}", self.warmup_steps)),
                SchedKind::Halving => s.push_str(&format!(" halve_every={}", self.halve_every)),
                SchedKind::Constant => {}
            }
        }
        // appended ONLY for a non-default resume interval (the same trick):
        // the default arm's line stays byte-identical to the recorded
        // configs.
        if self.resume_every != 5000 {
            s.push_str(&format!(" resume_every={}", self.resume_every));
        }
        s
    }
}

/// The sequence `[a, b, '=', s]` with `'='` = token id `p`.
pub fn encode(a: u32, b: u32, p: u32) -> [u32; SEQ_LEN] {
    [a, b, p, (a + b) % p]
}

/// A pair's split membership: a pure function of `(a, b, split_seed)` —
/// the dashi-data doc_rank mixing pattern, thresholded on the top 53 bits.
pub fn pair_is_train(a: u32, b: u32, cfg: &GrokConfig) -> bool {
    let pair = a as u64 * cfg.p as u64 + b as u64;
    let h = mix(pair ^ mix(cfg.split_seed));
    ((h >> 11) as f64) / ((1u64 << 53) as f64) < cfg.train_frac
}

/// The full deterministic dataset: train and val pair lists, both in
/// ascending `(a, b)` order (a-major).
pub struct GrokData {
    pub train_pairs: Vec<(u32, u32)>,
    pub val_pairs: Vec<(u32, u32)>,
    cfg: GrokConfig,
}

impl GrokData {
    pub fn new(cfg: &GrokConfig) -> Self {
        let mut train_pairs = Vec::new();
        let mut val_pairs = Vec::new();
        for a in 0..cfg.p {
            for b in 0..cfg.p {
                if pair_is_train(a, b, cfg) {
                    train_pairs.push((a, b));
                } else {
                    val_pairs.push((a, b));
                }
            }
        }
        assert!(!train_pairs.is_empty() && !val_pairs.is_empty());
        assert_eq!(
            train_pairs.len() + val_pairs.len(),
            (cfg.p * cfg.p) as usize
        );
        GrokData {
            train_pairs,
            val_pairs,
            cfg: cfg.clone(),
        }
    }

    /// The batch at `step`: B train pairs drawn in SplitMix64 order from a
    /// stream seeded by `(batch_seed, step)` — a pure function of the step
    /// index, in a fixed (draw) order. Sampling is with replacement; the
    /// draw order IS the accumulation order spec. The stream does not
    /// depend on B, so the first min(B, B') draws are shared across batch
    /// sizes — a B=512 batch starts with the B=64 batch's 64 pairs.
    pub fn train_batch(&self, step: usize) -> Vec<(u32, u32)> {
        let mut rng = SplitMix64::new(self.cfg.batch_seed ^ mix(step as u64));
        let n = self.train_pairs.len() as u64;
        (0..self.cfg.batch)
            .map(|_| {
                let i = (rng.next_u64() % n) as usize;
                self.train_pairs[i]
            })
            .collect()
    }
}

/// Deterministic even subsample: the first `n` elements of a stride walk.
pub fn subsample(pairs: &[(u32, u32)], n: usize) -> Vec<(u32, u32)> {
    if n >= pairs.len() {
        return pairs.to_vec();
    }
    let stride = pairs.len() / n;
    pairs.iter().step_by(stride).take(n).copied().collect()
}

/// One evaluation point of the chronology. Accuracies and losses are at
/// the response position (index 2) only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalRecord {
    pub step: usize,
    pub train_loss: f32,
    pub train_acc: f32,
    pub val_loss: f32,
    pub val_acc: f32,
}

impl EvalRecord {
    pub fn csv_line(&self) -> String {
        format!(
            "{},{:.6},{:.6},{:.6},{:.6}",
            self.step, self.train_loss, self.train_acc, self.val_loss, self.val_acc
        )
    }
}

pub fn csv_header() -> &'static str {
    "step,train_loss,train_acc,val_loss,val_acc"
}

/// Host+toolchain provenance for the chronology header: machine name+arch,
/// glibc build, rustc build. The fingerprint canary (a fixed libm+kernel
/// battery) does not exist yet, so the raw facts are the record —
/// bit-replay is per host class and the class must be identifiable from
/// the artifact alone.
pub fn host_provenance() -> String {
    let first_line = |cmd: &str, args: &[&str]| {
        std::process::Command::new(cmd)
            .args(args)
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
            .unwrap_or_else(|| "unknown".to_string())
    };
    format!(
        "host: {} | glibc: {} | rustc: {}",
        first_line("uname", &["-n", "-m"]),
        first_line("ldd", &["--version"]),
        first_line("rustc", &["--version"])
    )
}

/// The response-row CE + argmax fold — ONE definition shared by the
/// per-seq and the batched eval paths (the op order IS the recorded
/// identity: max, ascending-index exp sum, `m + ln(sum) - logit`;
/// argmax keeps the LOWEST index on ties). The two transcendentals
/// are the identity seam (dashi #4, the identity swap round): under
/// `cutile` the bitexact constructions (exp = the shared fixed-order
/// polynomial, ln = the Chebyshev-seed Newton-log) — the fold's own
/// form otherwise VERBATIM (it is NOT softmax_ce_forward's form, and
/// stays its own definition); feature-off keeps libm.
fn eval_row_fold(row: &[f32], target: usize) -> (f32, bool) {
    let m = row.iter().fold(f32::NEG_INFINITY, |acc, &x| acc.max(x));
    let mut sum = 0.0f32;
    for &x in row {
        #[cfg(feature = "cutile")]
        {
            sum += dashi_kernels::cutile_ternary::bitexact_exp(x - m);
        }
        #[cfg(not(feature = "cutile"))]
        {
            sum += (x - m).exp();
        }
    }
    #[cfg(feature = "cutile")]
    let ln_s = dashi_kernels::cutile_rung4::bitexact_ln(sum);
    #[cfg(not(feature = "cutile"))]
    let ln_s = sum.ln();
    let loss = (m + ln_s) - row[target];
    let mut best = 0usize;
    let mut best_v = row[0];
    for (i, &x) in row.iter().enumerate().skip(1) {
        if x > best_v {
            best = i;
            best_v = x;
        }
    }
    (loss, best == target)
}

/// Mean response-position cross-entropy and argmax accuracy over `pairs`.
/// Fixed op order: max, ascending-index exp sum, `m + ln(sum) - logit`;
/// argmax keeps the LOWEST index on ties.
pub fn eval_subset(model: &dyn Lm, pairs: &[(u32, u32)], p: u32) -> (f32, f32) {
    let v = (p + 1) as usize;
    let mut total_loss = 0.0f32;
    let mut correct = 0usize;
    for &(a, b) in pairs {
        let tokens = encode(a, b, p);
        let logits = model.forward(&tokens);
        let row = &logits[RESPONSE_POS * v..(RESPONSE_POS + 1) * v];
        let target = tokens[RESPONSE_POS + 1] as usize;
        let (loss, hit) = eval_row_fold(row, target);
        total_loss += loss;
        if hit {
            correct += 1;
        }
    }
    (
        total_loss / pairs.len() as f32,
        correct as f32 / pairs.len() as f32,
    )
}

/// The batched eval (dashi #4, the eval-path round — the M1c
/// decomposition's next lever: ~96% of the det-gate's ms/step is
/// amortized per-seq eval, 5000 probes x ~3.3 ms each): the M1b
/// batched-step pattern applied to the eval forward — the probe pairs
/// through [`TinyMLM::batch_logits`] in `seqs`-sized chunks (the
/// init-validated batch — the phase dispatchers' own liveness width),
/// a partial tail chunk PADDED to the full width (bit-invisible by
/// construction: every batched kernel is per-(seq|row) programs with
/// no cross-seq reductions — MG6's own argument — so the pad rows'
/// logits are computed and discarded while the real rows' values are
/// identical at any batch width). The CE fold + argmax run on host
/// per pair VERBATIM (the per-seq path's own op order, pairs
/// ascending — the softmax-CE site's libm seam stays CPU in BOTH
/// arms). Anti-vacuity: the per-call launch delta is asserted — a
/// chunk that silently fell back to the per-seq companion loops is a
/// RED, not a slow pass.
#[cfg(feature = "cutile")]
pub fn eval_subset_batched(
    model: &dashi_model::tinymlm::TinyMLM,
    pairs: &[(u32, u32)],
    p: u32,
) -> (f32, f32) {
    let batch = dashi_model::tinymlm_gpu::seqs();
    assert!(batch > 0, "the batched eval needs the mixer GPU state live");
    let v = (p + 1) as usize;
    let layers = model.config().n_layers;
    let n_chunks = pairs.len().div_ceil(batch);
    let (i0, m0, f0, h0) = (
        dashi_model::tinymlm_gpu::input_launches(),
        dashi_model::tinymlm_gpu::batched_launches(),
        dashi_model::tinymlm_gpu::ffn_launches(),
        dashi_model::tinymlm_gpu::head_launches(),
    );
    let mut total_loss = 0.0f32;
    let mut correct = 0usize;
    for chunk in pairs.chunks(batch) {
        let mut seqs: Vec<Vec<u32>> = chunk
            .iter()
            .map(|&(a, b)| encode(a, b, p).to_vec())
            .collect();
        while seqs.len() < batch {
            seqs.push(seqs[0].clone());
        }
        let logits = model.batch_logits(&seqs);
        for (s, &(a, b)) in chunk.iter().enumerate() {
            let tokens = encode(a, b, p);
            let base = s * SEQ_LEN * v;
            let row = &logits[base + RESPONSE_POS * v..base + (RESPONSE_POS + 1) * v];
            let (loss, hit) = eval_row_fold(row, tokens[RESPONSE_POS + 1] as usize);
            total_loss += loss;
            if hit {
                correct += 1;
            }
        }
    }
    // anti-vacuity: 18 batched launches per layer per chunk (9 input
    // + 1 mixer + 8 ffn: pre-glu 5 + glu 1 + post-glu 2) + 2 head —
    // a silent fallback is a red
    let (di, dm, df, dh) = (
        dashi_model::tinymlm_gpu::input_launches() - i0,
        dashi_model::tinymlm_gpu::batched_launches() - m0,
        dashi_model::tinymlm_gpu::ffn_launches() - f0,
        dashi_model::tinymlm_gpu::head_launches() - h0,
    );
    let (ei, em, ef, eh) = (
        n_chunks * layers * 9,
        n_chunks * layers,
        n_chunks * layers * 8,
        n_chunks * 2,
    );
    assert!(
        di == ei && dm == em && df == ef && dh == eh,
        "anti-vacuity: the batched eval fell back — input {di} != {ei} or mixer {dm} != {em} \
         or ffn {df} != {ef} or head {dh} != {eh} (chunks x layers x sites)"
    );
    (
        total_loss / pairs.len() as f32,
        correct as f32 / pairs.len() as f32,
    )
}

/// The eval dispatch (dashi #4, the eval-path round): the batched arm
/// evaluates BOTH subsets through the batched twin; every other arm
/// keeps the per-seq path verbatim.
#[cfg(feature = "cutile")]
fn eval_subsets(
    model: &dyn Lm,
    train_sample: &[(u32, u32)],
    val_sample: &[(u32, u32)],
    p: u32,
    mlm_batched: bool,
) -> ((f32, f32), (f32, f32)) {
    if mlm_batched {
        let mlm = model
            .as_any()
            .downcast_ref::<dashi_model::tinymlm::TinyMLM>()
            .expect("--gpu-offload constructs the batched arm only for tinymlm");
        (
            eval_subset_batched(mlm, train_sample, p),
            eval_subset_batched(mlm, val_sample, p),
        )
    } else {
        (
            eval_subset(model, train_sample, p),
            eval_subset(model, val_sample, p),
        )
    }
}

/// The grokking signature analysis: memorization = first eval step with
/// train acc ≥ 99%; generalization = first eval step with val acc ≥ 90%.
/// The canonical signature is memorization occurring while val acc < 20%,
/// followed by generalization.
#[derive(Debug, Clone, Default)]
pub struct GrokVerdict {
    pub memorization_step: Option<usize>,
    pub val_acc_at_memorization: Option<f32>,
    pub generalization_step: Option<usize>,
    pub signature_observed: bool,
}

pub fn analyze(records: &[EvalRecord]) -> GrokVerdict {
    let mut verdict = GrokVerdict::default();
    let mem = records.iter().find(|r| r.train_acc >= MEMORIZE_TRAIN_ACC);
    if let Some(m) = mem {
        verdict.memorization_step = Some(m.step);
        verdict.val_acc_at_memorization = Some(m.val_acc);
        if m.val_acc < MEMORIZE_VAL_ACC_BELOW {
            if let Some(g) = records
                .iter()
                .skip_while(|r| r.step < m.step)
                .find(|r| r.val_acc >= GROK_VAL_ACC)
            {
                verdict.generalization_step = Some(g.step);
                verdict.signature_observed = true;
            }
        } else if let Some(g) = records.iter().find(|r| r.val_acc >= GROK_VAL_ACC) {
            verdict.generalization_step = Some(g.step);
        }
    } else if let Some(g) = records.iter().find(|r| r.val_acc >= GROK_VAL_ACC) {
        verdict.generalization_step = Some(g.step);
    }
    verdict
}

pub struct RunResult {
    pub records: Vec<EvalRecord>,
    /// Mean batch loss measured before each update (the training-loss
    /// chronology, distinct from the eval-subset losses).
    pub step_losses: Vec<f32>,
    pub verdict: GrokVerdict,
}

/// The training loop: mini-batch gradient accumulation (fixed draw order,
/// element-ascending adds, `d_loss = 1/B` per pair) into ONE `dp_step`
/// per step. Evaluation every `eval_every` steps on fixed deterministic
/// subsamples; the v2 store (sidecar record + dense/resume checkpoints)
/// is written per schedule when a sink is attached. `out = None` is the
/// silent mode used by the determinism gate.
/// The production offload wiring (dashi #4 rung 3.5 — the owner's flip,
/// 2026-12-29: "We need to wire dashi's GPU. It is important to have GPU
/// to be able to scale."): with `cutile` built in, a ternary-model run
/// offloads its batch step to the GPU whenever one is present at
/// runtime. Detection IS construction — `GpuOffload::new` touches the
/// CUDA device and fails closed on any error, returning `None` and the
/// CPU path verbatim (the offload is bit-identical to the CPU form,
/// det-gated ON-vs-OFF at smoke and the arm shape, so the fallback
/// changes no recorded bit). `--no-gpu-offload` forces the CPU arm.
/// Non-ternary models have nothing to offload — silent `None`.
#[cfg(feature = "cutile")]
fn build_offload(
    cfg: &GrokConfig,
    model: &dyn Lm,
) -> Option<dashi_model::tiny::gpu_offload::GpuOffload> {
    if cfg.gpu_offload == OffloadMode::Off || cfg.model != ModelKind::TinyTernary {
        return None;
    }
    let tiny = model.as_any().downcast_ref::<TinyModel>()?;
    match dashi_model::tiny::gpu_offload::GpuOffload::new(tiny, cfg.batch) {
        Ok(o) => {
            println!(
                "run: gpu offload ACTIVE (dashi #4 production wiring: the ternary class on the GPU, bit-identical to CPU)"
            );
            Some(o)
        }
        Err(e) => {
            println!("run: gpu offload UNAVAILABLE ({e}) — CPU path (bit-identical)");
            None
        }
    }
}

/// The M1b batched arm's constructor (dashi #4, behind `cutile`): the
/// tinymlm batched arm runs whenever a GPU is present at runtime —
/// `Auto` (the production default since the owner's 2027-01-02 "flip
/// to the best option" ruling; the four rounds' bit-identity evidence:
/// the train step AND the eval path, 8/64 steps + the 200-step anchor
/// + the resume machinery) and the explicit `--gpu-offload` driver
/// alike. `--no-gpu-offload` keeps the CPU companion arm. The two
/// drivers differ ONLY in the CUDA-failure semantics: the explicit
/// arm FAILS CLOSED (an explicitly requested ON arm that silently
/// fell back to the companion path is a VACUOUS PASS, and the run's
/// closing anti-vacuity assert is the tripwire); `Auto` falls back to
/// the CPU companion path silently — a host capability, never
/// experiment identity. The arm is bit-identical to the companion
/// path, so the recorded trajectory is the companion's own — the
/// anchors ride either driver.
#[cfg(feature = "cutile")]
fn mlm_batched_arm(cfg: &GrokConfig) -> bool {
    if cfg.gpu_offload == OffloadMode::Off || cfg.model != ModelKind::TinyMLM {
        return false;
    }
    let explicit = cfg.gpu_offload == OffloadMode::MlmBatched;
    match dashi_model::tinymlm_gpu::init(
        SEQ_LEN,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_layers,
        cfg.batch,
        (cfg.p + 1) as usize,
    ) {
        Ok(()) => {
            let driver = if explicit {
                "--gpu-offload"
            } else {
                "Auto — the production default (the 2027-01-02 owner flip)"
            };
            println!(
                "run: tinymlm batched GPU arm ACTIVE via {driver} (dashi #4: one launch per \
                 site per layer per step, train step AND eval path — the mixer bridge + the \
                 input side + the FFN sites + the head + the batched eval, bit-identical to \
                 CPU)"
            );
            true
        }
        Err(e) if explicit => {
            println!(
                "run: tinymlm batched GPU arm UNAVAILABLE ({e}) — FAIL CLOSED (the \
                 --gpu-offload arm must not silently fall back; use --no-gpu-offload for the \
                 companion arm)"
            );
            std::process::exit(1);
        }
        Err(e) => {
            println!(
                "run: tinymlm batched GPU arm UNAVAILABLE ({e}) — CPU companion path (the \
                 Auto default's host-capability fallback, bit-identical)"
            );
            false
        }
    }
}

pub fn run(cfg: &GrokConfig, out: &mut Option<RunOutput>) -> RunResult {
    let data = GrokData::new(cfg);
    assert!(
        data.train_pairs.len() >= cfg.batch,
        "train split {} smaller than batch {}",
        data.train_pairs.len(),
        cfg.batch
    );
    let model = cfg.build_model();
    let n_params = model.param_count();
    let mut opt = AdamW::with_schedule(
        n_params,
        cfg.lr_schedule(),
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.weight_decay,
    );
    #[cfg(feature = "cutile")]
    let mut offload = build_offload(cfg, model.as_ref());
    #[cfg(feature = "cutile")]
    let mlm_batched = mlm_batched_arm(cfg);
    #[cfg(feature = "cutile")]
    let result = run_loop(
        cfg,
        &data,
        0,
        model,
        &mut opt,
        out,
        offload.as_mut(),
        mlm_batched,
    );
    #[cfg(not(feature = "cutile"))]
    let result = run_loop(cfg, &data, 0, model, &mut opt, out);
    result
}

/// A loaded resume point: the model rebuilt from a `resume-<n>.dshk`
/// checkpoint's parameters and the optimizer rebuilt from its moments —
/// everything a continuation segment needs, nothing it doesn't.
pub struct SegmentStart {
    pub step: u64,
    pub model: Box<dyn Lm>,
    pub opt: AdamW,
}

/// Load a resume-grade checkpoint and rebuild `(model, optimizer)` under
/// `cfg`. Errors — never panics — on non-v2 files, model-only files, a
/// config whose model shape disagrees with the recorded parameters, and a
/// target `steps` that does not move past the resume point.
///
/// The segment's TRAINING hyperparameters come from `cfg` — that IS the
/// branch semantics: a pure resume passes the parent's config (every
/// recorded bit), a branch passes the delta-applied config.
pub fn start_resumed(cfg: &GrokConfig, resume_path: &Path) -> Result<SegmentStart, String> {
    let bytes =
        fs::read(resume_path).map_err(|e| format!("read {}: {e}", resume_path.display()))?;
    let ck = match Checkpoint::from_bytes(&bytes)
        .map_err(|e| format!("parse {}: {e}", resume_path.display()))?
    {
        LoadedCheckpoint::V2(ck) => ck,
        LoadedCheckpoint::V1(_) => {
            return Err(format!(
                "{} is a v1 checkpoint — resume needs a v2 resume-<n>.dshk with the moments",
                resume_path.display()
            ))
        }
    };
    let opt_state = ck.opt.ok_or_else(|| {
        format!(
            "{} is model-only — resume needs a resume-<n>.dshk with the AdamW moments",
            resume_path.display()
        )
    })?;
    if cfg.steps as u64 <= ck.step {
        return Err(format!(
            "config steps {} must exceed the resume step {} — a segment continues, it \
             cannot stand still",
            cfg.steps, ck.step
        ));
    }
    let model = cfg.build_model_from(ck.params)?;
    let opt = AdamW::from_state_with_schedule(
        opt_state,
        cfg.lr_schedule(),
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.weight_decay,
    );
    Ok(SegmentStart {
        step: ck.step,
        model,
        opt,
    })
}

/// Continue a run from a loaded resume point to `cfg.steps` — the same
/// per-step semantics as [`run`] (the batch at step `s` is a pure function
/// of `(s, batch_seed)`, so the resumed segment lands on exactly the
/// batches the uninterrupted run trained on; resume is BIT-IDENTICAL when
/// the config matches the parent, gated). The segment appends to the
/// run's own sidecar, which `RunOutput::create_segment` seeded with the
/// parent's records.
pub fn run_resumed(
    cfg: &GrokConfig,
    start: SegmentStart,
    out: &mut Option<RunOutput>,
) -> RunResult {
    let data = GrokData::new(cfg);
    assert!(
        data.train_pairs.len() >= cfg.batch,
        "train split {} smaller than batch {}",
        data.train_pairs.len(),
        cfg.batch
    );
    let mut opt = start.opt;
    #[cfg(feature = "cutile")]
    let mut offload = build_offload(cfg, start.model.as_ref());
    #[cfg(feature = "cutile")]
    let mlm_batched = mlm_batched_arm(cfg);
    #[cfg(feature = "cutile")]
    let result = run_loop(
        cfg,
        &data,
        start.step,
        start.model,
        &mut opt,
        out,
        offload.as_mut(),
        mlm_batched,
    );
    #[cfg(not(feature = "cutile"))]
    let result = run_loop(cfg, &data, start.step, start.model, &mut opt, out);
    result
}

/// The production per-sequence CPU batch step, VERBATIM (the op order
/// every recorded trajectory encodes): each sequence's
/// `loss_and_backward` at `d_loss`, gradients accumulated
/// parameter-ascending into `grad_acc`, losses summed
/// sequence-ascending. One definition shared by both cfg worlds so the
/// feature-on CPU arm IS the feature-off arm — the same code, not a
/// copy of it.
fn train_batch_cpu(
    model: &dyn Lm,
    batch: &[(u32, u32)],
    p: u32,
    d_loss: f32,
    grad_acc: &mut [f32],
) -> f32 {
    let mut acc = 0.0f32;
    for &(a, b) in batch {
        let tokens = encode(a, b, p);
        let (loss, grads) = model.loss_and_backward(&tokens, d_loss);
        acc += loss;
        for (g_acc, g) in grad_acc.iter_mut().zip(&grads) {
            *g_acc += *g;
        }
    }
    acc
}

/// The shared per-step body of [`run`] and [`run_resumed`]: eval → train →
/// record. For a fresh run (`start_step == 0`) the eval schedule is
/// exactly the historical one (eval at step 0 and every `eval_every`,
/// plus the final step). A resumed segment does NOT re-evaluate the
/// resume step — the parent's chronology already recorded it — so the
/// segment's eval records are exactly the uninterrupted run's records for
/// steps in `(start_step, steps]`.
fn run_loop(
    cfg: &GrokConfig,
    data: &GrokData,
    start_step: u64,
    mut model: Box<dyn Lm>,
    opt: &mut AdamW,
    out: &mut Option<RunOutput>,
    #[cfg(feature = "cutile")] mut offload: Option<&mut dashi_model::tiny::gpu_offload::GpuOffload>,
    #[cfg(feature = "cutile")] mlm_batched: bool,
) -> RunResult {
    let n_params = model.param_count();
    let mut combine = LocalCombine;
    let mut grad_acc = vec![0.0f32; n_params];
    let train_sample = subsample(&data.train_pairs, cfg.eval_train_pairs);
    let val_sample = subsample(&data.val_pairs, cfg.eval_val_pairs);

    let mut records = Vec::new();
    let mut step_losses = Vec::with_capacity(cfg.steps - start_step as usize);
    for step in start_step..=cfg.steps as u64 {
        let segment_start = step == start_step && start_step > 0;
        if !segment_start && (step as usize % cfg.eval_every == 0 || step as usize == cfg.steps) {
            #[cfg(feature = "cutile")]
            let ((tl, ta), (vl, va)) =
                eval_subsets(&*model, &train_sample, &val_sample, cfg.p, mlm_batched);
            #[cfg(not(feature = "cutile"))]
            let ((tl, ta), (vl, va)) = (
                eval_subset(&*model, &train_sample, cfg.p),
                eval_subset(&*model, &val_sample, cfg.p),
            );
            let rec = EvalRecord {
                step: step as usize,
                train_loss: tl,
                train_acc: ta,
                val_loss: vl,
                val_acc: va,
            };
            if let Some(o) = out.as_mut() {
                o.eval(&rec);
            }
            records.push(rec);
        }
        if step as usize == cfg.steps {
            break;
        }
        let batch = data.train_batch(step as usize);
        let d_loss = 1.0 / cfg.batch as f32;
        #[cfg(feature = "cutile")]
        let batch_loss_sum = match offload.as_deref_mut() {
            Some(off) => {
                let seqs: Vec<Vec<u32>> = batch
                    .iter()
                    .map(|&(a, b)| encode(a, b, cfg.p).to_vec())
                    .collect();
                let tiny = model
                    .as_ref()
                    .as_any()
                    .downcast_ref::<TinyModel>()
                    .expect("build_offload constructs the offload only for tiny-ternary");
                let (loss_sum, grads) = off.batch_step(tiny, &seqs, d_loss);
                grad_acc.copy_from_slice(&grads);
                loss_sum
            }
            None if mlm_batched => {
                // the M1b batched arm (dashi #4): ONE mixer launch per
                // layer per step + the input side offloaded — the
                // det-gate-proven bit-identical composition (the
                // class-1 protocol extended to class 2)
                let seqs: Vec<Vec<u32>> = batch
                    .iter()
                    .map(|&(a, b)| encode(a, b, cfg.p).to_vec())
                    .collect();
                let mlm = model
                    .as_ref()
                    .as_any()
                    .downcast_ref::<TinyMLM>()
                    .expect("--gpu-offload constructs the batched arm only for tinymlm");
                let (loss_sum, grads) = dashi_model::tinymlm_gpu::batch_step(mlm, &seqs, d_loss);
                grad_acc.copy_from_slice(&grads);
                loss_sum
            }
            None => train_batch_cpu(model.as_ref(), &batch, cfg.p, d_loss, &mut grad_acc),
        };
        #[cfg(not(feature = "cutile"))]
        let batch_loss_sum = train_batch_cpu(model.as_ref(), &batch, cfg.p, d_loss, &mut grad_acc);
        {
            let mut params = model.params_data_mut();
            dp_step(&mut params, &mut grad_acc, &mut combine, opt).expect("dp_step failed");
        }
        for g in grad_acc.iter_mut() {
            *g = 0.0;
        }
        let mean_loss = batch_loss_sum / cfg.batch as f32;
        step_losses.push(mean_loss);
        if let Some(o) = out.as_mut() {
            o.record_step(StepRecord {
                step,
                batch_index: step,
                loss: mean_loss,
                per_position: Vec::new(),
            });
            o.checkpoint(step + 1, model.params_data(), opt);
        }
    }
    // anti-vacuity (dashi #4 M1b): the explicitly requested batched
    // arm must have ACTUALLY run — exactly one input-side launch set
    // (22 per layer per step: 9 fwd + 13 bwd) plus one mixer launch
    // pair per layer per step. A green run whose ON arm silently fell
    // back to the per-seq loops is a VACUOUS PASS = a red run; the
    // counters make it detectable. The batched eval adds its own term
    // — 18 launches per layer per chunk (9 input + 1 mixer + 8 ffn:
    // pre-glu 5 + glu 1 + post-glu 2) + 2 head, chunks = the per-record
    // count over BOTH subsets at the init-validated batch width (the
    // eval twin asserts its own per-call delta; this is the whole-run
    // reconciliation). Prints the measured windows for
    // the receipts.
    #[cfg(feature = "cutile")]
    if mlm_batched {
        let steps_run = cfg.steps - start_step as usize;
        let chunks_per_record = cfg
            .eval_train_pairs
            .div_ceil(cfg.batch)
            .saturating_add(cfg.eval_val_pairs.div_ceil(cfg.batch));
        let eval_chunks = records.len() * chunks_per_record;
        let exp_input = steps_run * cfg.n_layers * 22 + eval_chunks * cfg.n_layers * 9;
        let exp_ffn = steps_run * cfg.n_layers * 19 + eval_chunks * cfg.n_layers * 8;
        let exp_mixer = steps_run * cfg.n_layers * 2 + eval_chunks * cfg.n_layers;
        let exp_head = steps_run * 8 + eval_chunks * 2;
        let got_input = dashi_model::tinymlm_gpu::input_launches();
        let got_ffn = dashi_model::tinymlm_gpu::ffn_launches();
        let got_mixer = dashi_model::tinymlm_gpu::batched_launches();
        let got_head = dashi_model::tinymlm_gpu::head_launches();
        assert!(
            got_input == exp_input
                && got_ffn == exp_ffn
                && got_mixer == exp_mixer
                && got_head == exp_head,
            "anti-vacuity: input-side {got_input} != {exp_input} or ffn {got_ffn} != \
             {exp_ffn} or mixer {got_mixer} != {exp_mixer} or head {got_head} != {exp_head} \
             (steps x layers x sites + records x chunks x sites) — the ON arm fell back"
        );
        println!(
            "run: tinymlm batched arm anti-vacuity OK — {got_input} input-side + {got_ffn} \
             ffn + {got_mixer} mixer + {got_head} head launches ({steps_run} steps + \
             {} eval records x {chunks_per_record} chunks); input window {:.3} \
             ms/step, ffn window {:.3} ms/step, mixer window {:.3} ms/step, head window \
             {:.3} ms/step",
            records.len(),
            dashi_model::tinymlm_gpu::input_window_secs() * 1e3 / steps_run.max(1) as f64,
            dashi_model::tinymlm_gpu::ffn_window_secs() * 1e3 / steps_run.max(1) as f64,
            dashi_model::tinymlm_gpu::batched_window_secs() * 1e3 / steps_run.max(1) as f64,
            dashi_model::tinymlm_gpu::head_window_secs() * 1e3 / steps_run.max(1) as f64,
        );
    }
    let verdict = analyze(&records);
    RunResult {
        records,
        step_losses,
        verdict,
    }
}

/// The rung-3 offload det-gate driver (dashi #4, behind the `cutile`
/// feature): [`run_loop`]'s scaffolding verbatim (eval schedule, batch
/// draw, `dp_step`, the mean-loss form) with the batch's ternary class
/// switchable — `None` runs the production per-sequence
/// `loss_and_backward` loop VERBATIM; `Some(offload)` runs the GPU
/// offload's `batch_step`. Returns the run result PLUS the final
/// parameter vector and optimizer state — the bit-compare targets the
/// gate needs (run_loop itself drops the model).
#[cfg(feature = "cutile")]
fn detgate_loop(
    cfg: &GrokConfig,
    data: &GrokData,
    model: &mut TinyModel,
    opt: &mut AdamW,
    mut offload: Option<&mut dashi_model::tiny::gpu_offload::GpuOffload>,
) -> (RunResult, Vec<f32>, dashi_opt::AdamWState) {
    use dashi_model::lm::Lm;
    let n_params = model.param_count();
    let mut combine = LocalCombine;
    let mut grad_acc = vec![0.0f32; n_params];
    let train_sample = subsample(&data.train_pairs, cfg.eval_train_pairs);
    let val_sample = subsample(&data.val_pairs, cfg.eval_val_pairs);

    let mut records = Vec::new();
    let mut step_losses = Vec::with_capacity(cfg.steps);
    for step in 0..=cfg.steps as u64 {
        if step as usize % cfg.eval_every == 0 || step as usize == cfg.steps {
            let (tl, ta) = eval_subset(&*model, &train_sample, cfg.p);
            let (vl, va) = eval_subset(&*model, &val_sample, cfg.p);
            records.push(EvalRecord {
                step: step as usize,
                train_loss: tl,
                train_acc: ta,
                val_loss: vl,
                val_acc: va,
            });
        }
        if step as usize == cfg.steps {
            break;
        }
        let batch = data.train_batch(step as usize);
        let d_loss = 1.0 / cfg.batch as f32;
        let batch_loss_sum = match offload.as_deref_mut() {
            None => {
                // the production per-sequence form, verbatim
                let mut acc = 0.0f32;
                for &(a, b) in &batch {
                    let tokens = encode(a, b, cfg.p);
                    let (loss, grads) = model.loss_and_backward(&tokens, d_loss);
                    acc += loss;
                    for (g_acc, g) in grad_acc.iter_mut().zip(&grads) {
                        *g_acc += *g;
                    }
                }
                acc
            }
            Some(off) => {
                let seqs: Vec<Vec<u32>> = batch
                    .iter()
                    .map(|&(a, b)| encode(a, b, cfg.p).to_vec())
                    .collect();
                let (loss_sum, grads) = off.batch_step(model, &seqs, d_loss);
                grad_acc.copy_from_slice(&grads);
                loss_sum
            }
        };
        {
            let mut params = model.params_data_mut();
            dp_step(&mut params, &mut grad_acc, &mut combine, opt).expect("dp_step failed");
        }
        for g in grad_acc.iter_mut() {
            *g = 0.0;
        }
        step_losses.push(batch_loss_sum / cfg.batch as f32);
    }
    let verdict = analyze(&records);
    let params = model.params_data().to_vec();
    let opt_state = opt.state();
    (
        RunResult {
            records,
            step_losses,
            verdict,
        },
        params,
        opt_state,
    )
}

/// The rung-3 det-gate (dashi #4): the offload switch's EXIT CRITERION —
/// a training sequence with the GPU offload ON must produce bit-identical
/// state (per-step losses, eval records, final weights, optimizer
/// moments, checksums) vs the production CPU path at the same
/// seed/config. Three arms, fail closed:
///
/// - **A** — the production `run` entry (the reference path);
/// - **B** — the detgate driver in CPU mode: must equal A bit-for-bit
///   (proves the driver IS the production path);
/// - **C** — the driver with the offload ON: must equal B bit-for-bit
///   (the switch under test).
///
/// Prints the per-arm timing (the change-acceptance ruling) and the
/// parameter checksums; returns the overall verdict.
#[cfg(feature = "cutile")]
pub fn det_gate_gpu(cfg: &GrokConfig) -> bool {
    match cfg.model {
        ModelKind::TinyTernary => det_gate_gpu_ternary(cfg),
        ModelKind::TinyMLM => det_gate_gpu_mlm(cfg),
        _ => {
            println!(
                "det-gate --gpu-offload requires --model tiny-ternary or --model tinymlm (the offload classes)"
            );
            false
        }
    }
}

/// The rung-3 det-gate, the ternary arm (dashi #4): the original
/// three-arm ON≡OFF gate, unchanged — see [`det_gate_gpu`] for the
/// dispatch.
#[cfg(feature = "cutile")]
fn det_gate_gpu_ternary(cfg: &GrokConfig) -> bool {
    use dashi_data::fingerprint::fnv1a64;
    use dashi_model::tiny::gpu_offload::GpuOffload;
    use std::time::Instant;

    let data = GrokData::new(cfg);
    assert!(
        data.train_pairs.len() >= cfg.batch,
        "train split {} smaller than batch {}",
        data.train_pairs.len(),
        cfg.batch
    );

    let checksum = |params: &[f32]| -> u64 {
        let mut bytes = Vec::with_capacity(params.len() * 4);
        for p in params {
            bytes.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        fnv1a64(&bytes)
    };

    // arm A: the production entry
    let a = run(cfg, &mut None);

    // arm B: the driver, CPU mode
    let mut model_b = TinyModel::new(cfg.tiny_config());
    let mut opt_b = AdamW::with_schedule(
        model_b.param_count(),
        cfg.lr_schedule(),
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.weight_decay,
    );
    let t0 = Instant::now();
    let (b, params_b, opt_state_b) = detgate_loop(cfg, &data, &mut model_b, &mut opt_b, None);
    let cpu_secs = t0.elapsed().as_secs_f64();

    // arm C: the driver, GPU offload ON
    let mut model_c = TinyModel::new(cfg.tiny_config());
    let mut opt_c = AdamW::with_schedule(
        model_c.param_count(),
        cfg.lr_schedule(),
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.weight_decay,
    );
    let mut offload = GpuOffload::new(&model_c, cfg.batch).expect("gpu offload init");
    // one warmup batch_step on a throwaway model: pays the cutile JIT
    // (one compile per distinct (K, W, SEQ) instantiation) BEFORE the
    // timed arm — the reported ms/step is the steady state, not
    // amortized compile time
    {
        let warm = TinyModel::new(cfg.tiny_config());
        let first = data.train_batch(0);
        let seqs: Vec<Vec<u32>> = first
            .iter()
            .map(|&(a, b)| encode(a, b, cfg.p).to_vec())
            .collect();
        let _ = offload.batch_step(&warm, &seqs, 1.0 / cfg.batch as f32);
    }
    let t0 = Instant::now();
    let (c, params_c, opt_state_c) =
        detgate_loop(cfg, &data, &mut model_c, &mut opt_c, Some(&mut offload));
    let gpu_secs = t0.elapsed().as_secs_f64();

    let mut ok = true;
    // B == A: the driver is the production path (losses + records)
    if b.step_losses.len() != a.step_losses.len() || b.records.len() != a.records.len() {
        ok = false;
        println!("det-gate-gpu: driver-vs-production length mismatch");
    }
    for (i, (x, y)) in b.step_losses.iter().zip(&a.step_losses).enumerate() {
        if x.to_bits() != y.to_bits() {
            println!("det-gate-gpu: driver-vs-production step loss {i} diverged: {x} vs {y}");
            ok = false;
            break;
        }
    }
    for (x, y) in b.records.iter().zip(&a.records) {
        let same = x.step == y.step
            && x.train_loss.to_bits() == y.train_loss.to_bits()
            && x.train_acc.to_bits() == y.train_acc.to_bits()
            && x.val_loss.to_bits() == y.val_loss.to_bits()
            && x.val_acc.to_bits() == y.val_acc.to_bits();
        if !same {
            println!(
                "det-gate-gpu: driver-vs-production eval record diverged at step {}",
                x.step
            );
            ok = false;
            break;
        }
    }

    // C == B: the offload switch (losses + records + weights + opt state)
    if c.step_losses.len() != b.step_losses.len() {
        ok = false;
        println!("det-gate-gpu: offload-vs-cpu length mismatch");
    }
    let mut first_loss_div = None;
    for (i, (x, y)) in c.step_losses.iter().zip(&b.step_losses).enumerate() {
        if x.to_bits() != y.to_bits() {
            first_loss_div = Some((i, *x, *y));
            ok = false;
            break;
        }
    }
    if let Some((i, x, y)) = first_loss_div {
        println!("det-gate-gpu: offload-vs-cpu step loss {i} diverged: {x} vs {y}");
    }
    let mut rec_div = false;
    for (x, y) in c.records.iter().zip(&b.records) {
        let same = x.step == y.step
            && x.train_loss.to_bits() == y.train_loss.to_bits()
            && x.train_acc.to_bits() == y.train_acc.to_bits()
            && x.val_loss.to_bits() == y.val_loss.to_bits()
            && x.val_acc.to_bits() == y.val_acc.to_bits();
        if !same {
            rec_div = true;
            println!(
                "det-gate-gpu: offload-vs-cpu eval record diverged at step {}",
                x.step
            );
            break;
        }
    }
    if rec_div {
        ok = false;
    }
    let mut param_mm = 0usize;
    for (x, y) in params_c.iter().zip(&params_b) {
        if x.to_bits() != y.to_bits() {
            param_mm += 1;
        }
    }
    if param_mm != 0 {
        ok = false;
        println!(
            "det-gate-gpu: final weights diverged at {param_mm}/{} elements",
            params_b.len()
        );
    }
    let opt_same = opt_state_c.step_count == opt_state_b.step_count
        && opt_state_c.m.len() == opt_state_b.m.len()
        && opt_state_c
            .m
            .iter()
            .zip(&opt_state_b.m)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        && opt_state_c
            .v
            .iter()
            .zip(&opt_state_b.v)
            .all(|(x, y)| x.to_bits() == y.to_bits());
    if !opt_same {
        ok = false;
        println!("det-gate-gpu: optimizer state diverged");
    }

    let cks = [checksum(&params_b), checksum(&params_c)];
    println!(
        "det-gate-gpu: {} steps, {} seqs/step ({} tokens); cpu={:.1} ms/step, gpu-offload={:.1} ms/step ({:.2}x)",
        cfg.steps,
        cfg.batch,
        cfg.batch * 4,
        cpu_secs * 1e3 / cfg.steps.max(1) as f64,
        gpu_secs * 1e3 / cfg.steps.max(1) as f64,
        cpu_secs / gpu_secs.max(1e-9),
    );
    println!(
        "det-gate-gpu: param checksums cpu=0x{:016x} gpu=0x{:016x} (identical: {})",
        cks[0],
        cks[1],
        cks[0] == cks[1],
    );
    if ok {
        println!(
            "det-gate-gpu: PASS — {} step losses + {} eval records + weights + optimizer moments BIT-IDENTICAL on vs off",
            c.step_losses.len(),
            c.records.len(),
        );
    } else {
        println!("det-gate-gpu: FAIL");
    }
    ok
}

/// The M1a/M1b det-gate driver, tinymlm arm (the TinyMLM bridge, dashi
/// #4): [`run_loop`]'s scaffolding verbatim (eval schedule, batch
/// draw, `dp_step`, the mean-loss form) over the batch step —
/// `batched=false` runs the PRODUCTION per-sequence
/// `loss_and_backward` loop VERBATIM (the mixer-GPU state, when
/// initialized before the call, is picked up by the tinymlm
/// dispatcher — M1a's per-seq form, the eval path either way);
/// `batched=true` runs the M1b batched bridge
/// (`tinymlm_gpu::batch_step` — ONE mixer launch per layer per step,
/// the anti-vacuity counter's own path).
#[cfg(feature = "cutile")]
fn detgate_loop_tinymlm(
    cfg: &GrokConfig,
    data: &GrokData,
    model: &mut TinyMLM,
    opt: &mut AdamW,
    batched: bool,
) -> (RunResult, Vec<f32>, dashi_opt::AdamWState) {
    use dashi_model::lm::Lm;
    let n_params = model.param_count();
    let mut combine = LocalCombine;
    let mut grad_acc = vec![0.0f32; n_params];
    let train_sample = subsample(&data.train_pairs, cfg.eval_train_pairs);
    let val_sample = subsample(&data.val_pairs, cfg.eval_val_pairs);

    let mut records = Vec::new();
    let mut step_losses = Vec::with_capacity(cfg.steps);
    for step in 0..=cfg.steps as u64 {
        if step as usize % cfg.eval_every == 0 || step as usize == cfg.steps {
            // the eval-path round: the batched arm evaluates through
            // the batched twin (the per-call anti-vacuity assert lives
            // inside); arm B keeps the per-seq path verbatim
            let ((tl, ta), (vl, va)) =
                eval_subsets(&*model, &train_sample, &val_sample, cfg.p, batched);
            records.push(EvalRecord {
                step: step as usize,
                train_loss: tl,
                train_acc: ta,
                val_loss: vl,
                val_acc: va,
            });
        }
        if step as usize == cfg.steps {
            break;
        }
        let batch = data.train_batch(step as usize);
        let d_loss = 1.0 / cfg.batch as f32;
        let acc = if batched {
            // the M1b batched bridge (dashi #4): ONE mixer launch per
            // layer per step through the batched t-scan kernels — the
            // loss summed and the gradients folded inside, in the OFF
            // arm's own per-seq order
            let seqs: Vec<Vec<u32>> = batch
                .iter()
                .map(|&(a, b)| encode(a, b, cfg.p).to_vec())
                .collect();
            let (loss_sum, grads) = dashi_model::tinymlm_gpu::batch_step(model, &seqs, d_loss);
            grad_acc.copy_from_slice(&grads);
            loss_sum
        } else {
            // the production per-sequence form, verbatim
            let mut acc = 0.0f32;
            for &(a, b) in &batch {
                let tokens = encode(a, b, cfg.p);
                let (loss, grads) = model.loss_and_backward(&tokens, d_loss);
                acc += loss;
                for (g_acc, g) in grad_acc.iter_mut().zip(&grads) {
                    *g_acc += *g;
                }
            }
            acc
        };
        {
            let mut params = model.params_data_mut();
            dp_step(&mut params, &mut grad_acc, &mut combine, opt).expect("dp_step failed");
        }
        for g in grad_acc.iter_mut() {
            *g = 0.0;
        }
        step_losses.push(acc / cfg.batch as f32);
    }
    let verdict = analyze(&records);
    let params = model.params_data().to_vec();
    let opt_state = opt.state();
    (
        RunResult {
            records,
            step_losses,
            verdict,
        },
        params,
        opt_state,
    )
}

/// The M1a/M1b det-gate (the TinyMLM bridge): the mixer-offload switch's
/// ON≡OFF bit-identity gate — M1a's OWN checksum pair (the tiny-ternary
/// pair does not cover the mixer). Three arms, fail closed:
/// - **A** — the production `run` entry (the reference path);
/// - **B** — the driver with the mixer state UNINITIALIZED: the cutile
///   CPU companion (the bitexact identity's own CPU arm); must equal A
///   bit-for-bit (proves the driver IS the production path);
/// - **C** — the driver with the M1b batched bridge ON (init pays the
///   JIT for both launch forms before the timed arm; ONE mixer launch
///   per layer per step — the anti-vacuity counter asserts the batched
///   path actually executed, the per-seq t-scan dispatchers still
///   carrying the eval path); must equal B bit-for-bit (the switch
///   under test).
///
/// Both gate arms run the SAME bitexact identity (the attn_fwd rule);
/// feature-off/libm is a different identity, not a gate arm. Prints the
/// per-arm timing (the mixer-window recovery verdict's end-to-end
/// form), the measured batched mixer window, and the checksum pair;
/// returns the overall verdict.
#[cfg(feature = "cutile")]
fn det_gate_gpu_mlm(cfg: &GrokConfig) -> bool {
    use dashi_data::fingerprint::fnv1a64;
    use std::time::Instant;

    let data = GrokData::new(cfg);
    assert!(
        data.train_pairs.len() >= cfg.batch,
        "train split {} smaller than batch {}",
        data.train_pairs.len(),
        cfg.batch
    );

    let checksum = |params: &[f32]| -> u64 {
        let mut bytes = Vec::with_capacity(params.len() * 4);
        for p in params {
            bytes.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        fnv1a64(&bytes)
    };

    // arm A: the production entry — the CPU mode EXPLICITLY (the
    // 2027-01-02 production flip made `Auto` arm the tinymlm batched
    // path on GPU hosts, which would initialize the mixer state here
    // and break arm B's CPU-companion premise below;
    // `--no-gpu-offload` IS the production CPU entry, so this is still
    // the real `run` path, and the flipped Auto arm is gated by the
    // anchor replay at the default flags — the same batch_step +
    // eval_subsets composition arm C drives)
    let mut cfg_a = cfg.clone();
    cfg_a.gpu_offload = OffloadMode::Off;
    let a = run(&cfg_a, &mut None);

    // arm B: the driver, mixer state NOT initialized (the CPU companion)
    let mut model_b = TinyMLM::new(cfg.tinymlm_config());
    let mut opt_b = AdamW::with_schedule(
        model_b.param_count(),
        cfg.lr_schedule(),
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.weight_decay,
    );
    let t0 = Instant::now();
    let (b, params_b, opt_state_b) =
        detgate_loop_tinymlm(cfg, &data, &mut model_b, &mut opt_b, false);
    let cpu_secs = t0.elapsed().as_secs_f64();

    // arm C: the driver, the M1b batched bridge ON (ONE mixer launch
    // per layer per step; the init pays the JIT for both the per-seq
    // and the batched launch forms before the timed arm)
    let mut model_c = TinyMLM::new(cfg.tinymlm_config());
    let mut opt_c = AdamW::with_schedule(
        model_c.param_count(),
        cfg.lr_schedule(),
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.weight_decay,
    );
    dashi_model::tinymlm_gpu::init(
        SEQ_LEN,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_layers,
        cfg.batch,
        (cfg.p + 1) as usize,
    )
    .expect("mlgru mixer gpu init");
    assert!(
        dashi_model::tinymlm_gpu::is_ready(),
        "anti-vacuity: the mixer GPU state must be live before arm C"
    );
    let t0 = Instant::now();
    let (c, params_c, opt_state_c) =
        detgate_loop_tinymlm(cfg, &data, &mut model_c, &mut opt_c, true);
    let gpu_secs = t0.elapsed().as_secs_f64();
    // anti-vacuity, part 2: the batched path must have ACTUALLY run —
    // exactly one fwd + one bwd launch per layer per step, zero
    // fallbacks, PLUS the batched eval's own term (17 per layer per
    // chunk + 2 head; the eval twin asserts its per-call delta, this
    // is the whole-arm reconciliation). A green gate whose ON arm
    // silently fell back to the per-seq path is a VACUOUS PASS = a
    // red gate; the counter makes it detectable.
    let chunks_per_record = cfg
        .eval_train_pairs
        .div_ceil(cfg.batch)
        .saturating_add(cfg.eval_val_pairs.div_ceil(cfg.batch));
    let eval_chunks = c.records.len() * chunks_per_record;
    let expected_launches = cfg.steps * cfg.n_layers * 2 + eval_chunks * cfg.n_layers;
    let batched_launches = dashi_model::tinymlm_gpu::batched_launches();
    assert!(
        batched_launches > 0 && batched_launches == expected_launches,
        "anti-vacuity: batched launches {batched_launches} != expected \
         {expected_launches} (steps x layers x 2 + records x chunks x layers) — the ON arm fell back"
    );
    // anti-vacuity, part 3 (the M1b class-2 + stretch extension): the
    // input side must have ACTUALLY run — exactly 22 launches per
    // layer per step (9 fwd: attn_norm rmsnorm + 3 gain rmsnorms + 3
    // accumulates + gain_o rmsnorm + w_o accumulate; 13 bwd: the o
    // transpose/STE/rmsnorm-bwd + the f/c/g transposes/STEs/
    // rmsnorm-bwds + the attn_norm rmsnorm-bwd) — and the FFN stretch
    // 17 more (7 fwd + 10 bwd, the silu-glu seam CPU and never
    // counted); the batched eval adds 9 + 7 per layer per chunk. A
    // green gate whose ON arm silently fell back to the per-seq
    // loops is a VACUOUS PASS = a red gate.
    let expected_input = cfg.steps * cfg.n_layers * 22 + eval_chunks * cfg.n_layers * 9;
    let input_launches = dashi_model::tinymlm_gpu::input_launches();
    assert!(
        input_launches > 0 && input_launches == expected_input,
        "anti-vacuity: input-side launches {input_launches} != expected \
         {expected_input} (steps x layers x 22 + records x chunks x layers x 9) — the ON arm fell back"
    );
    let expected_ffn = cfg.steps * cfg.n_layers * 19 + eval_chunks * cfg.n_layers * 8;
    let ffn_launches = dashi_model::tinymlm_gpu::ffn_launches();
    assert!(
        ffn_launches > 0 && ffn_launches == expected_ffn,
        "anti-vacuity: FFN launches {ffn_launches} != expected \
         {expected_ffn} (steps x layers x 19 + records x chunks x layers x 8) — the ON arm fell back"
    );
    // anti-vacuity, part 4 (the M1c head): the head phases must have
    // ACTUALLY run — exactly 5 launches per step (2 fwd: the final-norm
    // rmsnorm + the lm_head GEMV; 3 bwd: the lm_head d_x + d_w + the
    // final-norm rmsnorm backward) + 2 per eval chunk. The softmax-CE
    // site stays CPU in BOTH arms (the libm seam) and never counts.
    let expected_head = cfg.steps * 8 + eval_chunks * 2;
    let head_launches = dashi_model::tinymlm_gpu::head_launches();
    assert!(
        head_launches > 0 && head_launches == expected_head,
        "anti-vacuity: head launches {head_launches} != expected \
         {expected_head} (steps x 5) — the ON arm fell back"
    );
    let mixer_window_secs = dashi_model::tinymlm_gpu::batched_window_secs();
    let input_window_secs = dashi_model::tinymlm_gpu::input_window_secs();
    let ffn_window_secs = dashi_model::tinymlm_gpu::ffn_window_secs();
    let head_window_secs = dashi_model::tinymlm_gpu::head_window_secs();

    let mut ok = true;
    // B == A: the driver is the production path (losses + records)
    if b.step_losses.len() != a.step_losses.len() || b.records.len() != a.records.len() {
        ok = false;
        println!("det-gate-gpu-mlm: driver-vs-production length mismatch");
    }
    for (i, (x, y)) in b.step_losses.iter().zip(&a.step_losses).enumerate() {
        if x.to_bits() != y.to_bits() {
            println!("det-gate-gpu-mlm: driver-vs-production step loss {i} diverged: {x} vs {y}");
            ok = false;
            break;
        }
    }
    for (x, y) in b.records.iter().zip(&a.records) {
        let same = x.step == y.step
            && x.train_loss.to_bits() == y.train_loss.to_bits()
            && x.train_acc.to_bits() == y.train_acc.to_bits()
            && x.val_loss.to_bits() == y.val_loss.to_bits()
            && x.val_acc.to_bits() == y.val_acc.to_bits();
        if !same {
            println!(
                "det-gate-gpu-mlm: driver-vs-production eval record diverged at step {}",
                x.step
            );
            ok = false;
            break;
        }
    }

    // C == B: the mixer switch (losses + records + weights + opt state)
    if c.step_losses.len() != b.step_losses.len() {
        ok = false;
        println!("det-gate-gpu-mlm: offload-vs-cpu length mismatch");
    }
    let mut first_loss_div = None;
    for (i, (x, y)) in c.step_losses.iter().zip(&b.step_losses).enumerate() {
        if x.to_bits() != y.to_bits() {
            first_loss_div = Some((i, *x, *y));
            ok = false;
            break;
        }
    }
    if let Some((i, x, y)) = first_loss_div {
        println!("det-gate-gpu-mlm: offload-vs-cpu step loss {i} diverged: {x} vs {y}");
    }
    let mut rec_div = false;
    for (x, y) in c.records.iter().zip(&b.records) {
        let same = x.step == y.step
            && x.train_loss.to_bits() == y.train_loss.to_bits()
            && x.train_acc.to_bits() == y.train_acc.to_bits()
            && x.val_loss.to_bits() == y.val_loss.to_bits()
            && x.val_acc.to_bits() == y.val_acc.to_bits();
        if !same {
            rec_div = true;
            println!(
                "det-gate-gpu-mlm: offload-vs-cpu eval record diverged at step {}",
                x.step
            );
            break;
        }
    }
    if rec_div {
        ok = false;
    }
    let mut param_mm = 0usize;
    for (x, y) in params_c.iter().zip(&params_b) {
        if x.to_bits() != y.to_bits() {
            param_mm += 1;
        }
    }
    if param_mm != 0 {
        ok = false;
        println!(
            "det-gate-gpu-mlm: final weights diverged at {param_mm}/{} elements",
            params_b.len()
        );
    }
    let opt_same = opt_state_c.step_count == opt_state_b.step_count
        && opt_state_c.m.len() == opt_state_b.m.len()
        && opt_state_c
            .m
            .iter()
            .zip(&opt_state_b.m)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        && opt_state_c
            .v
            .iter()
            .zip(&opt_state_b.v)
            .all(|(x, y)| x.to_bits() == y.to_bits());
    if !opt_same {
        ok = false;
        println!("det-gate-gpu-mlm: optimizer state diverged");
    }

    let cks = [checksum(&params_b), checksum(&params_c)];
    println!(
        "det-gate-gpu-mlm: {} steps, {} seqs/step ({} tokens); cpu={:.1} ms/step, gpu-batched={:.1} ms/step ({:.2}x)",
        cfg.steps,
        cfg.batch,
        cfg.batch * 4,
        cpu_secs * 1e3 / cfg.steps.max(1) as f64,
        gpu_secs * 1e3 / cfg.steps.max(1) as f64,
        cpu_secs / gpu_secs.max(1e-9),
    );
    println!(
        "det-gate-gpu-mlm: batched mixer window {:.3} ms/step ({} batched launches = steps x layers x 2 + records x chunks x layers, CPU companion window 1.301 ms/step at this shape)",
        mixer_window_secs * 1e3 / cfg.steps.max(1) as f64,
        batched_launches,
    );
    println!(
        "det-gate-gpu-mlm: input-side window {:.3} ms/step ({} input-side launches = steps x layers x 22 + records x chunks x layers x 9)",
        input_window_secs * 1e3 / cfg.steps.max(1) as f64,
        input_launches,
    );
    println!(
        "det-gate-gpu-mlm: ffn window {:.3} ms/step ({} ffn launches = steps x layers x 19 + records x chunks x layers x 8; the glu site GPU-resident since the identity-swap round)",
        ffn_window_secs * 1e3 / cfg.steps.max(1) as f64,
        ffn_launches,
    );
    println!(
        "det-gate-gpu-mlm: head window {:.3} ms/step ({} head launches = steps x 8 + records x chunks x 2; the CE site GPU-resident since the identity-swap round)",
        head_window_secs * 1e3 / cfg.steps.max(1) as f64,
        head_launches,
    );
    println!(
        "det-gate-gpu-mlm: param checksums cpu=0x{:016x} gpu=0x{:016x} (identical: {})",
        cks[0],
        cks[1],
        cks[0] == cks[1],
    );
    if ok {
        println!(
            "det-gate-gpu-mlm: PASS — {} step losses + {} eval records + weights + optimizer moments BIT-IDENTICAL on vs off",
            c.step_losses.len(),
            c.records.len(),
        );
    } else {
        println!("det-gate-gpu-mlm: FAIL");
    }
    ok
}

/// Re-run helper for the determinism gate: the pure CSV text of a record
/// list (header included, no config comment — the caller writes that).
pub fn records_csv(records: &[EvalRecord]) -> String {
    let mut s = String::new();
    s.push_str(csv_header());
    s.push('\n');
    for r in records {
        s.push_str(&r.csv_line());
        s.push('\n');
    }
    s
}

/// Parse a chronology CSV back into records (comments and header skipped) —
/// the post-hoc path for runs whose verdict never printed (e.g. an arm
/// truncated at a wall-clock deadline).
pub fn parse_records_csv(text: &str) -> Result<Vec<EvalRecord>, String> {
    let mut records = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("step,") {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        if f.len() != 5 {
            return Err(format!("bad line: {line:?}"));
        }
        let step: usize = f[0]
            .trim()
            .parse()
            .map_err(|_| format!("bad step: {line:?}"))?;
        let num = |s: &str| -> Result<f32, String> {
            s.trim()
                .parse::<f32>()
                .map_err(|_| format!("bad number: {line:?}"))
        };
        records.push(EvalRecord {
            step,
            train_loss: num(f[1])?,
            train_acc: num(f[2])?,
            val_loss: num(f[3])?,
            val_acc: num(f[4])?,
        });
    }
    Ok(records)
}

/// The on-disk record: chronology CSV + human-readable run log + the
/// DSHK v2 store — the append-only `chronology.dshl` sidecar (one record
/// per training step, the same losses the run reports), dense model-only
/// `step-<n>.dshk` every `checkpoint_every`, and sparse resume-grade
/// `resume-<n>.dshk` (AdamW moments as exact bits) every `resume_every`,
/// all under `<stem>-store/run-<seed>/` via the `train_with_capture`
/// checkpoint machinery (the format and the schedule are
/// `dashi-model`'s; the grokking harness only feeds them).
///
/// The CSV keeps its exact historical format — every recorded CSV's
/// replay gate must keep passing — so the v2 artifacts are strictly
/// additive files beside it.
pub struct RunOutput {
    stem: PathBuf,
    cfg: GrokConfig,
    csv: BufWriter<fs::File>,
    log: BufWriter<fs::File>,
    sched: CheckpointSchedule,
    sidecar: ChronologyLog,
    last_flush: std::time::Instant,
}

fn chronology_io_err(e: ChronologyError) -> io::Error {
    io::Error::new(io::ErrorKind::Other, e)
}

impl RunOutput {
    /// A fresh run's output: BOM manifest at launch (atomically, before
    /// step 1), a fresh sidecar log, the CSV + run log.
    pub fn create(stem: &Path, cfg: &GrokConfig) -> io::Result<Self> {
        Self::create_with(stem, cfg, None)
    }

    /// A continuation/branch segment's output: the manifest carries the
    /// parent citation and the delta (see [`crate::branch`]), and the
    /// sidecar is SEEDED WITH THE PARENT'S records `0..step` — the
    /// segment's store then holds its FULL trajectory, whose prefix is
    /// bit-identical to the parent's by determinism (the trajectory-DAG
    /// stance: the branch is a new root that SHARES the parent's line).
    /// The recorded fossil streams are read-only: the parent's own files
    /// are never touched.
    pub fn create_segment(
        stem: &Path,
        cfg: &GrokConfig,
        parent: &ParentProvenance,
    ) -> io::Result<Self> {
        if cfg.steps as u64 <= parent.step {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "segment steps {} must exceed the parent step {}",
                    cfg.steps, parent.step
                ),
            ));
        }
        Self::create_with(stem, cfg, Some(parent))
    }

    fn create_with(
        stem: &Path,
        cfg: &GrokConfig,
        parent: Option<&ParentProvenance>,
    ) -> io::Result<Self> {
        if let Some(parent_dir) = stem.parent() {
            fs::create_dir_all(parent_dir)?;
        }
        let store_root = PathBuf::from(format!("{}-store", stem.to_string_lossy()));
        let sched = CheckpointSchedule::every(cfg.checkpoint_every as u64)
            .with_resume_every(cfg.resume_every as u64)
            .with_run_root(&store_root);
        let sidecar_path = sched.chronology_log_path(cfg.model_seed);
        // validate the parent's sidecar BEFORE creating anything: a
        // segment whose parent records cannot be backed is an error, not
        // a partial artifact
        let mut prefix = dashi_model::chronology::LossChronology::new();
        if let Some(p) = parent {
            prefix = read_range(&p.parent_log, 0, p.step).map_err(chronology_io_err)?;
        }
        let mut sidecar = ChronologyLog::create(&sidecar_path).map_err(chronology_io_err)?;

        // The BOM manifest, written AT LAUNCH (atomically, before step 1) —
        // the run's provenance record: config identity, dataset hash (the
        // split is a pure function of the config, so the hash pins both),
        // host facts, and the host-class fingerprint the replay gate
        // tests against. A segment's manifest additionally carries the
        // parent citation — the DAG edge.
        let data = GrokData::new(cfg);
        let mut dbuf = Vec::with_capacity((cfg.p as usize) * (cfg.p as usize) * 8);
        for &(a, b) in data.train_pairs.iter().chain(&data.val_pairs) {
            dbuf.extend_from_slice(&a.to_le_bytes());
            dbuf.extend_from_slice(&b.to_le_bytes());
        }
        let one_line = cfg.one_line();
        let tag = stem
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "run".into());
        let mut manifest =
            dashi_model::manifest::RunManifest::new(tag.clone(), parent.map(|p| p.step))
                .payload("kind", parent.map(|p| p.kind()).unwrap_or("grok"))
                .payload("config", one_line.clone())
                .payload(
                    "dataset_hash",
                    format!("{:#018x}", dashi_data::fingerprint::fnv1a64(&dbuf)),
                )
                .payload(
                    "config_hash",
                    format!(
                        "{:#018x}",
                        dashi_data::fingerprint::fnv1a64(one_line.as_bytes())
                    ),
                );
        if let Some(p) = parent {
            manifest = manifest
                .payload("parent_run", p.run.clone())
                .payload("parent_step", p.step.to_string())
                .payload("parent_fingerprint", format!("{:#018x}", p.fingerprint))
                .payload("parent_config", p.config_line.clone())
                .payload(
                    "delta",
                    if p.delta.is_empty() {
                        "-".to_string()
                    } else {
                        p.delta.clone()
                    },
                );
            if p.kind() == "grok-branch" {
                // the branch is a NEW experiment identity — a new family
                // root in the trajectory DAG
                manifest = manifest.payload("family_root", tag);
            }
        }
        manifest
            .save_atomic(&stem.with_extension("manifest"))
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
        let mut csv = BufWriter::new(fs::File::create(stem.with_extension("csv"))?);
        let log = BufWriter::new(fs::File::create(stem.with_extension("log"))?);
        writeln!(csv, "# dashi grokking pilot chronology")?;
        writeln!(csv, "# config: {}", cfg.one_line())?;
        writeln!(csv, "# {}", host_provenance())?;
        writeln!(csv, "{}", csv_header())?;
        csv.flush()?;
        for rec in prefix.records() {
            sidecar.append(rec).map_err(chronology_io_err)?;
        }
        Ok(RunOutput {
            stem: stem.to_path_buf(),
            cfg: cfg.clone(),
            csv,
            log,
            sched,
            sidecar,
            last_flush: std::time::Instant::now(),
        })
    }

    fn eval(&mut self, rec: &EvalRecord) {
        writeln!(self.csv, "{}", rec.csv_line()).expect("csv write");
        self.csv.flush().expect("csv flush");
        let elapsed = self.last_flush.elapsed();
        writeln!(
            self.log,
            "[eval {:>6}] train_loss={:.6} train_acc={:.4} val_loss={:.6} val_acc={:.4} (+{:.1}s)",
            rec.step,
            rec.train_loss,
            rec.train_acc,
            rec.val_loss,
            rec.val_acc,
            elapsed.as_secs_f32()
        )
        .expect("log write");
        self.log.flush().expect("log flush");
        self.last_flush = std::time::Instant::now();
    }

    /// One training step's record into the append-only sidecar — the same
    /// loss value the run reports in `step_losses` (bit-identical: the
    /// record IS the reported measurement, never a recomputation).
    fn record_step(&mut self, rec: StepRecord) {
        self.sidecar.append(&rec).expect("chronology append");
    }

    /// The v2 checkpoint pair: dense model-only `step-<n>.dshk` per
    /// `checkpoint_every`, resume-grade `resume-<n>.dshk` (AdamW moments
    /// as raw f32 bits) per `resume_every` — the `CheckpointSchedule`
    /// decides, the format is `dashi-model`'s.
    fn checkpoint(&mut self, completed: u64, params: &[f32], opt: &AdamW) {
        let base = Checkpoint {
            step: completed,
            config: self.cfg.tiny_config(),
            params: params.to_vec(),
            chron: ChronRef {
                first_step: 0,
                count: completed,
            },
            opt: None,
        };
        if self.sched.should_save(completed) {
            let path = self.sched.checkpoint_path(self.cfg.model_seed, completed);
            base.save(&path).expect("checkpoint write");
            writeln!(self.log, "[checkpoint {:>6}] {}", completed, path.display())
                .expect("log write");
        }
        if self.sched.should_save_resume(completed) {
            let mut ck = base.clone();
            ck.opt = Some(opt.state());
            let path = self.sched.resume_path(self.cfg.model_seed, completed);
            ck.save(&path).expect("resume checkpoint write");
            writeln!(
                self.log,
                "[resume-ckpt {:>6}] {}",
                completed,
                path.display()
            )
            .expect("log write");
        }
        self.log.flush().expect("log flush");
    }

    pub fn log_line(&mut self, line: &str) {
        writeln!(self.log, "{line}").expect("log write");
        self.log.flush().expect("log flush");
    }

    pub fn finish(&mut self) -> io::Result<()> {
        self.csv.flush()?;
        self.log.flush()?;
        Ok(())
    }

    pub fn stem(&self) -> &Path {
        &self.stem
    }

    /// The run's v2 store directory (`<stem>-store/run-<seed>/`).
    pub fn store_dir(&self) -> PathBuf {
        self.sched.run_dir(self.cfg.model_seed)
    }
}

pub fn format_duration(d: Duration) -> String {
    let s = d.as_secs();
    format!("{}h{:02}m{:02}s", s / 3600, (s % 3600) / 60, s % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> GrokConfig {
        GrokConfig {
            model: ModelKind::Tiny,
            p: 13,
            train_frac: 0.4,
            split_seed: 0x5EED_5411,
            batch_seed: 0xBA7C_E5,
            model_seed: 0x900D,
            batch: 8,
            steps: 30,
            eval_every: 10,
            checkpoint_every: 15,
            resume_every: 10,
            eval_train_pairs: 20,
            eval_val_pairs: 20,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            lr: 1e-2,
            lr_schedule: SchedKind::Constant,
            lr_min: 1e-8,
            warmup_steps: 0,
            halve_every: 10,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            #[cfg(feature = "cutile")]
            gpu_offload: OffloadMode::Off,
        }
    }

    #[test]
    fn split_partitions_all_pairs_disjoint_and_complete() {
        for cfg in [GrokConfig::default(), small_cfg()] {
            let data = GrokData::new(&cfg);
            let mut seen = vec![false; (cfg.p * cfg.p) as usize];
            for &(a, b) in data.train_pairs.iter().chain(data.val_pairs.iter()) {
                let idx = (a * cfg.p + b) as usize;
                assert!(!seen[idx], "pair ({a},{b}) in both splits");
                seen[idx] = true;
            }
            assert!(seen.iter().all(|&s| s), "some pair in neither split");
            let frac = data.train_pairs.len() as f64 / (cfg.p * cfg.p) as f64;
            assert!(
                (frac - cfg.train_frac).abs() < 0.05,
                "train fraction {frac}"
            );
        }
    }

    #[test]
    fn split_membership_is_a_pure_function_of_pair_and_seed() {
        let cfg = GrokConfig::default();
        for a in 0..cfg.p {
            for b in 0..cfg.p {
                assert_eq!(pair_is_train(a, b, &cfg), pair_is_train(a, b, &cfg));
            }
        }
        let mut other = cfg.clone();
        other.split_seed += 1;
        let mut flips = 0;
        for a in 0..cfg.p {
            for b in 0..cfg.p {
                if pair_is_train(a, b, &cfg) != pair_is_train(a, b, &other) {
                    flips += 1;
                }
            }
        }
        assert!(flips > 0, "split_seed change flipped nothing");
    }

    #[test]
    fn batches_are_train_only_deterministic_and_step_pure() {
        let cfg = GrokConfig::default();
        let data = GrokData::new(&cfg);
        let train: std::collections::HashSet<(u32, u32)> =
            data.train_pairs.iter().copied().collect();
        for step in [0usize, 1, 12345] {
            let b1 = data.train_batch(step);
            let b2 = data.train_batch(step);
            assert_eq!(b1, b2, "batch at step {step} not pure");
            assert_eq!(b1.len(), cfg.batch);
            assert!(
                b1.iter().all(|p| train.contains(p)),
                "non-train pair in batch"
            );
        }
        assert_ne!(data.train_batch(0), data.train_batch(1));
    }

    #[test]
    fn large_batch_is_pure_and_prefixed_by_the_default_batch() {
        let mut cfg = GrokConfig::default();
        cfg.batch = 512;
        let data = GrokData::new(&cfg);
        let small_data = GrokData::new(&GrokConfig::default());
        let train: std::collections::HashSet<(u32, u32)> =
            data.train_pairs.iter().copied().collect();
        for step in [0usize, 1, 777, 5300] {
            let b1 = data.train_batch(step);
            let b2 = data.train_batch(step);
            assert_eq!(b1, b2, "B=512 batch at step {step} not pure");
            assert_eq!(b1.len(), 512);
            assert!(
                b1.iter().all(|p| train.contains(p)),
                "non-train pair in batch"
            );
            assert_eq!(
                &b1[..64],
                &small_data.train_batch(step)[..],
                "prefix property broke"
            );
        }
    }

    #[test]
    fn loss_scale_is_inverse_batch_size() {
        for b in [2usize, 8, 512] {
            let mut cfg = small_cfg();
            cfg.batch = b;
            let data = GrokData::new(&cfg);
            let model = TinyModel::new(cfg.tiny_config());
            let n = model.params.param_count();
            let batch = data.train_batch(0);

            let mut acc = vec![0.0f32; n];
            let mut loss_sum = 0.0f32;
            for &(a, b_) in &batch {
                let tokens = encode(a, b_, cfg.p);
                let (loss, grads) = model.loss_and_backward(&tokens, 1.0 / b as f32);
                loss_sum += loss;
                for (acc, g) in acc.iter_mut().zip(&grads) {
                    *acc += *g;
                }
            }

            let mut per_pair = vec![vec![0.0f32; n]; b];
            for (i, &(a, b_)) in batch.iter().enumerate() {
                let tokens = encode(a, b_, cfg.p);
                let (_, grads) = model.loss_and_backward(&tokens, 1.0);
                per_pair[i].copy_from_slice(&grads);
            }
            let mut mean = vec![0.0f32; n];
            for g in &per_pair {
                for (m, &x) in mean.iter_mut().zip(g) {
                    *m += x;
                }
            }
            for m in mean.iter_mut() {
                *m /= b as f32;
            }

            let max_diff = acc
                .iter()
                .zip(&mean)
                .fold(0.0f32, |d, (&x, &y)| d.max((x - y).abs()));
            let scale = mean
                .iter()
                .fold(0.0f32, |s: f32, &x| s.max(x.abs()))
                .max(1e-12);
            assert!(
                max_diff / scale < 1e-5,
                "B={b}: accumulated grad != mean of per-pair grads (max_diff {max_diff}, scale {scale})"
            );
            assert!(loss_sum.is_finite(), "B={b}: non-finite mean batch loss");
            assert!(
                acc.iter().all(|g| g.is_finite()),
                "B={b}: non-finite accumulated grad"
            );
        }
    }

    #[test]
    fn encoding_roundtrip() {
        let cfg = GrokConfig::default();
        let vocab = (cfg.p + 1) as u32;
        let mut seen = std::collections::HashSet::new();
        for a in 0..cfg.p {
            for b in 0..cfg.p {
                let t = encode(a, b, cfg.p);
                assert!(t.iter().all(|&x| x < vocab), "token out of vocab");
                assert_eq!(t[0], a);
                assert_eq!(t[1], b);
                assert_eq!(t[2], cfg.p);
                assert_eq!(t[3], (a + b) % cfg.p);
                assert!(seen.insert(t), "duplicate encoding for ({a},{b})");
            }
        }
    }

    #[test]
    fn eval_at_init_is_chance_level() {
        let cfg = small_cfg();
        let data = GrokData::new(&cfg);
        let model = TinyModel::new(cfg.tiny_config());
        let (loss, acc) = eval_subset(&model, &data.val_pairs, cfg.p);
        let ln_vocab = ((cfg.p + 1) as f32).ln();
        assert!(
            (loss - ln_vocab).abs() < 0.5,
            "init loss {loss} vs ln(vocab) {ln_vocab}"
        );
        assert!(acc < 0.5, "init accuracy {acc} far above chance");
    }

    #[test]
    fn run_learns_small_task_and_is_bit_deterministic() {
        let cfg = small_cfg();
        let r1 = run(&cfg, &mut None);
        let r2 = run(&cfg, &mut None);
        assert_eq!(r1.records.len(), r2.records.len());
        for (a, b) in r1.records.iter().zip(&r2.records) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.train_acc.to_bits(), b.train_acc.to_bits());
            assert_eq!(a.val_loss.to_bits(), b.val_loss.to_bits());
            assert_eq!(a.val_acc.to_bits(), b.val_acc.to_bits());
        }
        assert_eq!(r1.step_losses.len(), cfg.steps);
        for (a, b) in r1.step_losses.iter().zip(&r2.step_losses) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(records_csv(&r1.records), records_csv(&r2.records));
        let first = r1.step_losses.iter().take(5).sum::<f32>() / 5.0;
        let last = r1.step_losses.iter().rev().take(5).sum::<f32>() / 5.0;
        assert!(last < first, "no loss decrease: first {first}, last {last}");
        assert!(r1.step_losses.iter().all(|l| l.is_finite()));
    }

    /// Backward-compat pin: the default (constant-lr) small-task
    /// trajectory's first and last batch-loss BITS, recorded before the
    /// LR-schedule round — the exp-side twin of dashi-model's pinned
    /// smoke bits. The schedule round must leave them untouched.
    #[test]
    fn constant_lr_small_task_loss_bits_are_pinned() {
        let cfg = small_cfg();
        let r = run(&cfg, &mut None);
        println!(
            "pinned bits: first={:#010x} final={:#010x}",
            r.step_losses[0].to_bits(),
            r.step_losses[cfg.steps - 1].to_bits()
        );
        assert_eq!(
            r.step_losses[0].to_bits(),
            0x4033_4c62,
            "first loss bits drifted"
        );
        assert_eq!(
            r.step_losses[cfg.steps - 1].to_bits(),
            0x4008_b79e,
            "final loss bits drifted"
        );
    }

    #[test]
    fn tinymlm_learns_small_task_and_is_bit_deterministic() {
        let mut cfg = small_cfg();
        cfg.model = ModelKind::TinyMLM;
        cfg.d_model = 16;
        cfg.d_ff = 32;
        let r1 = run(&cfg, &mut None);
        let r2 = run(&cfg, &mut None);
        assert_eq!(r1.records.len(), r2.records.len());
        for (a, b) in r1.records.iter().zip(&r2.records) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.train_acc.to_bits(), b.train_acc.to_bits());
            assert_eq!(a.val_loss.to_bits(), b.val_loss.to_bits());
            assert_eq!(a.val_acc.to_bits(), b.val_acc.to_bits());
        }
        for (a, b) in r1.step_losses.iter().zip(&r2.step_losses) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(records_csv(&r1.records), records_csv(&r2.records));
        let first = r1.step_losses.iter().take(5).sum::<f32>() / 5.0;
        let last = r1.step_losses.iter().rev().take(5).sum::<f32>() / 5.0;
        assert!(last < first, "no loss decrease: first {first}, last {last}");
        assert!(r1.step_losses.iter().all(|l| l.is_finite()));
        // init at chance: response-position accuracy near 1/vocab
        assert!(
            r1.records[0].val_acc < 0.5,
            "init acc {} far above chance",
            r1.records[0].val_acc
        );
    }

    /// The ternary weight path through the REAL harness: same task, same
    /// shape, same recipe as the f32 small task — the one variable is
    /// `model=tiny-ternary` (the #2 rung-1 arm at smoke scale). Learns,
    /// bit-deterministic across runs, init at chance.
    #[test]
    fn tiny_ternary_learns_small_task_and_is_bit_deterministic() {
        let mut cfg = small_cfg();
        cfg.model = ModelKind::TinyTernary;
        let r1 = run(&cfg, &mut None);
        let r2 = run(&cfg, &mut None);
        assert_eq!(r1.records.len(), r2.records.len());
        for (a, b) in r1.records.iter().zip(&r2.records) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.train_acc.to_bits(), b.train_acc.to_bits());
            assert_eq!(a.val_loss.to_bits(), b.val_loss.to_bits());
            assert_eq!(a.val_acc.to_bits(), b.val_acc.to_bits());
        }
        for (a, b) in r1.step_losses.iter().zip(&r2.step_losses) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(records_csv(&r1.records), records_csv(&r2.records));
        let first = r1.step_losses.iter().take(5).sum::<f32>() / 5.0;
        let last = r1.step_losses.iter().rev().take(5).sum::<f32>() / 5.0;
        assert!(last < first, "no loss decrease: first {first}, last {last}");
        assert!(r1.step_losses.iter().all(|l| l.is_finite()));
        assert!(
            r1.records[0].val_acc < 0.5,
            "init acc {} far above chance",
            r1.records[0].val_acc
        );
    }

    /// The ternary trajectory is a DIFFERENT experiment from the f32 one
    /// (anti-vacuity: the weight path must change the trajectory, not
    /// silently reproduce the f32 line).
    #[test]
    fn tiny_ternary_trajectory_differs_from_f32() {
        let mut tern = small_cfg();
        tern.model = ModelKind::TinyTernary;
        let f32r = run(&small_cfg(), &mut None);
        let ternr = run(&tern, &mut None);
        assert_ne!(
            f32r.step_losses[0].to_bits(),
            ternr.step_losses[0].to_bits()
        );
    }

    /// The default arm's identity is UNTOUCHED: one_line() byte-identical
    /// to the pre-TinyMLM format (the recorded CSVs' config comments — and
    /// therefore their replay gates — must keep matching).
    #[test]
    fn default_model_one_line_has_no_model_field() {
        let cfg = GrokConfig::default();
        let line = cfg.one_line();
        assert!(
            !line.contains(" model="),
            "default one_line grew a model field: {line}"
        );
        let mut mlm = cfg.clone();
        mlm.model = ModelKind::TinyMLM;
        assert!(mlm.one_line().ends_with("model=tinymlm"));
        let mut tern = cfg.clone();
        tern.model = ModelKind::TinyTernary;
        assert!(tern.one_line().ends_with("model=tiny-ternary"));
        // the model kind reaches the TinyConfig the checkpoints embed
        assert!(tern.tiny_config().ternary);
        assert!(!cfg.tiny_config().ternary);
        // and the param vector is a different shape: the ternary manifest
        // is longer (the two sub-norm gains per layer)
        assert_ne!(
            tern.build_model().param_count(),
            cfg.build_model().param_count()
        );
        // the kind round-trips through its string (the branch machinery
        // compares config-line model fields)
        assert_eq!(
            ModelKind::parse("tiny-ternary").unwrap(),
            ModelKind::TinyTernary
        );
        assert!(ModelKind::parse("ternary").is_err());
    }

    /// Same pin for the schedule round: the default (constant) one_line
    /// carries NO schedule fields — the recorded CSVs' config comments and
    /// the manifests keep matching — while scheduled arms record theirs.
    #[test]
    fn default_schedule_one_line_is_unchanged_and_scheduled_arms_record_theirs() {
        let cfg = GrokConfig::default();
        let line = cfg.one_line();
        assert!(
            !line.contains("lr_schedule="),
            "default one_line grew a schedule field: {line}"
        );
        assert!(
            !line.contains("lr_min="),
            "default one_line grew lr_min: {line}"
        );

        let mut cos = cfg.clone();
        cos.lr_schedule = SchedKind::Cosine;
        cos.lr_min = 1e-5;
        cos.warmup_steps = 750;
        let l = cos.one_line();
        assert!(
            l.contains(" lr_schedule=cosine lr_min=0.00001 warmup=750"),
            "{l}"
        );
        assert!(l.ends_with("warmup=750"));

        let mut hlv = cfg.clone();
        hlv.lr_schedule = SchedKind::Halving;
        hlv.halve_every = 10_000;
        let l = hlv.one_line();
        assert!(
            l.contains(" lr_schedule=halving lr_min=0.00000001 halve_every=10000"),
            "{l}"
        );
        assert!(l.ends_with("halve_every=10000"));

        // lr_schedule() builds the dashi-opt schedule from the fields
        assert_eq!(
            cos.lr_schedule(),
            LrSchedule::Cosine {
                lr0: cos.lr,
                lr_min: 1e-5,
                warmup_steps: 750,
                total_steps: cos.steps as u64,
            }
        );
        assert_eq!(
            hlv.lr_schedule(),
            LrSchedule::Halving {
                lr0: hlv.lr,
                lr_min: 1e-8,
                halve_every: 10_000,
            }
        );
        assert_eq!(cfg.lr_schedule(), LrSchedule::Constant(cfg.lr));
    }

    /// A scheduled arm is bit-deterministic like the constant arm, AND it
    /// differs from the constant arm (the schedule changes the trajectory,
    /// so the determinism gate is not vacuous).
    #[test]
    fn scheduled_run_is_bit_deterministic_and_differs_from_constant() {
        let base = small_cfg();
        let mut cos = base.clone();
        cos.lr_schedule = SchedKind::Cosine;
        cos.lr_min = 1e-5;
        cos.warmup_steps = 5;
        let r1 = run(&cos, &mut None);
        let r2 = run(&cos, &mut None);
        assert_eq!(r1.records.len(), r2.records.len());
        for (a, b) in r1.step_losses.iter().zip(&r2.step_losses) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in r1.records.iter().zip(&r2.records) {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.val_acc.to_bits(), b.val_acc.to_bits());
        }
        assert!(r1.step_losses.iter().all(|l| l.is_finite()));

        let const_r = run(&base, &mut None);
        let mut differs = false;
        for (a, b) in const_r.step_losses.iter().zip(&r1.step_losses) {
            if a.to_bits() != b.to_bits() {
                differs = true;
                break;
            }
        }
        assert!(
            differs,
            "cosine arm identical to the constant arm (gate vacuous)"
        );
    }

    #[test]
    fn analyze_detects_the_signature_and_its_absence() {
        let rec = |step, train_acc, val_acc| EvalRecord {
            step,
            train_loss: 0.0,
            train_acc,
            val_loss: 0.0,
            val_acc,
        };
        let grokked = vec![
            rec(0, 0.01, 0.01),
            rec(250, 0.5, 0.02),
            rec(500, 1.0, 0.05),
            rec(750, 1.0, 0.3),
            rec(1000, 1.0, 0.95),
        ];
        let v = analyze(&grokked);
        assert_eq!(v.memorization_step, Some(500));
        assert_eq!(v.generalization_step, Some(1000));
        assert!(v.signature_observed);

        let memorized_only = vec![rec(0, 0.01, 0.01), rec(250, 1.0, 0.05), rec(500, 1.0, 0.06)];
        let v = analyze(&memorized_only);
        assert_eq!(v.memorization_step, Some(250));
        assert_eq!(v.generalization_step, None);
        assert!(!v.signature_observed);

        let never_memorized = vec![rec(0, 0.01, 0.01), rec(250, 0.6, 0.02)];
        let v = analyze(&never_memorized);
        assert_eq!(v.memorization_step, None);
        assert!(!v.signature_observed);
    }

    #[test]
    fn subsample_is_deterministic_and_within_bounds() {
        let cfg = GrokConfig::default();
        let data = GrokData::new(&cfg);
        let s1 = subsample(&data.val_pairs, 100);
        let s2 = subsample(&data.val_pairs, 100);
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 100);
        let full = subsample(&data.val_pairs, usize::MAX);
        assert_eq!(full.len(), data.val_pairs.len());
    }

    #[test]
    fn provenance_line_carries_host_glibc_and_rustc() {
        let p = host_provenance();
        assert!(p.starts_with("host: "), "provenance: {p}");
        assert!(p.contains(" | glibc: "), "provenance: {p}");
        assert!(p.contains(" | rustc: "), "provenance: {p}");
        let stem = Path::new("/tmp/opencode/provenance-test/stem");
        let _ = fs::remove_dir_all("/tmp/opencode/provenance-test");
        let mut out = RunOutput::create(stem, &small_cfg()).expect("create");
        out.finish().expect("finish");
        let text = fs::read_to_string("/tmp/opencode/provenance-test/stem.csv").expect("read");
        let hdr: Vec<&str> = text.lines().take(4).collect();
        assert!(hdr[2].starts_with("# host: "), "header: {hdr:?}");
    }

    #[test]
    fn csv_parse_roundtrips_and_rejects_garbage() {
        let cfg = small_cfg();
        let r1 = run(&cfg, &mut None);
        let text = records_csv(&r1.records);
        let parsed = parse_records_csv(&text).expect("parse");
        assert_eq!(records_csv(&parsed), text);
        assert_eq!(parsed.len(), r1.records.len());
        for (a, b) in parsed.iter().zip(&r1.records) {
            assert_eq!(a.step, b.step);
        }

        let with_comments = format!("# a comment line\n# another\n{}", records_csv(&r1.records));
        assert_eq!(
            parse_records_csv(&with_comments).unwrap().len(),
            r1.records.len()
        );
        assert_eq!(parse_records_csv("").unwrap(), Vec::<EvalRecord>::new());
        assert!(parse_records_csv("0,1.0,0.5\n").is_err());
        assert!(parse_records_csv("0,1.0,0.5,2.0,0.5,x").is_err());
    }

    /// The v2 store a run writes: sidecar with one record per step (the
    /// same losses the run reports), dense model-only checkpoints, and
    /// resume-grade checkpoints carrying the AdamW moments — all through
    /// the dashi-model machinery, all roundtripping.
    #[test]
    fn run_writes_the_v2_store_and_it_roundtrips() {
        let dir = crate::test_util::scratch_dir("v2-store");
        let cfg = small_cfg();
        let stem = dir.join("run");
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        let result = run(&cfg, &mut out);
        drop(out);

        let store = crate::test_util::store_dir_of(&stem, &cfg);
        let log_path = store.join("chronology.dshl");
        assert!(log_path.is_file());
        assert_eq!(
            dashi_model::checkpoint::log_record_count(&log_path).unwrap(),
            cfg.steps as u64
        );
        // the sidecar's losses ARE the reported step losses, bit for bit
        let chron = dashi_model::checkpoint::read_range(&log_path, 0, cfg.steps as u64).unwrap();
        for (rec, &l) in chron.records().iter().zip(&result.step_losses) {
            assert_eq!(rec.loss.to_bits(), l.to_bits(), "step {}", rec.step);
            assert_eq!(
                rec.batch_index, rec.step,
                "the batch is a pure function of the step"
            );
            assert!(rec.per_position.is_empty());
        }

        // dense model-only checkpoints per checkpoint_every
        for step in [15u64, 30] {
            let loaded = match dashi_model::checkpoint::Checkpoint::load(
                &store.join(format!("step-{step}.dshk")),
            )
            .unwrap()
            {
                dashi_model::checkpoint::LoadedCheckpoint::V2(ck) => ck,
                other => panic!("expected v2, got {other:?}"),
            };
            assert_eq!(loaded.step, step);
            assert!(loaded.opt.is_none());
            assert_eq!(
                loaded.chron,
                dashi_model::checkpoint::ChronRef {
                    first_step: 0,
                    count: step
                }
            );
            assert!(loaded.params.iter().all(|x| x.is_finite()));
        }

        // resume-grade checkpoints per resume_every, moments as exact bits
        let rp = dashi_model::checkpoint::Checkpoint::load_resume(&store.join("resume-30.dshk"))
            .unwrap();
        assert_eq!(rp.step, 30);
        assert_eq!(rp.opt_state.step_count, 30);
        assert_eq!(rp.opt_state.m.len(), rp.model.params.param_count());
        // 30 steps of real training leave nonzero moments
        assert!(rp.opt_state.m.iter().any(|&m| m != 0.0));
        assert!(rp.opt_state.v.iter().any(|&v| v != 0.0));
        // the params agree with the dense checkpoint at the same step
        let dense = crate::inspect::StreamCheckpoint::load_step(&store, 30).unwrap();
        for (a, b) in dense.params.iter().zip(rp.model.params.data()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // and the stream loader's v2 arm rebuilds a forwarding model
        let model = dense.model(cfg.tiny_config());
        let logits = model.forward(&[1, 2, cfg.p, 3]);
        assert!(logits.iter().all(|x| x.is_finite()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Attaching the v2-writing output changes NO recorded bit: the eval
    /// records equal a silent run's, the CSV's data rows equal them too,
    /// and the header keeps its exact historical shape (recorded CSVs'
    /// replay gates depend on it).
    #[test]
    fn v2_capture_leaves_the_csv_and_trajectory_bits_untouched() {
        let dir = crate::test_util::scratch_dir("v2-csv");
        let cfg = small_cfg();
        let silent = run(&cfg, &mut None);

        let stem = dir.join("run");
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        let recorded = run(&cfg, &mut out);
        out.as_mut().unwrap().finish().unwrap();

        assert_eq!(silent.records.len(), recorded.records.len());
        for (a, b) in silent.records.iter().zip(&recorded.records) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.val_acc.to_bits(), b.val_acc.to_bits());
        }
        for (a, b) in silent.step_losses.iter().zip(&recorded.step_losses) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let text = std::fs::read_to_string(stem.with_extension("csv")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "# dashi grokking pilot chronology");
        assert_eq!(lines[1], format!("# config: {}", cfg.one_line()));
        assert!(lines[2].starts_with("# host: "));
        assert_eq!(lines[3], csv_header());
        // the data rows are byte-identical to a silent run's rendered
        // records (the CSV is a {:.6} rendering — parse-back cannot
        // round-trip bits, but the rows themselves must not drift)
        let data_rows: Vec<&str> = lines[4..].to_vec();
        let expected: Vec<String> = silent.records.iter().map(|r| r.csv_line()).collect();
        assert_eq!(data_rows, expected);
        assert!(parse_records_csv(&text).unwrap().len() == silent.records.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// THE RESUME GATE, grokking arm (the resume_gate pattern extended to
    /// this harness): an uninterrupted 0→80 run vs a 0→40 run that
    /// reloads model+moments from `resume-40.dshk` and continues to 80 —
    /// per-step losses, the FULL sidecar bytes, every checkpoint written
    /// past the resume point (dense and resume-grade), and the eval
    /// records must all be bit-identical. The batch schedule is a pure
    /// function of the step, so the segment lands on exactly the
    /// uninterrupted run's batches.
    #[test]
    fn in_process_resume_is_bit_identical_to_uninterrupted() {
        use crate::branch::ParentProvenance;
        let dir = crate::test_util::scratch_dir("grok-resume");
        let plain_cfg = crate::test_util::demo_cfg(80, 0.0);

        // arm A: one uninterrupted 0 -> 80 run
        let stem_a = dir.join("plain");
        let mut out = Some(RunOutput::create(&stem_a, &plain_cfg).unwrap());
        let plain = run(&plain_cfg, &mut out);
        drop(out);
        let store_a = crate::test_util::store_dir_of(&stem_a, &plain_cfg);

        // arm B: 0 -> 40, then resume 40 -> 80 in-sequence
        let parent_cfg = crate::test_util::demo_cfg(40, 0.0);
        let stem_b = dir.join("parent");
        let mut out = Some(RunOutput::create(&stem_b, &parent_cfg).unwrap());
        run(&parent_cfg, &mut out);
        drop(out);
        let store_b = crate::test_util::store_dir_of(&stem_b, &parent_cfg);
        let resume_path = store_b.join("resume-40.dshk");
        assert!(resume_path.is_file(), "missing {resume_path:?}");

        let prov =
            ParentProvenance::load(&plain_cfg, &resume_path, &stem_b.with_extension("manifest"))
                .unwrap();
        assert_eq!(
            prov.delta, "",
            "same config modulo steps is a pure resume: {}",
            prov.delta
        );
        assert_eq!(prov.kind(), "grok-resume");
        let start = start_resumed(&plain_cfg, &resume_path).unwrap();
        assert_eq!(start.step, 40);
        let stem_c = dir.join("cont");
        let mut out = Some(RunOutput::create_segment(&stem_c, &plain_cfg, &prov).unwrap());
        let seg = run_resumed(&plain_cfg, start, &mut out);
        drop(out);
        let store_c = crate::test_util::store_dir_of(&stem_c, &plain_cfg);

        // per-step losses of the segment == the uninterrupted tail, bits included
        assert_eq!(seg.step_losses.len(), 40);
        for (a, b) in plain.step_losses[40..].iter().zip(&seg.step_losses) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // the segment's eval records are exactly the plain run's records past 40
        assert_eq!(
            seg.records.iter().map(|r| r.step).collect::<Vec<_>>(),
            vec![50, 60, 70, 80]
        );
        for (a, b) in plain.records.iter().skip(5).zip(&seg.records) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.val_loss.to_bits(), b.val_loss.to_bits());
            assert_eq!(a.val_acc.to_bits(), b.val_acc.to_bits());
        }

        // the full sidecar is byte-identical (the segment seeded from the
        // parent's records, then reproduced the tail)
        assert_eq!(
            std::fs::read(store_a.join("chronology.dshl")).unwrap(),
            std::fs::read(store_c.join("chronology.dshl")).unwrap(),
            "resumed sidecar differs from the uninterrupted run's"
        );
        // every checkpoint past the resume point, dense and resume-grade
        for step in [50u64, 60, 70, 80] {
            assert_eq!(
                std::fs::read(store_a.join(format!("step-{step}.dshk"))).unwrap(),
                std::fs::read(store_c.join(format!("step-{step}.dshk"))).unwrap(),
                "dense step-{step} bytes differ"
            );
        }
        for step in [60u64, 80] {
            assert_eq!(
                std::fs::read(store_a.join(format!("resume-{step}.dshk"))).unwrap(),
                std::fs::read(store_c.join(format!("resume-{step}.dshk"))).unwrap(),
                "resume-grade step-{step} bytes differ"
            );
        }
        // the parent's own artifacts are untouched (fossil streams are read-only)
        assert_eq!(
            dashi_model::checkpoint::log_record_count(&store_b.join("chronology.dshl")).unwrap(),
            40
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// THE BRANCH GATE (anti-vacuity + citation): branching at step 40
    /// with wd 0 -> 0.1 produces a trajectory that (a) shares the parent's
    /// exact prefix, (b) diverges from the parent's continuation, and
    /// (c) records the full parent citation + delta in its manifest.
    #[test]
    fn branch_diverges_from_the_parent_and_cites_it() {
        use crate::branch::ParentProvenance;
        let dir = crate::test_util::scratch_dir("grok-branch");
        let plain_cfg = crate::test_util::demo_cfg(80, 0.0);
        let branch_cfg = crate::test_util::demo_cfg(80, 0.1);

        let stem_a = dir.join("plain");
        let mut out = Some(RunOutput::create(&stem_a, &plain_cfg).unwrap());
        let plain = run(&plain_cfg, &mut out);
        drop(out);
        let store_a = crate::test_util::store_dir_of(&stem_a, &plain_cfg);

        let stem_b = dir.join("parent");
        let parent_cfg = crate::test_util::demo_cfg(40, 0.0);
        let mut out = Some(RunOutput::create(&stem_b, &parent_cfg).unwrap());
        run(&parent_cfg, &mut out);
        drop(out);
        let store_b = crate::test_util::store_dir_of(&stem_b, &parent_cfg);
        let resume_path = store_b.join("resume-40.dshk");

        let prov = ParentProvenance::load(
            &branch_cfg,
            &resume_path,
            &stem_b.with_extension("manifest"),
        )
        .unwrap();
        assert_eq!(prov.kind(), "grok-branch");
        assert!(prov.delta.contains("wd: 0 -> 0.1"), "delta: {}", prov.delta);
        let start = start_resumed(&branch_cfg, &resume_path).unwrap();
        let stem_d = dir.join("branch");
        let mut out = Some(RunOutput::create_segment(&stem_d, &branch_cfg, &prov).unwrap());
        let seg = run_resumed(&branch_cfg, start, &mut out);
        drop(out);
        let store_d = crate::test_util::store_dir_of(&stem_d, &branch_cfg);

        // (a) the branch's sidecar PREFIX is the parent's trajectory,
        // bit-identical — the branch is a new root sharing the parent's line
        let parent_bytes = std::fs::read(store_b.join("chronology.dshl")).unwrap();
        let branch_bytes = std::fs::read(store_d.join("chronology.dshl")).unwrap();
        assert!(
            branch_bytes.len() > parent_bytes.len(),
            "branch sidecar shorter than the parent's"
        );
        assert_eq!(
            &branch_bytes[..parent_bytes.len()],
            &parent_bytes[..],
            "the branch's sidecar prefix is not the parent's, byte-identical"
        );
        assert_eq!(
            dashi_model::checkpoint::log_record_count(&store_d.join("chronology.dshl")).unwrap(),
            80
        );

        // (b) anti-vacuity: the branch's tail DIVERGES from the parent's
        // continuation (the plain run's tail)
        assert_eq!(seg.step_losses.len(), 40);
        let mut diverged = false;
        for (a, b) in plain.step_losses[40..].iter().zip(&seg.step_losses) {
            if a.to_bits() != b.to_bits() {
                diverged = true;
                break;
            }
        }
        assert!(
            diverged,
            "wd 0 -> 0.1 branch is bit-identical to the parent's continuation (gate vacuous)"
        );
        assert_ne!(
            std::fs::read(store_a.join("chronology.dshl")).unwrap(),
            std::fs::read(store_d.join("chronology.dshl")).unwrap()
        );

        // (c) the manifest carries the full citation
        let m =
            dashi_model::manifest::RunManifest::load(&stem_d.with_extension("manifest")).unwrap();
        assert_eq!(m.resume_from, Some(40));
        assert_eq!(m.payload_get("kind"), Some("grok-branch"));
        assert_eq!(m.payload_get("parent_run"), Some("parent"));
        assert_eq!(m.payload_get("parent_step"), Some("40"));
        assert_eq!(
            m.payload_get("parent_fingerprint").map(|x| x.to_string()),
            Some(format!(
                "{:#018x}",
                dashi_data::fingerprint::host_class_fingerprint()
            ))
        );
        assert_eq!(
            m.payload_get("parent_config"),
            Some(parent_cfg.one_line()).as_deref()
        );
        assert!(m.payload_get("delta").unwrap().contains("wd: 0 -> 0.1"));
        assert_eq!(m.payload_get("family_root"), Some("branch"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
