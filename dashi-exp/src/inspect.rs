//! The transition inspection harness: behavioral + mechanistic analysis of
//! a recorded grokking checkpoint stream (the `inspect` subcommand).
//!
//! Everything here is a pure function of (recorded seeds, the checkpoint
//! files): two runs produce byte-identical output files — the analysis is
//! itself a replayable artifact. Probes reuse the training forward through
//! `TinyModel::forward_probe` (bit-identical to `TinyModel::forward` by
//! construction) and the attention kernel's own row-softmax, so the numbers
//! measure the model, never a reimplementation.
//!
//! The stream format dispatches on the file magic (the recorded fossil
//! streams and the v2 streams both load): the pre-v2 minimal `.bin`
//! layout `(step u64 LE)(param_count u64 LE)(raw f32 bits LE)` per
//! `step-<n:06>.bin` — the recorded format of the grok-long fossil — and
//! the DSHK v2 `step-<n>.dshk` files a v2 run writes
//! (`grokking::RunOutput::checkpoint`).
//!
//! Three analyses:
//! 1. CARRY LOCALIZATION — accuracy on CARRY pairs (`a + b ≥ p`) vs
//!    NO-CARRY pairs (`a + b < p`) at every transition-window checkpoint:
//!    is the S-curve a carry-switch on top of a stable no-carry solution?
//! 2. LAYER LOCALIZATION — per-sublayer residual-stream change between
//!    consecutive checkpoints spanning the transition: where does the
//!    change concentrate?
//! 3. ATTENTION SHIFT — response-position attention probabilities over
//!    (`a`, `b`, `=`) per head, pre- vs post-transition.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use dashi_data::SplitMix64;
use dashi_model::tiny::{TinyConfig, TinyModel};

use crate::grokking::{encode, eval_subset, pair_is_train, GrokConfig, RESPONSE_POS};

/// The probe identity: every probe set below is a pure function of this
/// seed (recorded with the analysis, part of the experiment's identity).
pub const PROBE_SEED: u64 = 0x1AF_D05E;
pub const CARRY_PROBE_N: usize = 500;
pub const LAYER_PROBE_N: usize = 128;
pub const ATTN_PROBE_N: usize = 8;

/// Rejection-sampling safety valve: with a tiny test prime there may be
/// fewer matching val pairs than requested; the draw returns what exists.
const DRAW_CAP: u64 = 1 << 22;

pub fn is_carry(a: u32, b: u32, p: u32) -> bool {
    a + b >= p
}

/// One checkpoint from a grokking run's stream.
#[derive(Debug, Clone)]
pub struct StreamCheckpoint {
    pub step: u64,
    pub params: Vec<f32>,
}

/// The `DSHK` magic a v2 checkpoint file starts with — the dispatch key
/// between the v2 stream and the pre-v2 minimal `.bin` stream (the
/// recorded grok-long fossil and the fishtank arms).
const DSHK_MAGIC: [u8; 4] = *b"DSHK";

impl StreamCheckpoint {
    /// Parse stream-file bytes, DISPATCHING ON THE MAGIC: files starting
    /// `DSHK` decode through the dashi-model checkpoint parser (v2 dense
    /// and resume-grade files — and v1 legacy); everything else is the
    /// pre-v2 minimal `.bin` format
    /// `(step u64 LE)(param_count u64 LE)(raw f32 bits LE)` the recorded
    /// fossil streams use. Truncated files and lying length fields are
    /// errors, never panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 4 && bytes[..4] == DSHK_MAGIC {
            let loaded = dashi_model::checkpoint::Checkpoint::from_bytes(bytes)
                .map_err(|e| format!("DSHK parse: {e}"))?;
            return match loaded {
                dashi_model::checkpoint::LoadedCheckpoint::V2(ck) => Ok(StreamCheckpoint {
                    step: ck.step,
                    params: ck.params,
                }),
                dashi_model::checkpoint::LoadedCheckpoint::V1(v1) => Ok(StreamCheckpoint {
                    step: v1.step,
                    params: v1.params,
                }),
            };
        }
        if bytes.len() < 16 {
            return Err(format!(
                "{} bytes, shorter than the 16-byte header",
                bytes.len()
            ));
        }
        let step = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let n = usize::try_from(n).map_err(|_| format!("param count {n} exceeds usize"))?;
        let need = n.checked_mul(4).ok_or("param count overflows usize")?;
        let body = &bytes[16..];
        if body.len() != need {
            return Err(format!(
                "body is {} bytes, header claims {n} params ({need} bytes)",
                body.len()
            ));
        }
        let params = body
            .chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        Ok(StreamCheckpoint { step, params })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Load `step-<n>` from a stream directory, trying BOTH layouts: the
    /// pre-v2 `step-<n:06>.bin` (the recorded fossil streams) and the v2
    /// `step-<n>.dshk` (what a v2 run writes). Both go through the same
    /// magic dispatch, so a directory may mix them freely.
    pub fn load_step(ckpt_dir: &Path, step: u64) -> Result<Self, String> {
        let bin = ckpt_dir.join(format!("step-{step:06}.bin"));
        let path = if bin.is_file() {
            bin
        } else {
            ckpt_dir.join(format!("step-{step}.dshk"))
        };
        let ck = StreamCheckpoint::load(&path)?;
        if ck.step != step {
            return Err(format!(
                "{}: header says step {}, requested {step}",
                path.display(),
                ck.step
            ));
        }
        Ok(ck)
    }

    /// Rebuild the trained model (the manifest is a pure function of the
    /// config, so config + params is the whole model).
    pub fn model(&self, config: TinyConfig) -> TinyModel {
        TinyModel::from_params(config, self.params.clone())
    }
}

/// Staged Kani harnesses for the magic-dispatch parser — integer-heavy,
/// bounded (the round-9 pattern: fixed dims + pure integer arithmetic;
/// no symbolic trip counts, no float draws). NOT run locally (the
/// standing laptop Kani ban); fishtank/GB10 next window, Kani 0.68.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The .bin arm is total over arbitrary non-DSHK bytes with a bounded
    /// param count: every buffer either parses or errors — no panic, no
    /// OOB — and a successful parse carries exactly the claimed params.
    #[kani::proof]
    fn bin_arm_is_total_over_arbitrary_bytes() {
        let mut buf = [0u8; 48];
        for b in buf.iter_mut() {
            *b = kani::any();
        }
        kani::assume(buf[0] != b'D' || buf[1] != b'S' || buf[2] != b'H' || buf[3] != b'K');
        let n = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        kani::assume(n <= 8);
        match StreamCheckpoint::from_bytes(&buf) {
            Ok(ck) => {
                assert!(ck.params.len() <= 8);
                assert!(ck.params.len() * 4 + 16 <= buf.len());
            }
            Err(_) => {}
        }
    }

    /// The DSHK arm with a concrete-valid v2 header and a bounded param
    /// count: the decode path (dashi-model's Cursor arithmetic) is total
    /// — arbitrary trailing bytes either parse or error, never panic.
    #[kani::proof]
    fn dshk_v2_arm_is_total_over_arbitrary_tails() {
        let mut buf = [0u8; 256];
        for b in buf.iter_mut() {
            *b = kani::any();
        }
        buf[0..4].copy_from_slice(&DSHK_MAGIC);
        buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        // concrete n_params = 2: every field offset in the v2 layout is
        // then fixed, so the harness stays pure integer arithmetic
        let n_params_off = 4 + 4 + 8 + 7 * 8;
        buf[n_params_off..n_params_off + 8].copy_from_slice(&2u64.to_le_bytes());
        match StreamCheckpoint::from_bytes(&buf) {
            Ok(ck) => assert!(ck.params.len() == 2),
            Err(_) => {}
        }
    }

    /// Same for the v1 arm: concrete header, bounded record count and
    /// per-position count (the embedded-chronology loop is the only trip
    /// count — bounded by assumption).
    #[kani::proof]
    fn dshk_v1_arm_is_total_over_arbitrary_tails() {
        let mut buf = [0u8; 256];
        for b in buf.iter_mut() {
            *b = kani::any();
        }
        buf[0..4].copy_from_slice(&DSHK_MAGIC);
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        let n_params_off = 4 + 4 + 8 + 7 * 8;
        buf[n_params_off..n_params_off + 8].copy_from_slice(&2u64.to_le_bytes());
        let n_records_off = n_params_off + 8 + 2 * 4;
        let n_records =
            u64::from_le_bytes(buf[n_records_off..n_records_off + 8].try_into().unwrap());
        kani::assume(n_records <= 2);
        match StreamCheckpoint::from_bytes(&buf) {
            Ok(_) => {}
            Err(_) => {}
        }
    }
}

/// Deterministic val-split probe draw of one carry class: pairs in draw
/// order from a SplitMix64 stream keyed by `(PROBE_SEED, counter)`,
/// rejection-sampled to the requested class and the val split, without
/// duplicates. A pure function of `(cfg, class, n, PROBE_SEED)`.
pub fn probe_pairs(cfg: &GrokConfig, carry: bool, n: usize) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(n);
    let mut seen = HashSet::new();
    let mut c = 0u64;
    while out.len() < n && c < DRAW_CAP {
        let mut rng = SplitMix64::new(PROBE_SEED ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let a = (rng.next_u64() % cfg.p as u64) as u32;
        let b = (rng.next_u64() % cfg.p as u64) as u32;
        c += 1;
        if pair_is_train(a, b, cfg) {
            continue;
        }
        if is_carry(a, b, cfg.p) != carry {
            continue;
        }
        if !seen.insert((a, b)) {
            continue;
        }
        out.push((a, b));
    }
    out
}

/// Mixed probe set for the mechanistic analyses: the first `n/2` carry
/// draws followed by the first `n - n/2` no-carry draws (draw order fixed).
pub fn mixed_probe_pairs(cfg: &GrokConfig, n: usize) -> Vec<(u32, u32)> {
    let mut pairs = probe_pairs(cfg, true, n / 2);
    pairs.extend(probe_pairs(cfg, false, n - n / 2));
    pairs
}

// ---------------------------------------------------------------------------
// Analysis 1: carry localization
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarryRow {
    pub step: u64,
    pub carry_acc: f32,
    pub carry_loss: f32,
    pub nocarry_acc: f32,
    pub nocarry_loss: f32,
}

impl CarryRow {
    pub fn csv_line(&self) -> String {
        format!(
            "{},{:.6},{:.6},{:.6},{:.6}",
            self.step, self.carry_acc, self.carry_loss, self.nocarry_acc, self.nocarry_loss
        )
    }
}

pub fn carry_csv(rows: &[CarryRow]) -> String {
    let mut s = String::from("step,carry_acc,carry_loss,nocarry_acc,nocarry_loss\n");
    for r in rows {
        s.push_str(&r.csv_line());
        s.push('\n');
    }
    s
}

/// First checkpoint step where `carry_acc` crosses `threshold`, and the
/// checkpoint just before it (the crossing is bracketed to that interval).
pub fn crossing(rows: &[CarryRow], threshold: f32) -> Option<(u64, u64)> {
    let mut prev = None;
    for r in rows {
        if r.carry_acc >= threshold {
            return Some((prev.unwrap_or(r.step), r.step));
        }
        prev = Some(r.step);
    }
    None
}

pub fn analyze_carry(
    cfg: &GrokConfig,
    ckpt_dir: &Path,
    steps: &[u64],
    carry: &[(u32, u32)],
    nocarry: &[(u32, u32)],
) -> Result<Vec<CarryRow>, String> {
    if carry.is_empty() || nocarry.is_empty() {
        return Err("probe draw exhausted: no val pairs of a requested class".to_string());
    }
    let config = cfg.tiny_config();
    let mut rows = Vec::with_capacity(steps.len());
    for &step in steps {
        let model = StreamCheckpoint::load_step(ckpt_dir, step)?.model(config.clone());
        let (cl, ca) = eval_subset(&model, &carry, cfg.p);
        let (nl, na) = eval_subset(&model, &nocarry, cfg.p);
        rows.push(CarryRow {
            step,
            carry_acc: ca,
            carry_loss: cl,
            nocarry_acc: na,
            nocarry_loss: nl,
        });
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Analysis 2: per-layer activation localization
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DeltaRow {
    pub from_step: u64,
    pub to_step: u64,
    pub scope: &'static str,
    pub site: String,
    pub abs_delta: f64,
    pub rel_delta: f64,
    pub share: f64,
}

impl DeltaRow {
    pub fn csv_line(&self) -> String {
        format!(
            "{},{},{},{},{:.9},{:.9},{:.9}",
            self.from_step,
            self.to_step,
            self.scope,
            self.site,
            self.abs_delta,
            self.rel_delta,
            self.share
        )
    }
}

pub fn layers_csv(rows: &[DeltaRow]) -> String {
    let mut s = String::from("from_step,to_step,scope,site,abs_delta,rel_delta,share\n");
    for r in rows {
        s.push_str(&r.csv_line());
        s.push('\n');
    }
    s
}

/// The residual-stream sites diffed between two checkpoints: the embedding
/// output and every sublayer boundary (`l{L}.attn` = after attention,
/// `l{L}.ffn` = after the FFN). `scope` = `all` (every position) or `resp`
/// (the response position only).
fn site_acts(probe: &dashi_model::tiny::ProbeCache, site: &str, resp_only: bool) -> Vec<f32> {
    let d = probe
        .layers
        .first()
        .map(|l| l.x_in.len() / probe.t_len)
        .unwrap_or(0);
    let positions: Vec<usize> = if resp_only {
        vec![RESPONSE_POS]
    } else {
        (0..probe.t_len).collect()
    };
    let slice = |v: &[f32]| -> Vec<f32> {
        positions
            .iter()
            .flat_map(|&t| v[t * d..(t + 1) * d].to_vec())
            .collect()
    };
    if site == "emb" {
        return slice(&probe.layers[0].x_in);
    }
    let (l, sub) = site.split_once('.').expect("site format");
    let layer = &probe.layers[l[1..].parse::<usize>().expect("layer index")];
    match sub {
        "attn" => slice(&layer.x_attn),
        "ffn" => slice(&layer.x_out),
        _ => panic!("unknown sublayer {sub}"),
    }
}

pub fn analyze_layers(
    cfg: &GrokConfig,
    ckpt_dir: &Path,
    steps: &[u64],
    probe_n: usize,
) -> Result<Vec<DeltaRow>, String> {
    assert!(
        steps.len() >= 2,
        "layer localization needs at least two checkpoints"
    );
    assert!(
        steps.windows(2).all(|w| w[0] < w[1]),
        "layer localization steps must be strictly ascending"
    );
    let config = cfg.tiny_config();
    let pairs = mixed_probe_pairs(cfg, probe_n);
    let n_layers = config.n_layers;
    let mut sites: Vec<String> = vec!["emb".to_string()];
    for l in 0..n_layers {
        sites.push(format!("l{l}.attn"));
        sites.push(format!("l{l}.ffn"));
    }

    let first_model = StreamCheckpoint::load_step(ckpt_dir, steps[0])?.model(config.clone());
    let mut prev_probes: Vec<_> = pairs
        .iter()
        .map(|&(a, b)| first_model.forward_probe(&encode(a, b, cfg.p)))
        .collect();
    let mut rows = Vec::new();
    for w in steps.windows(2) {
        let (from_step, to_step) = (w[0], w[1]);
        let model = StreamCheckpoint::load_step(ckpt_dir, to_step)?.model(config.clone());
        let probes: Vec<_> = pairs
            .iter()
            .map(|&(a, b)| model.forward_probe(&encode(a, b, cfg.p)))
            .collect();
        for (scope, resp_only) in [("all", false), ("resp", true)] {
            let mut abs: Vec<f64> = vec![0.0; sites.len()];
            let mut rel: Vec<f64> = vec![0.0; sites.len()];
            for (pp, np) in prev_probes.iter().zip(&probes) {
                for (si, site) in sites.iter().enumerate() {
                    let a = site_acts(pp, site, resp_only);
                    let b = site_acts(np, site, resp_only);
                    let mut d2 = 0.0f64;
                    let mut p2 = 0.0f64;
                    for (x, y) in a.iter().zip(&b) {
                        let diff = *y as f64 - *x as f64;
                        d2 += diff * diff;
                        p2 += (*x as f64) * (*x as f64);
                    }
                    abs[si] += d2.sqrt();
                    rel[si] += d2.sqrt() / p2.sqrt().max(1e-12);
                }
            }
            let n = pairs.len() as f64;
            let total: f64 = abs.iter().sum();
            for (si, site) in sites.iter().enumerate() {
                rows.push(DeltaRow {
                    from_step,
                    to_step,
                    scope,
                    site: site.clone(),
                    abs_delta: abs[si] / n,
                    rel_delta: rel[si] / n,
                    share: if total > 0.0 { abs[si] / total } else { 0.0 },
                });
            }
        }
        prev_probes = probes;
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Analysis 3: attention shift
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AttnRow {
    pub step: u64,
    pub layer: usize,
    pub head: usize,
    pub a: u32,
    pub b: u32,
    pub p_a: f32,
    pub p_b: f32,
    pub p_eq: f32,
}

impl AttnRow {
    pub fn csv_line(&self) -> String {
        format!(
            "{},{},{},{},{},{:.6},{:.6},{:.6}",
            self.step, self.layer, self.head, self.a, self.b, self.p_a, self.p_b, self.p_eq
        )
    }
}

pub fn attn_csv(rows: &[AttnRow]) -> String {
    let mut s = String::from("step,layer,head,a,b,p_a,p_b,p_eq\n");
    for r in rows {
        s.push_str(&r.csv_line());
        s.push('\n');
    }
    s
}

pub fn analyze_attn(
    cfg: &GrokConfig,
    ckpt_dir: &Path,
    steps: &[u64],
    probe_n: usize,
) -> Result<Vec<AttnRow>, String> {
    let config = cfg.tiny_config();
    let pairs = probe_pairs(cfg, true, probe_n);
    let mut rows = Vec::new();
    for &step in steps {
        let model = StreamCheckpoint::load_step(ckpt_dir, step)?.model(config.clone());
        for &(a, b) in &pairs {
            let probe = model.forward_probe(&encode(a, b, cfg.p));
            for layer in 0..config.n_layers {
                for head in 0..config.n_heads {
                    let probs = model.attention_probs(&probe, layer, head);
                    let row = &probs[RESPONSE_POS];
                    rows.push(AttnRow {
                        step,
                        layer,
                        head,
                        a,
                        b,
                        p_a: row[0],
                        p_b: row[1],
                        p_eq: row[2],
                    });
                }
            }
        }
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Analysis 4: error offsets — WHAT is the plateau solution?
// ---------------------------------------------------------------------------

/// The `(argmax − target) mod p` histogram over `pairs` (index = unsigned
/// residue). The signed view and the top-k ranking are pure functions of it.
pub fn offset_histogram(model: &TinyModel, pairs: &[(u32, u32)], p: u32) -> Vec<u32> {
    let v = (p + 1) as usize;
    let mut hist = vec![0u32; p as usize];
    for &(a, b) in pairs {
        let tokens = encode(a, b, p);
        let logits = model.forward(&tokens);
        let row = &logits[RESPONSE_POS * v..(RESPONSE_POS + 1) * v];
        let mut best = 0usize;
        let mut best_v = row[0];
        for (i, &x) in row.iter().enumerate().skip(1) {
            if x > best_v {
                best = i;
                best_v = x;
            }
        }
        let target = tokens[RESPONSE_POS + 1] as i64;
        let off = (best as i64 - target).rem_euclid(p as i64) as usize;
        hist[off] += 1;
    }
    hist
}

/// The `(argmax prediction − target)` offset, as the signed minimal residue
/// mod p. The offset histogram characterizes a partial solution: a model
/// computing `a + b` without wraparound lands its carry predictions at
/// offset ≈ −97; a near-miss solution lands at small offsets; chance is
/// flat. Deterministic: argmax keeps the LOWEST index on ties (the
/// `eval_subset` convention).
pub fn top_offsets(model: &TinyModel, pairs: &[(u32, u32)], p: u32, k: usize) -> Vec<(i32, f32)> {
    let hist = offset_histogram(model, pairs, p);
    let n = pairs.len() as f32;
    let mut offs: Vec<(i32, f32)> = hist
        .iter()
        .enumerate()
        .map(|(off, &c)| {
            let signed = off as i64;
            let signed = if signed > p as i64 / 2 {
                signed - p as i64
            } else {
                signed
            };
            (signed as i32, c as f32 / n)
        })
        .collect();
    offs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    offs.truncate(k);
    offs
}

/// Per-sum accuracy profile: accuracy as a function of `s = a + b`
/// (0..=2(p−1)) at one checkpoint, over the pooled probe classes. A
/// no-carry partial solution is a step function (100% below p, 0% above);
/// other structures (wrap-at-the-wrong-modulus, coarse grids) read
/// differently. Returns `(sum, n_probes, acc)` for every sum with probes.
pub fn sum_profile(model: &TinyModel, pairs: &[(u32, u32)], p: u32) -> Vec<(u32, usize, f32)> {
    let v = (p + 1) as usize;
    let max_sum = 2 * (p - 1);
    let mut correct = vec![0u32; max_sum as usize + 1];
    let mut total = vec![0u32; max_sum as usize + 1];
    for &(a, b) in pairs {
        let tokens = encode(a, b, p);
        let logits = model.forward(&tokens);
        let row = &logits[RESPONSE_POS * v..(RESPONSE_POS + 1) * v];
        let mut best = 0usize;
        let mut best_v = row[0];
        for (i, &x) in row.iter().enumerate().skip(1) {
            if x > best_v {
                best = i;
                best_v = x;
            }
        }
        let s = (a + b) as usize;
        total[s] += 1;
        if best == tokens[RESPONSE_POS + 1] as usize {
            correct[s] += 1;
        }
    }
    (0..=max_sum)
        .filter(|&s| total[s as usize] > 0)
        .map(|s| {
            (
                s as u32,
                total[s as usize] as usize,
                correct[s as usize] as f32 / total[s as usize] as f32,
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

/// The full inspection plan — every knob that can change an output byte.
#[derive(Debug, Clone)]
pub struct InspectPlan {
    pub cfg: GrokConfig,
    pub ckpt_dir: PathBuf,
    pub carry_steps: Vec<u64>,
    pub layer_steps: Vec<u64>,
    pub attn_steps: Vec<u64>,
    pub carry_probe_n: usize,
    pub layer_probe_n: usize,
    pub attn_probe_n: usize,
    /// The error-offset/sum-profile sentinel steps (drawn from
    /// `carry_steps` by construction).
    pub sentinel_steps: Vec<u64>,
}

impl InspectPlan {
    /// The grok-long transition inspection: the recorded config (wd = 0.1)
    /// against `results/checkpoints-grok-long`, carry scan over the
    /// plateau-to-transition window, localization over 37.5k → 45k,
    /// attention pre/mid/post.
    pub fn grok_long(ckpt_dir: impl Into<PathBuf>) -> Self {
        let mut cfg = GrokConfig::default();
        cfg.weight_decay = 0.1;
        cfg.steps = 60_000;
        let mut carry_steps = vec![2000, 10000, 20000];
        carry_steps.extend((60..=90).map(|i| i as u64 * 500));
        InspectPlan {
            cfg,
            ckpt_dir: ckpt_dir.into(),
            carry_steps,
            layer_steps: vec![37500, 40000, 42500, 45000],
            attn_steps: vec![37500, 40000, 42500, 45000],
            carry_probe_n: CARRY_PROBE_N,
            layer_probe_n: LAYER_PROBE_N,
            attn_probe_n: ATTN_PROBE_N,
            sentinel_steps: vec![2000, 30000, 40000, 45000],
        }
    }

    /// The grok-tern transition inspection (dashi #3 item 2): the recorded
    /// ternary config (wd = 0.1, model tiny-ternary) against the committed
    /// v2/v3 store, carry scan over the ternary plateau into the 12.5k-16k
    /// transition window plus post-transition anchors, localization over
    /// 12.5k → 15.5k (1000-step consecutive windows, the f32 arm's
    /// structural mirror), attention pre/mid/post.
    pub fn grok_tern(ckpt_dir: impl Into<PathBuf>) -> Self {
        let mut cfg = GrokConfig::default();
        cfg.model = crate::grokking::ModelKind::TinyTernary;
        cfg.weight_decay = 0.1;
        cfg.steps = 60_000;
        let mut carry_steps = vec![2000, 6000, 10000];
        carry_steps.extend((25..=32).map(|i| i as u64 * 500));
        carry_steps.extend([20000, 25000]);
        InspectPlan {
            cfg,
            ckpt_dir: ckpt_dir.into(),
            carry_steps,
            layer_steps: vec![12500, 13500, 14500, 15500],
            attn_steps: vec![12000, 14000, 16000],
            carry_probe_n: CARRY_PROBE_N,
            layer_probe_n: LAYER_PROBE_N,
            attn_probe_n: ATTN_PROBE_N,
            sentinel_steps: vec![2000, 12500, 15000, 25000],
        }
    }
}

/// Everything the inspection produces, as deterministic text (the binary
/// writes these to files; tests compare them for bit-equality).
pub struct InspectionOutput {
    pub carry: String,
    pub layers: String,
    pub attn: String,
    pub offsets: String,
    pub sums: String,
    pub summary: String,
}

pub fn run_plan(plan: &InspectPlan) -> Result<InspectionOutput, String> {
    let carry = probe_pairs(&plan.cfg, true, plan.carry_probe_n);
    let nocarry = probe_pairs(&plan.cfg, false, plan.carry_probe_n);
    let carry_rows = analyze_carry(
        &plan.cfg,
        &plan.ckpt_dir,
        &plan.carry_steps,
        &carry,
        &nocarry,
    )?;
    let delta_rows = analyze_layers(
        &plan.cfg,
        &plan.ckpt_dir,
        &plan.layer_steps,
        plan.layer_probe_n,
    )?;
    let attn_rows = analyze_attn(
        &plan.cfg,
        &plan.ckpt_dir,
        &plan.attn_steps,
        plan.attn_probe_n,
    )?;

    // error-offset characterization at sentinel checkpoints (must exist in
    // the carry scan — they are drawn from it)
    let sentinel_steps: Vec<u64> = plan
        .sentinel_steps
        .iter()
        .copied()
        .filter(|s| plan.carry_steps.contains(s))
        .collect();
    let mut offsets_csv = String::from("step,class,offset,share\n");
    let mut offsets_summary = String::new();
    let mut sums_csv = String::from("step,sum,n,acc\n");
    let mut sums_summary = String::new();
    let config = plan.cfg.tiny_config();
    let mut pooled = carry.clone();
    pooled.extend(nocarry.iter().copied());
    for &step in &sentinel_steps {
        let model = StreamCheckpoint::load_step(&plan.ckpt_dir, step)?.model(config.clone());
        for (class, pairs) in [("carry", &carry), ("nocarry", &nocarry)] {
            let hist = offset_histogram(&model, pairs, plan.cfg.p);
            for (off, &c) in hist.iter().enumerate() {
                if c > 0 {
                    let signed = off as i64;
                    let signed = if signed > plan.cfg.p as i64 / 2 {
                        signed - plan.cfg.p as i64
                    } else {
                        signed
                    };
                    offsets_csv.push_str(&format!(
                        "{},{},{},{}\n",
                        step,
                        class,
                        signed,
                        c as f32 / pairs.len() as f32
                    ));
                }
            }
            let top = top_offsets(&model, pairs, plan.cfg.p, 6);
            let top_s = top
                .iter()
                .map(|(o, f)| format!("{o:+}×{:.1}%", f * 100.0))
                .collect::<Vec<_>>()
                .join(", ");
            offsets_summary.push_str(&format!("step {step} {class}: top offsets [{top_s}]\n"));
        }
        let profile = sum_profile(&model, &pooled, plan.cfg.p);
        let mut runs: Vec<String> = Vec::new();
        let mut run_lo = None;
        for &(s, n, acc) in &profile {
            if acc >= 0.5 {
                if run_lo.is_none() {
                    run_lo = Some(s);
                }
            } else if let Some(lo) = run_lo.take() {
                runs.push(if lo == s - 1 {
                    format!("{lo}")
                } else {
                    format!("{lo}-{}", s - 1)
                });
            }
            sums_csv.push_str(&format!("{},{},{},{:.4}\n", step, s, n, acc));
        }
        if let Some(lo) = run_lo.take() {
            runs.push(format!("{lo}-{}", 2 * (plan.cfg.p - 1)));
        }
        sums_summary.push_str(&format!(
            "step {step}: sums (a+b) with accuracy ≥ 50%: {}\n",
            if runs.is_empty() {
                "none".to_string()
            } else {
                runs.join(", ")
            }
        ));
    }

    let mut summary = String::new();
    summary.push_str("# Transition inspection — grok-long\n\n");
    summary.push_str(&format!("config: {}\n\n", plan.cfg.one_line()));
    summary.push_str("## Carry localization\n\n");
    summary.push_str("Response-position argmax accuracy on fixed val probes:\n");
    summary.push_str(&format!(
        "{} carry, {} no-carry (probe seed {PROBE_SEED:#x}), per checkpoint:\n\n",
        carry.len(),
        nocarry.len()
    ));
    summary.push_str("| step | carry acc | no-carry acc |\n|---:|---:|---:|\n");
    for r in &carry_rows {
        summary.push_str(&format!(
            "| {} | {:.4} | {:.4} |\n",
            r.step, r.carry_acc, r.nocarry_acc
        ));
    }
    summary.push('\n');
    for (name, t) in [("10%", 0.10), ("50%", 0.50), ("90%", 0.90)] {
        match crossing(&carry_rows, t) {
            Some((prev, step)) => summary.push_str(&format!(
                "carry accuracy crosses {name} between steps {prev} and {step}\n"
            )),
            None => summary.push_str(&format!("carry accuracy never crosses {name}\n")),
        }
    }
    summary.push('\n');

    summary.push_str("## Layer localization\n\n");
    summary.push_str("Per-sublayer mean residual-stream L2 change between consecutive\ncheckpoints (share = fraction of total L2 change; scope = all positions):\n\n");
    for w in plan.layer_steps.windows(2) {
        let from = w[0];
        let to = w[1];
        let mut block: Vec<&DeltaRow> = delta_rows
            .iter()
            .filter(|r| r.from_step == from && r.to_step == to && r.scope == "all")
            .collect();
        block.sort_by(|x, y| y.share.partial_cmp(&x.share).unwrap());
        summary.push_str(&format!("### {from} → {to}\n\n"));
        summary.push_str("| site | abs L2 | rel L2 | share |\n|---|---:|---:|---:|\n");
        for r in block {
            summary.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} |\n",
                r.site, r.abs_delta, r.rel_delta, r.share
            ));
        }
        summary.push('\n');
    }

    summary.push_str("## Attention at the response position\n\n");
    summary.push_str("Attention probabilities over (a, b, '=') at the '=' position,\n");
    summary.push_str(&format!(
        "carry val probes ({}), per layer/head and step:\n\n",
        plan.attn_probe_n
    ));
    summary.push_str(
        "| step | layer | head | p(a) | p(b) | p(=) |\n|---:|---:|---:|---:|---:|---:|\n",
    );
    for r in &attn_rows {
        summary.push_str(&format!(
            "| {} | {} | {} | {:.4} | {:.4} | {:.4} |\n",
            r.step, r.layer, r.head, r.p_a, r.p_b, r.p_eq
        ));
    }
    summary.push('\n');
    summary.push_str("## Error offsets — what the plateau solution computes\n\n");
    summary.push_str(
        "Signed `(argmax − target) mod 97` offset distribution (top 6 per class):\n\n```\n",
    );
    summary.push_str(&offsets_summary);
    summary.push_str("```\n\n");
    summary.push_str("## Per-sum accuracy profile\n\n");
    summary.push_str("Accuracy as a function of `s = a + b` (pooled probes; contiguous sums\n");
    summary.push_str("with accuracy ≥ 50%):\n\n```\n");
    summary.push_str(&sums_summary);
    summary.push_str("```\n\n");

    Ok(InspectionOutput {
        carry: carry_csv(&carry_rows),
        layers: layers_csv(&delta_rows),
        attn: attn_csv(&attn_rows),
        offsets: offsets_csv,
        sums: sums_csv,
        summary,
    })
}

/// The replay gate: bit-equality of a regenerated chronology against the
/// recorded one — a mismatch is a determinism BUG and aborts loudly.
/// `None` on either side skips the gate (the summary says so).
pub fn replay_gate(
    recorded_csv: Option<&Path>,
    replay_csv: Option<&Path>,
) -> Result<String, String> {
    if let (Some(recorded), Some(replay)) = (recorded_csv, replay_csv) {
        let a = fs::read(recorded).map_err(|e| format!("read {}: {e}", recorded.display()))?;
        let b = fs::read(replay).map_err(|e| format!("read {}: {e}", replay.display()))?;
        if a == b {
            Ok(format!(
                "REPLAY GATE: PASS — {} and {} are byte-identical ({} bytes); the recorded \
                 trajectory is proven replayable at full scale from its config line.\n\n",
                recorded.display(),
                replay.display(),
                a.len()
            ))
        } else {
            Err(format!(
                "REPLAY GATE: FAIL — {} and {} differ. THIS IS A DETERMINISM BUG — stop and report it.",
                recorded.display(),
                replay.display()
            ))
        }
    } else {
        Ok(String::from(
            "REPLAY GATE: SKIPPED (no replay CSV supplied).\n\n",
        ))
    }
}

/// The `inspect` subcommand: the host-class gate first (the recorded run's
/// manifest must license a bit-class replay on THIS host — a fingerprint
/// mismatch or a missing/corrupt manifest fails closed unless the
/// band-class override is set), then the replay gate (bit-equality of the
/// regenerated chronology against the recorded one — a mismatch is a
/// determinism BUG and aborts loudly), then the plan, then the output
/// files.
pub fn write_outputs(
    plan: &InspectPlan,
    out_dir: &Path,
    recorded_csv: Option<&Path>,
    replay_csv: Option<&Path>,
    allow_host_mismatch: bool,
) -> Result<(), String> {
    let mut gate = String::from("REPLAY GATE: SKIPPED (no replay CSV supplied).\n\n");
    if let (Some(recorded), Some(replay)) = (recorded_csv, replay_csv) {
        // host-class gate: the manifest sits next to the recorded CSV
        // (the driver writes <stem>.manifest beside <stem>.csv at launch)
        let manifest_path = recorded.with_extension("manifest");
        let mut band_note = String::new();
        match dashi_model::manifest::RunManifest::load(&manifest_path) {
            Ok(m) => {
                if let Err(e) =
                    dashi_model::manifest::RunManifest::check_host_class(&m, allow_host_mismatch)
                {
                    return Err(format!("HOST-CLASS GATE: FAIL — {e}"));
                }
                if allow_host_mismatch
                    && m.fingerprint != dashi_data::fingerprint::host_class_fingerprint()
                {
                    band_note = format!(
                        " BAND-CLASS OVERRIDE: the recorded fingerprint {:#018x} does not match \
                         this host — this comparison is a band-class fact, not a bit-class fact.\n",
                        m.fingerprint
                    );
                }
            }
            Err(e) => {
                if allow_host_mismatch {
                    band_note = format!(
                        " BAND-CLASS OVERRIDE: the recorded run manifest could not be read \
                         ({e}) — provenance is incomplete, the comparison is band-class.\n"
                    );
                } else {
                    return Err(format!(
                        "HOST-CLASS GATE: FAIL — cannot read the recorded run manifest at {}: \
                         {e}. An incomplete manifest fails the replay gate by design (the BOM is \
                         functional, not documentary); re-run with --allow-host-mismatch to \
                         record this replay as band-class.",
                        manifest_path.display()
                    ));
                }
            }
        }

        let a = fs::read(recorded).map_err(|e| format!("read {}: {e}", recorded.display()))?;
        let b = fs::read(replay).map_err(|e| format!("read {}: {e}", replay.display()))?;
        if a == b {
            gate = format!(
                "REPLAY GATE: PASS — {} and {} are byte-identical ({} bytes); the recorded \
                 trajectory is proven replayable at full scale from its config line.\n{}\n",
                recorded.display(),
                replay.display(),
                a.len(),
                band_note.trim_end(),
            );
        } else {
            return Err(format!(
                "REPLAY GATE: FAIL — {} and {} differ. THIS IS A DETERMINISM BUG — stop and report it.",
                recorded.display(),
                replay.display()
            ));
        }
    }

    let out = run_plan(plan)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut summary = out.summary;
    summary.insert_str(
        summary.find("# Transition inspection").unwrap()
            + "# Transition inspection — grok-long\n\n".len(),
        &gate,
    );
    let write = |name: &str, text: &str| -> Result<(), String> {
        fs::write(out_dir.join(name), text)
            .map_err(|e| format!("write {}: {e}", out_dir.join(name).display()))
    };
    write("inspection-carry.csv", &out.carry)?;
    write("inspection-layers.csv", &out.layers)?;
    write("inspection-attn.csv", &out.attn)?;
    write("inspection-offsets.csv", &out.offsets)?;
    write("inspection-sums.csv", &out.sums)?;
    write("inspection-summary.md", &summary)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grokking::{run, GrokConfig, RunOutput};

    fn small_cfg() -> GrokConfig {
        GrokConfig {
            model: Default::default(),
            p: 13,
            train_frac: 0.4,
            split_seed: 0x5EED_5411,
            batch_seed: 0xBA7C_E5,
            model_seed: 0x900D,
            batch: 8,
            steps: 30,
            eval_every: 10,
            checkpoint_every: 10,
            resume_every: 10,
            eval_train_pairs: 20,
            eval_val_pairs: 20,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            lr: 1e-2,
            lr_schedule: Default::default(),
            lr_min: 1e-8,
            warmup_steps: 0,
            halve_every: 10,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            #[cfg(feature = "cutile")]
            gpu_offload: crate::grokking::OffloadMode::Off,
        }
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-inspect-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn probes_are_pure_val_only_disjoint_and_correctly_classified() {
        let cfg = GrokConfig::default();
        let carry = probe_pairs(&cfg, true, 200);
        let nocarry = probe_pairs(&cfg, false, 200);
        assert_eq!(carry.len(), 200);
        assert_eq!(nocarry.len(), 200);
        assert_eq!(carry, probe_pairs(&cfg, true, 200), "carry probe not pure");
        assert_eq!(
            nocarry,
            probe_pairs(&cfg, false, 200),
            "nocarry probe not pure"
        );
        assert!(carry.iter().all(|&(a, b)| is_carry(a, b, cfg.p)));
        assert!(nocarry.iter().all(|&(a, b)| !is_carry(a, b, cfg.p)));
        assert!(
            carry.iter().all(|&(a, b)| !pair_is_train(a, b, &cfg)),
            "train pair in carry probe"
        );
        assert!(
            nocarry.iter().all(|&(a, b)| !pair_is_train(a, b, &cfg)),
            "train pair in nocarry probe"
        );
        let set: HashSet<_> = carry.iter().chain(nocarry.iter()).collect();
        assert_eq!(set.len(), 400, "duplicate probe pair");
        let mixed = mixed_probe_pairs(&cfg, 10);
        assert_eq!(mixed.len(), 10);
        assert!(mixed[..5].iter().all(|&(a, b)| is_carry(a, b, cfg.p)));
        assert!(mixed[5..].iter().all(|&(a, b)| !is_carry(a, b, cfg.p)));
    }

    #[test]
    fn probe_draw_survives_a_tiny_prime() {
        let cfg = small_cfg();
        let carry = probe_pairs(&cfg, true, 500);
        assert!(!carry.is_empty(), "tiny prime yielded no carry probes");
        assert!(carry.iter().all(|&(a, b)| !pair_is_train(a, b, &cfg)));
    }

    #[test]
    fn stream_checkpoint_roundtrip_rejects_corruption() {
        let dir = scratch_dir("stream");
        let model = TinyModel::new(small_cfg().tiny_config());
        let params = model.params.data().to_vec();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&42u64.to_le_bytes());
        bytes.extend_from_slice(&(params.len() as u64).to_le_bytes());
        for &p in &params {
            bytes.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        let path = dir.join("step-000042.bin");
        fs::write(&path, &bytes).unwrap();
        let ck = StreamCheckpoint::load(&path).unwrap();
        assert_eq!(ck.step, 42);
        assert_eq!(ck.params.len(), params.len());
        for (a, b) in ck.params.iter().zip(&params) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // the rebuilt model forwards identically
        let tokens = [1u32, 2, 13, 3];
        assert_eq!(
            ck.model(small_cfg().tiny_config()).forward(&tokens),
            model.forward(&tokens)
        );

        // truncated
        let truncated = &bytes[..bytes.len() - 4];
        fs::write(dir.join("t.bin"), truncated).unwrap();
        assert!(StreamCheckpoint::load(&dir.join("t.bin")).is_err());
        // header-only
        fs::write(dir.join("h.bin"), &bytes[..15]).unwrap();
        assert!(StreamCheckpoint::load(&dir.join("h.bin")).is_err());
        // lying length
        let mut bad = bytes.clone();
        bad[8..16].copy_from_slice(&((params.len() + 1) as u64).to_le_bytes());
        fs::write(dir.join("b.bin"), &bad).unwrap();
        assert!(StreamCheckpoint::load(&dir.join("b.bin")).is_err());
        // step/filename mismatch
        fs::write(dir.join("step-000043.bin"), &bytes).unwrap();
        assert!(StreamCheckpoint::load_step(&dir, 43).is_err());
        assert!(StreamCheckpoint::load_step(&dir, 42).is_ok());
        // missing file
        assert!(StreamCheckpoint::load_step(&dir, 99).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The magic dispatch: a v2 stream (what new runs write) and a pre-v2
    /// `.bin` stream (the recorded fossil format) BOTH load through the
    /// same loader, in the same directory — the loaders gained a format
    /// arm; the recorded streams never need rewriting.
    #[test]
    fn stream_loader_dispatches_v2_and_bin_streams() {
        let dir = scratch_dir("dispatch");
        let stem = dir.join("run");
        let cfg = small_cfg();
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        run(&cfg, &mut out);
        let store = out.as_ref().unwrap().store_dir();
        drop(out);

        // the v2 arm: a real run's dense checkpoint
        let ck = StreamCheckpoint::load_step(&store, 30).unwrap();
        assert_eq!(ck.step, 30);
        assert!(ck.params.iter().all(|x| x.is_finite()));
        let model = ck.model(cfg.tiny_config());
        let logits = model.forward(&[1, 2, cfg.p, 3]);
        assert!(logits.iter().all(|x| x.is_finite()));

        // the .bin arm: a synthetic fossil-format file beside it
        let params: Vec<f32> = ck.params.iter().map(|x| x * 0.5).collect();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&7u64.to_le_bytes());
        bytes.extend_from_slice(&(params.len() as u64).to_le_bytes());
        for p in &params {
            bytes.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        fs::write(store.join("step-000007.bin"), &bytes).unwrap();
        let bin = StreamCheckpoint::load_step(&store, 7).unwrap();
        assert_eq!(bin.step, 7);
        for (a, b) in bin.params.iter().zip(&params) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // garbage under either name fails loudly, never panics
        fs::write(store.join("step-000009.bin"), b"garbage-not-a-checkpoint").unwrap();
        assert!(StreamCheckpoint::load_step(&store, 9).is_err());
        let mut bad_dshk = Vec::new();
        bad_dshk.extend_from_slice(b"DSHK");
        bad_dshk.extend_from_slice(&9u32.to_le_bytes());
        fs::write(store.join("step-000011.bin"), &bad_dshk).unwrap();
        assert!(StreamCheckpoint::load_step(&store, 11).is_err());
        assert!(StreamCheckpoint::load_step(&store, 999).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn carry_partition_matches_the_classifier() {
        for p in [13u32, 97] {
            for a in 0..p {
                for b in 0..p {
                    assert_eq!(is_carry(a, b, p), a + b >= p);
                }
            }
        }
    }

    #[test]
    fn crossing_finder_brackets_intervals() {
        let row = |step: u64, acc: f32| CarryRow {
            step,
            carry_acc: acc,
            carry_loss: 0.0,
            nocarry_acc: 0.0,
            nocarry_loss: 0.0,
        };
        let rows = vec![
            row(100, 0.01),
            row(200, 0.05),
            row(300, 0.55),
            row(400, 0.95),
        ];
        assert_eq!(crossing(&rows, 0.10), Some((200, 300)));
        assert_eq!(crossing(&rows, 0.50), Some((200, 300)));
        assert_eq!(crossing(&rows, 0.90), Some((300, 400)));
        assert_eq!(crossing(&rows, 0.99), None);
        let single = vec![row(100, 0.5)];
        assert_eq!(crossing(&single, 0.10), Some((100, 100)));
    }

    #[test]
    fn offset_histogram_and_top_offsets_are_well_formed() {
        let cfg = GrokConfig::default();
        let model = TinyModel::new(cfg.tiny_config());
        let pairs = probe_pairs(&cfg, true, 50);
        let hist = offset_histogram(&model, &pairs, cfg.p);
        assert_eq!(hist.len(), cfg.p as usize);
        assert_eq!(hist.iter().sum::<u32>(), 50);
        let again = offset_histogram(&model, &pairs, cfg.p);
        assert_eq!(hist, again, "histogram not deterministic");
        let top = top_offsets(&model, &pairs, cfg.p, 6);
        assert_eq!(top.len(), 6);
        assert!(top.windows(2).all(|w| w[0].1 >= w[1].1), "top-k not sorted");
        let total: f32 = top.iter().map(|(_, f)| f).sum();
        assert!(total <= 1.0 + 1e-6);
        // signed residues stay in (-p/2, p/2]
        assert!(top.iter().all(|&(o, _)| o.abs() <= (cfg.p as i32 + 1) / 2));
    }

    #[test]
    fn sum_profile_is_complete_and_deterministic() {
        let cfg = GrokConfig::default();
        let model = TinyModel::new(cfg.tiny_config());
        let pairs = mixed_probe_pairs(&cfg, 100);
        let profile = sum_profile(&model, &pairs, cfg.p);
        assert!(profile.len() <= (2 * (cfg.p - 1) + 1) as usize);
        assert_eq!(
            profile.iter().map(|&(_, n, _)| n).sum::<usize>(),
            pairs.len()
        );
        assert!(
            profile.windows(2).all(|w| w[0].0 < w[1].0),
            "sums not ascending/unique"
        );
        assert!(profile.iter().all(|&(s, _, _)| s <= 2 * (cfg.p - 1)));
        assert_eq!(profile, sum_profile(&model, &pairs, cfg.p));
        assert!(profile
            .iter()
            .all(|&(_, n, acc)| n > 0 && acc >= 0.0 && acc <= 1.0));
    }

    /// End-to-end on a tiny synthetic stream: the full plan runs, and TWO
    /// runs produce byte-identical outputs (the harness determinism gate).
    /// The stream is written by the REAL v2 RunOutput writer, so the
    /// loader consumes exactly the format the training run produces.
    #[test]
    fn full_plan_runs_and_is_bit_deterministic() {
        let dir = scratch_dir("plan");
        let stem = dir.join("run");
        let cfg = small_cfg();
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        run(&cfg, &mut out);
        let ckpt_dir = out.as_ref().unwrap().store_dir();
        assert!(ckpt_dir.is_dir());

        let mut plan = InspectPlan {
            cfg: cfg.clone(),
            ckpt_dir: ckpt_dir.clone(),
            carry_steps: vec![10, 20, 30],
            layer_steps: vec![10, 20, 30],
            attn_steps: vec![10, 30],
            carry_probe_n: 20,
            layer_probe_n: 8,
            attn_probe_n: 2,
            sentinel_steps: vec![10, 30],
        };
        let a = run_plan(&plan).unwrap();
        let b = run_plan(&plan).unwrap();
        assert_eq!(a.carry, b.carry);
        assert_eq!(a.layers, b.layers);
        assert_eq!(a.attn, b.attn);
        assert_eq!(a.offsets, b.offsets);
        assert_eq!(a.sums, b.sums);
        assert_eq!(a.summary, b.summary);
        assert!(a
            .carry
            .starts_with("step,carry_acc,carry_loss,nocarry_acc,nocarry_loss\n"));
        assert_eq!(a.carry.lines().count(), 4);
        assert!(a.layers.contains("l0.ffn"));
        assert!(a.attn.lines().count() > 2);
        assert!(a.offsets.starts_with("step,class,offset,share\n"));

        // write_outputs lands the files (and the replay-gate skip line)
        let out_dir = dir.join("results");
        write_outputs(&plan, &out_dir, None, None, false).unwrap();
        let summary = fs::read_to_string(out_dir.join("inspection-summary.md")).unwrap();
        assert!(summary.contains("REPLAY GATE: SKIPPED"));
        assert!(fs::read_to_string(out_dir.join("inspection-carry.csv")).unwrap() == a.carry);

        // the replay gate: identical files PASS (summary says so), differing
        // files FAIL loudly and write nothing. A valid manifest (same host)
        // sits beside the recorded CSV — the driver's launch-time BOM.
        fs::write(dir.join("recorded.csv"), "chronology").unwrap();
        fs::write(dir.join("same.csv"), "chronology").unwrap();
        fs::write(dir.join("diff.csv"), "chronologz").unwrap();
        dashi_model::manifest::RunManifest::new("synthetic", None)
            .payload("kind", "grok")
            .save_atomic(&dir.join("recorded.manifest"))
            .unwrap();
        let out2 = dir.join("results2");
        write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
            false,
        )
        .unwrap();
        assert!(fs::read_to_string(out2.join("inspection-summary.md"))
            .unwrap()
            .contains("REPLAY GATE: PASS"));
        let err = write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("diff.csv")),
            false,
        )
        .unwrap_err();
        assert!(err.contains("REPLAY GATE: FAIL"), "{err}");

        // the host-class gate fails closed on a fingerprint mismatch and on
        // missing provenance; the override downgrades to band-class and
        // SAYS SO in the summary
        let mut foreign = dashi_model::manifest::RunManifest::new("synthetic", None);
        foreign.fingerprint ^= 1;
        foreign.save_atomic(&dir.join("recorded.manifest")).unwrap();
        let err = write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
            false,
        )
        .unwrap_err();
        assert!(err.contains("HOST-CLASS GATE: FAIL"), "{err}");
        write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
            true,
        )
        .unwrap();
        let summary = fs::read_to_string(out2.join("inspection-summary.md")).unwrap();
        assert!(summary.contains("BAND-CLASS OVERRIDE"), "{summary}");
        assert!(summary.contains("REPLAY GATE: PASS"), "{summary}");

        fs::remove_file(dir.join("recorded.manifest")).unwrap();
        let err = write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
            false,
        )
        .unwrap_err();
        assert!(err.contains("HOST-CLASS GATE: FAIL"), "{err}");
        assert!(
            err.contains("incomplete manifest fails the replay gate"),
            "{err}"
        );
        write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
            true,
        )
        .unwrap();
        let summary = fs::read_to_string(out2.join("inspection-summary.md")).unwrap();
        assert!(summary.contains("BAND-CLASS OVERRIDE"), "{summary}");

        // a missing checkpoint fails loudly, never silently
        plan.carry_steps.push(999);
        assert!(run_plan(&plan).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
