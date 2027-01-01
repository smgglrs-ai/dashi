//! The Fourier-mode decomposition of the model's readout through the
//! grokking transition (the `fourier` subcommand) — the Nanda et al. 2023
//! progress-measure program applied to a fossil checkpoint stream.
//!
//! The object under study is the model's ANSWER WAVE: the response-position
//! logits over the `p` sum tokens, re-indexed by each probe's target —
//! `w(δ) = logit[(target + δ) mod p]` — so δ = 0 is the correct answer and
//! the ±40/±41 plateau signature lives directly in δ. Alignment is not a
//! cosmetic choice: per-probe |F_k| is invariant under circular shift of
//! the wave, and the ABSOLUTE-token average of a translation-covariant
//! answer function is flat — only the target-aligned average preserves the
//! wave shape the frequency analysis is about.
//!
//! Analyses per checkpoint (all pure functions of (recorded seeds,
//! checkpoint bytes); two runs produce byte-identical files):
//! 1. MODE SPECTRA — DFT of the probe-mean aligned wave (coherent) and the
//!    probe-mean per-probe power (incoherent): which frequencies carry the
//!    answer, and which change at the transition.
//! 2. PROGRESS MEASURES — restricted loss/accuracy under the best k-term
//!    Fourier reconstruction (global frequency ranking per checkpoint):
//!    does the effective complexity k* needed to explain the logits jump?
//! 3. ERROR MODES — DFT of the argmax-offset distribution: the frequency
//!    content of the error pattern itself.
//! 4. The mean aligned wave per checkpoint (the raw material of 1-3).
//!
//! The `ablate` subcommand (feat/fourier2) runs the bin ablation on the
//! same aligned waves: zero one Fourier bin per arm (the recorded k=40
//! ripple plus k=39/k=41 neighbor and mid-magnitude controls), reconstruct,
//! and measure what breaks — argmax accuracy, restricted CE, and the
//! ±40/±41 lobe mass of the error histogram.

use std::fs;
use std::path::{Path, PathBuf};

use dashi_model::tiny::TinyModel;

use crate::grokking::{encode, eval_subset, GrokConfig, RESPONSE_POS};
use crate::inspect::{mixed_probe_pairs, replay_gate, StreamCheckpoint};

/// The probe-set size for the readout analysis (the recorded-seed val
/// sample; 250 carry + 250 no-carry through `mixed_probe_pairs`).
pub const FOURIER_PROBE_N: usize = 500;

// ---------------------------------------------------------------------------
// The DFT over Z_p (odd p), hand-rolled f32, fixed reduction order
// ---------------------------------------------------------------------------

/// Twiddle tables for the length-p real-signal DFT: one angle per residue
/// j ∈ [0, p) with θ_j = 2πj/p — every product (k·s) mod p reuses a table
/// entry, so only p distinct libm calls happen and the analysis is
/// host-deterministic per the recording-host rule.
pub struct DftTable {
    p: usize,
    cos_tab: Vec<f32>,
    sin_tab: Vec<f32>,
}

impl DftTable {
    pub fn new(p: usize) -> Self {
        assert!(
            p >= 3 && p % 2 == 1,
            "the table assumes odd p (Z_p prime here)"
        );
        let mut cos_tab = Vec::with_capacity(p);
        let mut sin_tab = Vec::with_capacity(p);
        for j in 0..p {
            let theta = (2.0 * std::f32::consts::PI * j as f32) / p as f32;
            cos_tab.push(theta.cos());
            sin_tab.push(theta.sin());
        }
        DftTable {
            p,
            cos_tab,
            sin_tab,
        }
    }

    pub fn p(&self) -> usize {
        self.p
    }

    /// Independent bins for a real signal: k = 0..=p/2 (bin k and p−k are
    /// conjugates, so 49 bins at p = 97).
    pub fn bins(&self) -> usize {
        self.p / 2 + 1
    }

    /// F_k = Σ_s wave[s]·e^{−2πi(k·s mod p)/p} — s ascending, one f32
    /// accumulation per (re, im): the reduction order is the spec.
    pub fn analyze(&self, wave: &[f32]) -> Vec<(f32, f32)> {
        assert_eq!(wave.len(), self.p, "wave length must equal p");
        (0..self.bins())
            .map(|k| {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for s in 0..self.p {
                    let j = (k * s) % self.p;
                    re += wave[s] * self.cos_tab[j];
                    im -= wave[s] * self.sin_tab[j];
                }
                (re, im)
            })
            .collect()
    }

    /// Real-signal inverse restricted to `keep` (a set of bin indices, the
    /// accumulation order is the slice order): DC/p plus 2·Re(F_k·e^{+iθ})
    /// per kept bin. With all bins kept this is the round-trip inverse
    /// (equal to the input up to f32 rounding — gated by test).
    pub fn reconstruct(&self, bins: &[(f32, f32)], keep: &[usize]) -> Vec<f32> {
        assert_eq!(bins.len(), self.bins());
        let inv_p = 1.0f32 / self.p as f32;
        let mut out = vec![bins[0].0 * inv_p; self.p];
        for &k in keep {
            if k == 0 {
                continue;
            }
            let (re, im) = bins[k];
            let c = 2.0 * inv_p * re;
            let s = 2.0 * inv_p * im;
            for pos in 0..self.p {
                let j = (k * pos) % self.p;
                out[pos] += c * self.cos_tab[j] - s * self.sin_tab[j];
            }
        }
        out
    }
}

pub fn power(bins: &[(f32, f32)]) -> Vec<f32> {
    bins.iter().map(|&(re, im)| re * re + im * im).collect()
}

/// Bin indices sorted by power, descending, ties toward the lower bin —
/// the global best-k order shared by the progress ladder and the
/// ablation's best-k arms.
pub fn power_ranking(power: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..power.len()).collect();
    order.sort_by(|&x, &y| power[y].partial_cmp(&power[x]).unwrap().then(x.cmp(&y)));
    order
}

// ---------------------------------------------------------------------------
// Per-checkpoint analysis
// ---------------------------------------------------------------------------

/// One probe's aligned readout: the response-position logits over the p sum
/// tokens (the '=' token is excluded — it is never a target), re-indexed by
/// the probe's own target so index 0 is always the correct answer.
pub fn aligned_wave(model: &TinyModel, a: u32, b: u32, p: u32) -> Vec<f32> {
    let tokens = encode(a, b, p);
    let logits = model.forward(&tokens);
    let v = (p + 1) as usize;
    let row = &logits[RESPONSE_POS * v..RESPONSE_POS * v + p as usize];
    let target = tokens[RESPONSE_POS + 1] as usize;
    (0..p as usize)
        .map(|d| row[(target + d) % p as usize])
        .collect()
}

/// The full analysis of one checkpoint: everything the CSVs and the
/// summary need, computed in one pass over the probe set.
pub struct CheckpointFourier {
    pub step: u64,
    /// Probe-mean aligned wave (coherent average before any transform).
    pub mean_wave: Vec<f32>,
    /// DFT power of `mean_wave` per bin (the coherent spectrum).
    pub coh_power: Vec<f32>,
    /// Probe-mean per-probe DFT power per bin (the incoherent spectrum).
    pub incoh_power: Vec<f32>,
    /// Frequency ranking: bin indices by mean per-probe power, descending
    /// (ties broken toward the lower bin) — the global best-k order.
    pub ranking: Vec<usize>,
    /// (k, restricted loss, restricted accuracy) for k = 1..=bins.
    pub progress: Vec<(usize, f32, f32)>,
    /// Cross-entropy of the raw aligned wave over the p-token restricted
    /// distribution, probe-mean (the reference the k-ladder approaches).
    pub full_loss: f32,
    /// Canonical full-vocab CE and argmax accuracy on the probe set
    /// (the training-eval op order, via `eval_subset`).
    pub val_loss: f32,
    pub val_acc: f32,
    /// DFT magnitude of the normalized argmax-offset distribution.
    pub err_mag: Vec<f32>,
    /// The offset histogram itself (index = unsigned (argmax − target) mod p).
    pub offsets: Vec<u32>,
}

/// Cross-entropy of `wave` over its p entries at index 0 (the aligned
/// target): max, ascending-index exp-sum, `m + ln(sum) − wave[0]` — the
/// `eval_subset` op order on the restricted distribution.
fn restricted_ce(wave: &[f32]) -> f32 {
    let m = wave.iter().fold(f32::NEG_INFINITY, |acc, &x| acc.max(x));
    let mut sum = 0.0f32;
    for &x in wave {
        sum += (x - m).exp();
    }
    (m + sum.ln()) - wave[0]
}

/// Argmax index with the `eval_subset` tie convention (lowest index wins).
fn argmax_index(wave: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = wave[0];
    for (i, &x) in wave.iter().enumerate().skip(1) {
        if x > best_v {
            best = i;
            best_v = x;
        }
    }
    best
}

fn argmax0(wave: &[f32]) -> bool {
    argmax_index(wave) == 0
}

pub fn analyze_checkpoint(
    step: u64,
    model: &TinyModel,
    pairs: &[(u32, u32)],
    p: u32,
) -> CheckpointFourier {
    let table = DftTable::new(p as usize);
    let bins = table.bins();
    let n = pairs.len();

    let mut mean_wave = vec![0.0f32; p as usize];
    let mut incoh_power = vec![0.0f32; bins];
    let mut full_loss_sum = 0.0f32;
    let mut hist = vec![0u32; p as usize];
    let mut all_bins: Vec<Vec<(f32, f32)>> = Vec::with_capacity(n);

    for &(a, b) in pairs {
        let wave = aligned_wave(model, a, b, p);
        for (acc, &x) in mean_wave.iter_mut().zip(&wave) {
            *acc += x;
        }
        full_loss_sum += restricted_ce(&wave);
        hist[argmax_index(&wave)] += 1;
        let probe_bins = table.analyze(&wave);
        let pw = power(&probe_bins);
        for (acc, &x) in incoh_power.iter_mut().zip(&pw) {
            *acc += x;
        }
        all_bins.push(probe_bins);
    }
    for x in mean_wave.iter_mut() {
        *x /= n as f32;
    }
    for x in incoh_power.iter_mut() {
        *x /= n as f32;
    }

    let ranking = power_ranking(&incoh_power);

    let mut progress = Vec::with_capacity(bins);
    for k in 1..=bins {
        let keep = &ranking[..k];
        let mut loss_sum = 0.0f32;
        let mut correct = 0usize;
        for bins_p in &all_bins {
            let rec = table.reconstruct(bins_p, keep);
            loss_sum += restricted_ce(&rec);
            if argmax0(&rec) {
                correct += 1;
            }
        }
        progress.push((k, loss_sum / n as f32, correct as f32 / n as f32));
    }

    let (val_loss, val_acc) = eval_subset(model, pairs, p);

    let hist_wave: Vec<f32> = hist.iter().map(|&c| c as f32 / n as f32).collect();
    let err_mag = table
        .analyze(&hist_wave)
        .iter()
        .map(|&(re, im)| (re * re + im * im).sqrt())
        .collect();
    let coh_power = power(&table.analyze(&mean_wave));

    CheckpointFourier {
        step,
        mean_wave,
        coh_power,
        incoh_power,
        ranking,
        progress,
        full_loss: full_loss_sum / n as f32,
        val_loss,
        val_acc,
        err_mag,
        offsets: hist,
    }
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

/// Every knob that can change an output byte.
#[derive(Debug, Clone)]
pub struct FourierPlan {
    pub cfg: GrokConfig,
    pub ckpt_dir: PathBuf,
    pub steps: Vec<u64>,
    pub probe_n: usize,
}

impl FourierPlan {
    /// The grok-long readout decomposition: the recorded config (wd = 0.1)
    /// against the fossil stream — pre-window references 2k/10k/20k plus
    /// every 500 steps across 30k..50k.
    pub fn grok_long(ckpt_dir: impl Into<PathBuf>) -> Self {
        let mut cfg = GrokConfig::default();
        cfg.weight_decay = 0.1;
        cfg.steps = 60_000;
        let mut steps = vec![2000, 10000, 20000];
        steps.extend((60..=100).map(|i| i as u64 * 500));
        FourierPlan {
            cfg,
            ckpt_dir: ckpt_dir.into(),
            steps,
            probe_n: FOURIER_PROBE_N,
        }
    }
}

pub struct FourierOutput {
    pub modes: String,
    pub error_modes: String,
    pub progress: String,
    pub waves: String,
    pub summary: String,
}

/// Smallest k in the ladder whose restricted loss is within `tol` of the
/// full loss (the effective-complexity measure; k = bins when never met).
pub fn k_star(ckpt: &CheckpointFourier, tol: f32) -> usize {
    ckpt.progress
        .iter()
        .find(|&&(_, l, _)| l <= ckpt.full_loss + tol)
        .map(|&(k, _, _)| k)
        .unwrap_or_else(|| ckpt.progress.last().map(|&(k, _, _)| k).unwrap_or(0))
}

pub fn run_plan(plan: &FourierPlan) -> Result<FourierOutput, String> {
    let pairs = mixed_probe_pairs(&plan.cfg, plan.probe_n);
    if pairs.len() != plan.probe_n {
        return Err(format!(
            "probe draw returned {} pairs, expected {}",
            pairs.len(),
            plan.probe_n
        ));
    }
    let config = plan.cfg.tiny_config();
    let mut ckpts = Vec::with_capacity(plan.steps.len());
    for &step in &plan.steps {
        let model = StreamCheckpoint::load_step(&plan.ckpt_dir, step)?.model(config.clone());
        ckpts.push(analyze_checkpoint(step, &model, &pairs, plan.cfg.p));
    }

    let mut modes = String::from("step,kind,k,power\n");
    let mut error_modes = String::from("step,k,mag\n");
    let mut progress = String::from("step,k,rest_loss,rest_acc,full_loss\n");
    let mut waves = String::from("step,delta,offset,mean_logit\n");
    for c in &ckpts {
        for (kind, spec) in [("coh", &c.coh_power), ("incoh", &c.incoh_power)] {
            for (k, &pw) in spec.iter().enumerate() {
                modes.push_str(&format!("{},{},{},{:.6}\n", c.step, kind, k, pw));
            }
        }
        for (k, &m) in c.err_mag.iter().enumerate() {
            error_modes.push_str(&format!("{},{},{:.6}\n", c.step, k, m));
        }
        for &(k, l, acc) in &c.progress {
            progress.push_str(&format!(
                "{},{},{:.6},{:.6},{:.6}\n",
                c.step, k, l, acc, c.full_loss
            ));
        }
        for (d, &w) in c.mean_wave.iter().enumerate() {
            let signed = d as i64;
            let signed = if signed > plan.cfg.p as i64 / 2 {
                signed - plan.cfg.p as i64
            } else {
                signed
            };
            waves.push_str(&format!("{},{},{},{:.6}\n", c.step, d, signed, w));
        }
    }

    let mut summary = String::new();
    summary.push_str("# Fourier decomposition — grok-long readout\n\n");
    summary.push_str(&format!("config: {}\n\n", plan.cfg.one_line()));
    summary.push_str(&format!(
        "Probe set: {} val pairs (probe seed {:#x}, {} carry + {} no-carry), answer wave =\n\
         response-position logits over the {} sum tokens, aligned by each probe's target\n\
         (delta = 0 is the correct answer; the '=' token is excluded).\n\n",
        pairs.len(),
        crate::inspect::PROBE_SEED,
        pairs.len() / 2,
        pairs.len() - pairs.len() / 2,
        plan.cfg.p
    ));

    summary.push_str("## Per-checkpoint overview\n\n");
    summary.push_str(
        "| step | val CE | val acc | rest CE (p-tok) | k* @+0.05 | k* @+0.25 | top modes (incoh) |\n\
         |---:|---:|---:|---:|---:|---:|---|\n",
    );
    for c in &ckpts {
        let top: Vec<String> = c.ranking[..5]
            .iter()
            .map(|&k| format!("k{}:{:.1}", k, c.incoh_power[k]))
            .collect();
        summary.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {} | {} | {} |\n",
            c.step,
            c.val_loss,
            c.val_acc,
            c.full_loss,
            k_star(c, 0.05),
            k_star(c, 0.25),
            top.join(", ")
        ));
    }
    summary.push('\n');

    if plan.cfg.p == 97 {
        summary.push_str("## The ±40/±41 signature in frequency space\n\n");
        summary.push_str(
            "Incoherent power at the aliasing-candidate bins and their neighbors, per checkpoint:\n\n\
             | step | k=39 | k=40 | k=41 | k=42 | k=1 | k=2 | sum k>=30 |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for c in &ckpts {
            let hi: f32 = c.incoh_power[30..].iter().sum();
            summary.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                c.step,
                c.incoh_power[39],
                c.incoh_power[40],
                c.incoh_power[41],
                c.incoh_power[42],
                c.incoh_power[1],
                c.incoh_power[2],
                hi
            ));
        }
        summary.push('\n');
    }
    summary.push_str("Error-offset modes (DFT magnitude of the argmax-offset distribution),\n");
    summary.push_str("top 5 non-DC bins per checkpoint:\n\n```\n");
    for c in &ckpts {
        let mut order: Vec<usize> = (1..c.err_mag.len()).collect();
        order.sort_by(|&x, &y| {
            c.err_mag[y]
                .partial_cmp(&c.err_mag[x])
                .unwrap()
                .then(x.cmp(&y))
        });
        let top: Vec<String> = order[..5]
            .iter()
            .map(|&k| format!("k{}:{:.4}", k, c.err_mag[k]))
            .collect();
        let total: u32 = c.offsets.iter().sum();
        let lobes: u32 = if plan.cfg.p == 97 {
            c.offsets[40] + c.offsets[41] + c.offsets[56] + c.offsets[57]
        } else {
            0
        };
        summary.push_str(&format!(
            "step {}: [{}] | mass at ±40/±41: {:.3}\n",
            c.step,
            top.join(", "),
            lobes as f32 / total.max(1) as f32
        ));
    }
    summary.push_str("```\n\n");

    Ok(FourierOutput {
        modes,
        error_modes,
        progress,
        waves,
        summary,
    })
}

/// The `fourier` subcommand: the replay gate first (bit-equality of the
/// regenerated chronology against the recorded one), then the plan, then
/// the output files.
pub fn write_outputs(
    plan: &FourierPlan,
    out_dir: &Path,
    recorded_csv: Option<&Path>,
    replay_csv: Option<&Path>,
) -> Result<(), String> {
    let gate = replay_gate(recorded_csv, replay_csv)?;
    let out = run_plan(plan)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut summary = out.summary;
    summary.insert_str(
        summary.find("# Fourier decomposition").unwrap()
            + "# Fourier decomposition — grok-long readout\n\n".len(),
        &gate,
    );
    let write = |name: &str, text: &str| -> Result<(), String> {
        fs::write(out_dir.join(name), text)
            .map_err(|e| format!("write {}: {e}", out_dir.join(name).display()))
    };
    write("fourier-modes.csv", &out.modes)?;
    write("fourier-error-modes.csv", &out.error_modes)?;
    write("fourier-progress.csv", &out.progress)?;
    write("fourier-waves.csv", &out.waves)?;
    write("fourier-summary.md", &summary)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The bin ablation (feat/fourier2): is the k=40 ripple load-bearing for
// the plateau's error pattern, and is it coupled to the ±40/±41 lobes?
// ---------------------------------------------------------------------------

/// The ablation checkpoints: plateau 20k/30k/37.5k plus the 45k
/// post-transition null control (the ripple is gone there — ablating it
/// should be a near-no-op).
pub const ABLATION_STEPS: [u64; 4] = [20_000, 30_000, 37_500, 45_000];

/// Every knob that can change an output byte.
#[derive(Debug, Clone)]
pub struct AblationPlan {
    pub cfg: GrokConfig,
    pub ckpt_dir: PathBuf,
    pub steps: Vec<u64>,
    /// Bins zeroed one at a time (the recorded ripple k=40 plus controls).
    pub targets: Vec<usize>,
    pub probe_n: usize,
}

impl AblationPlan {
    /// The grok-long bin-40 ablation: the recorded config against the
    /// fossil stream, zeroing k=40 with the k=39/k=41 neighbors and a
    /// deterministic mid-magnitude control bin.
    pub fn grok_long(ckpt_dir: impl Into<PathBuf>) -> Self {
        let mut cfg = GrokConfig::default();
        cfg.weight_decay = 0.1;
        cfg.steps = 60_000;
        AblationPlan {
            cfg,
            ckpt_dir: ckpt_dir.into(),
            steps: ABLATION_STEPS.to_vec(),
            targets: vec![39, 40, 41],
            probe_n: FOURIER_PROBE_N,
        }
    }
}

pub struct AblationOutput {
    pub table: String,
    pub offsets: String,
    pub summary: String,
}

/// The deterministic control bin: the median-incoherent-power bin among
/// k = 1..bins−1 excluding the ablation targets, ties toward the lower
/// bin — the fixed stand-in for "a random mid-magnitude bin" (a pure
/// function of the checkpoint's spectrum).
fn control_bin(power: &[f32], exclude: &[usize]) -> usize {
    let mut cands: Vec<usize> = (1..power.len()).filter(|k| !exclude.contains(k)).collect();
    assert!(!cands.is_empty(), "no candidate control bin");
    cands.sort_by(|&x, &y| power[x].partial_cmp(&power[y]).unwrap().then(x.cmp(&y)));
    cands[(cands.len() - 1) / 2]
}

fn keep_all_except(bins: usize, target: usize) -> Vec<usize> {
    (0..bins).filter(|&k| k != target).collect()
}

/// The first `k` entries of `ranking` with `target` skipped — the best-k
/// projection at FIXED k with the target bin excluded (when the target is
/// not in the top k this degenerates to the plain top-k, which is itself
/// the informative control).
fn keep_best_excluding(ranking: &[usize], k: usize, target: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(k.min(ranking.len()));
    for &b in ranking {
        if b == target {
            continue;
        }
        out.push(b);
        if out.len() == k {
            break;
        }
    }
    out
}

struct ArmStats {
    acc: f32,
    ce: f32,
    hist: Vec<u32>,
}

/// Restricted CE + argmax accuracy + offset histogram of the
/// reconstruction that keeps exactly `keep` (the ablation arithmetic:
/// zeroing a bin IS excluding it from the keep set — gated bitwise by
/// test).
fn arm_stats(table: &DftTable, all_bins: &[Vec<(f32, f32)>], keep: &[usize]) -> ArmStats {
    let mut ce = 0.0f32;
    let mut correct = 0usize;
    let mut hist = vec![0u32; table.p()];
    for bins_p in all_bins {
        let rec = table.reconstruct(bins_p, keep);
        ce += restricted_ce(&rec);
        let am = argmax_index(&rec);
        if am == 0 {
            correct += 1;
        }
        hist[am] += 1;
    }
    let n = all_bins.len() as f32;
    ArmStats {
        acc: correct as f32 / n,
        ce: ce / n,
        hist,
    }
}

/// The argmax-error mass at the ±40/±41 lobes of the offset histogram
/// (0 outside p = 97 — the recorded signature is p-specific).
fn lobe_mass(hist: &[u32], p: usize) -> f32 {
    if p != 97 {
        return 0.0;
    }
    let total: u32 = hist.iter().sum();
    (hist[40] + hist[41] + hist[56] + hist[57]) as f32 / total.max(1) as f32
}

const NO_TARGET: usize = usize::MAX;

pub fn run_ablation(plan: &AblationPlan) -> Result<AblationOutput, String> {
    let pairs = mixed_probe_pairs(&plan.cfg, plan.probe_n);
    if pairs.len() != plan.probe_n {
        return Err(format!(
            "probe draw returned {} pairs, expected {}",
            pairs.len(),
            plan.probe_n
        ));
    }
    let p = plan.cfg.p as usize;
    let table = DftTable::new(p);
    let bins = table.bins();
    for &t in &plan.targets {
        if t >= bins {
            return Err(format!(
                "ablation target k={t} is not a bin of p={p} (bins are 0..={})",
                bins - 1
            ));
        }
    }
    let config = plan.cfg.tiny_config();

    struct StepArms {
        step: u64,
        ctrl: usize,
        rank_of_target: Vec<Option<usize>>,
        raw: ArmStats,
        rows: Vec<(&'static str, usize, ArmStats)>,
    }
    let mut out_steps = Vec::with_capacity(plan.steps.len());
    for &step in &plan.steps {
        let model = StreamCheckpoint::load_step(&plan.ckpt_dir, step)?.model(config.clone());
        let mut all_bins: Vec<Vec<(f32, f32)>> = Vec::with_capacity(pairs.len());
        let mut incoh = vec![0.0f32; bins];
        let mut raw_ce = 0.0f32;
        let mut raw_correct = 0usize;
        let mut raw_hist = vec![0u32; p];
        for &(a, b) in &pairs {
            let wave = aligned_wave(&model, a, b, plan.cfg.p);
            raw_ce += restricted_ce(&wave);
            let am = argmax_index(&wave);
            if am == 0 {
                raw_correct += 1;
            }
            raw_hist[am] += 1;
            let pb = table.analyze(&wave);
            let pw = power(&pb);
            for (acc, &x) in incoh.iter_mut().zip(&pw) {
                *acc += x;
            }
            all_bins.push(pb);
        }
        let n = pairs.len() as f32;
        for x in incoh.iter_mut() {
            *x /= n;
        }
        let ranking = power_ranking(&incoh);
        let ctrl = control_bin(&incoh, &plan.targets);
        let rank_of_target = plan
            .targets
            .iter()
            .map(|&t| ranking.iter().position(|&k| k == t))
            .collect();
        let all: Vec<usize> = (0..bins).collect();
        let best: Vec<usize> = ranking[..10.min(bins)].to_vec();

        let mut rows = Vec::new();
        rows.push(("full", NO_TARGET, arm_stats(&table, &all_bins, &all)));
        for &t in plan.targets.iter().chain(std::iter::once(&ctrl)) {
            rows.push((
                "drop",
                t,
                arm_stats(&table, &all_bins, &keep_all_except(bins, t)),
            ));
        }
        rows.push(("best10", NO_TARGET, arm_stats(&table, &all_bins, &best)));
        for &t in plan.targets.iter().chain(std::iter::once(&ctrl)) {
            rows.push((
                "best10drop",
                t,
                arm_stats(
                    &table,
                    &all_bins,
                    &keep_best_excluding(&ranking, 10.min(bins), t),
                ),
            ));
        }
        out_steps.push(StepArms {
            step,
            ctrl,
            rank_of_target,
            raw: ArmStats {
                acc: raw_correct as f32 / n,
                ce: raw_ce / n,
                hist: raw_hist,
            },
            rows,
        });
    }

    let mut table_csv = String::from("step,mode,target,rest_acc,rest_ce,lobe_mass\n");
    let mut offsets = String::from("step,mode,target,offset,share\n");
    let target_label = |t: usize| {
        if t == NO_TARGET {
            "none".to_string()
        } else {
            t.to_string()
        }
    };
    for s in &out_steps {
        table_csv.push_str(&format!(
            "{},model,none,{:.6},{:.6},{:.6}\n",
            s.step,
            s.raw.acc,
            s.raw.ce,
            lobe_mass(&s.raw.hist, p)
        ));
        for &(mode, target, ref st) in &s.rows {
            table_csv.push_str(&format!(
                "{},{},{},{:.6},{:.6},{:.6}\n",
                s.step,
                mode,
                target_label(target),
                st.acc,
                st.ce,
                lobe_mass(&st.hist, p)
            ));
        }
        let hist_rows: Vec<(String, &ArmStats)> =
            std::iter::once((String::from("model:none"), &s.raw))
                .chain(
                    s.rows
                        .iter()
                        .filter(|(mode, _, _)| *mode == "full" || *mode == "drop")
                        .map(|(mode, target, st)| {
                            (format!("{mode}:{}", target_label(*target)), st)
                        }),
                )
                .collect();
        for (tag, st) in &hist_rows {
            let (mode, target) = tag.split_once(':').unwrap();
            for (off, &c) in st.hist.iter().enumerate() {
                if c > 0 {
                    let signed = off as i64;
                    let signed = if signed > plan.cfg.p as i64 / 2 {
                        signed - plan.cfg.p as i64
                    } else {
                        signed
                    };
                    offsets.push_str(&format!(
                        "{},{},{},{},{:.6}\n",
                        s.step,
                        mode,
                        target,
                        signed,
                        c as f32 / plan.probe_n as f32
                    ));
                }
            }
        }
    }

    let mut summary = String::new();
    summary.push_str("# Bin-40 ablation — grok-long readout\n\n");
    summary.push_str(&format!("config: {}\n\n", plan.cfg.one_line()));
    summary.push_str(&format!(
        "Probe set: {} val pairs (probe seed {:#x}), the fourier round's own draw; arms per \
         checkpoint:\n\
          `model` = the raw aligned wave; `full` = all-bin reconstruction (the round-trip \
          baseline);\n\
          `drop<K>` = every bin except K; `best10` = the checkpoint's globally best 10 bins; \
          `best10drop<K>` = the\n\
          best 10 bins with K excluded. The control bin is the median-incoherent-power bin \
          among k=1..{}\n\
          excluding the targets (per checkpoint, stated below). Lobe mass = argmax-error mass \
          at offsets ±40/±41.\n\n",
        pairs.len(),
        crate::inspect::PROBE_SEED,
        bins - 1,
    ));
    for s in out_steps.iter() {
        summary.push_str(&format!("## Step {}\n\n", s.step));
        summary.push_str(&format!("control bin: k={}\n\n", s.ctrl));
        summary.push_str("incoherent power at the target bins and their neighbors");
        for (ti, &t) in plan.targets.iter().enumerate() {
            let rank = s.rank_of_target[ti].map(|r| r + 1).unwrap_or(bins);
            summary.push_str(&format!("; k={t}: rank {rank} of {bins}"));
        }
        summary.push_str("\n\n");
        summary.push_str(
            "| mode | target | acc | Δacc | rest CE | ΔCE | lobe mass | Δlobe |\n\
             |---|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        let mut full_acc = 0.0;
        let mut full_ce = 0.0;
        let mut full_lobe = 0.0;
        let mut best_acc = 0.0;
        let mut best_ce = 0.0;
        let mut best_lobe = 0.0;
        for &(mode, _, ref st) in &s.rows {
            if mode == "full" {
                full_acc = st.acc;
                full_ce = st.ce;
                full_lobe = lobe_mass(&st.hist, p);
            }
            if mode == "best10" {
                best_acc = st.acc;
                best_ce = st.ce;
                best_lobe = lobe_mass(&st.hist, p);
            }
        }
        summary.push_str(&format!(
            "| model | none | {:.4} | | {:.4} | | {:.4} | |\n",
            s.raw.acc,
            s.raw.ce,
            lobe_mass(&s.raw.hist, p)
        ));
        for &(mode, target, ref st) in &s.rows {
            let (b_acc, b_ce, b_lobe) = match mode {
                "full" | "best10" => (s.raw.acc, s.raw.ce, lobe_mass(&s.raw.hist, p)),
                "drop" => (full_acc, full_ce, full_lobe),
                _ => (best_acc, best_ce, best_lobe),
            };
            let lobe = lobe_mass(&st.hist, p);
            summary.push_str(&format!(
                "| {} | {} | {:.4} | {:+.4} | {:.4} | {:+.4} | {:.4} | {:+.4} |\n",
                mode,
                target_label(target),
                st.acc,
                st.acc - b_acc,
                st.ce,
                st.ce - b_ce,
                lobe,
                lobe - b_lobe
            ));
        }
        summary.push('\n');
    }

    Ok(AblationOutput {
        table: table_csv,
        offsets,
        summary,
    })
}

/// The `ablate` subcommand: the replay gate first (shared with the
/// fourier round), then the plan, then the output files.
pub fn write_ablation_outputs(
    plan: &AblationPlan,
    out_dir: &Path,
    recorded_csv: Option<&Path>,
    replay_csv: Option<&Path>,
) -> Result<(), String> {
    let gate = replay_gate(recorded_csv, replay_csv)?;
    let out = run_ablation(plan)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut summary = out.summary;
    summary.insert_str(
        summary.find("# Bin-40 ablation").unwrap()
            + "# Bin-40 ablation — grok-long readout\n\n".len(),
        &gate,
    );
    let write = |name: &str, text: &str| -> Result<(), String> {
        fs::write(out_dir.join(name), text)
            .map_err(|e| format!("write {}: {e}", out_dir.join(name).display()))
    };
    write("bin40-ablation.csv", &out.table)?;
    write("bin40-ablation-offsets.csv", &out.offsets)?;
    write("bin40-ablation-summary.md", &summary)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grokking::{run, GrokConfig, ModelKind, RunOutput, SchedKind};
    use crate::inspect::offset_histogram;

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
            checkpoint_every: 10,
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
            gpu_offload: crate::grokking::OffloadMode::Off,
        }
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-fourier-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dft_pure_frequency_lands_in_one_bin_pair() {
        for p in [13usize, 97] {
            let t = DftTable::new(p);
            for k0 in [1usize, 5, 40 % (p / 2 + 1)] {
                let wave: Vec<f32> = (0..p)
                    .map(|s| ((2.0 * std::f32::consts::PI * (k0 * s % p) as f32) / p as f32).cos())
                    .collect();
                let bins = t.analyze(&wave);
                for (k, &(re, im)) in bins.iter().enumerate() {
                    let expect = if k == k0 { p as f32 / 2.0 } else { 0.0 };
                    assert!(
                        (re - expect).abs() < 1e-3 && im.abs() < 1e-3,
                        "p={p} k0={k0}: bin {k} = ({re}, {im}), expected ({expect}, 0)"
                    );
                }
            }
        }
    }

    #[test]
    fn dft_dc_bin_is_the_sum() {
        let t = DftTable::new(13);
        let wave = vec![3.5f32; 13];
        let bins = t.analyze(&wave);
        assert!((bins[0].0 - 13.0 * 3.5).abs() < 1e-4);
        assert!(bins[0].1.abs() < 1e-4);
        for &(re, im) in &bins[1..] {
            assert!(re.abs() < 1e-4 && im.abs() < 1e-4);
        }
    }

    #[test]
    fn parseval_identity_holds_in_f32() {
        for p in [13usize, 97] {
            let t = DftTable::new(p);
            let wave: Vec<f32> = (0..p)
                .map(|s| ((s * s % 97) as f32).sin() + 0.25 * s as f32)
                .collect();
            let bins = t.analyze(&wave);
            let time_energy: f32 = wave.iter().map(|x| x * x).sum();
            let freq_energy = bins[0].0 * bins[0].0
                + 2.0
                    * bins[1..]
                        .iter()
                        .map(|&(re, im)| re * re + im * im)
                        .sum::<f32>();
            assert!(
                ((time_energy - freq_energy / p as f32) / time_energy).abs() < 1e-4,
                "p={p}: time {time_energy} vs freq/p {}",
                freq_energy / p as f32
            );
        }
    }

    #[test]
    fn full_reconstruction_round_trips_within_f32_tolerance() {
        let t = DftTable::new(13);
        let wave: Vec<f32> = (0..13)
            .map(|s| ((s as f32) * 0.7).sin() * 4.0 - 1.0)
            .collect();
        let bins = t.analyze(&wave);
        let all: Vec<usize> = (0..t.bins()).collect();
        let rec = t.reconstruct(&bins, &all);
        for (a, b) in wave.iter().zip(&rec) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn restricted_ce_and_argmax_match_reference_semantics() {
        // flat wave -> ln(p); peaked wave -> ~0; argmax tie keeps index 0
        let flat = vec![1.0f32; 97];
        assert!((restricted_ce(&flat) - 97f32.ln()).abs() < 1e-4);
        let mut peaked = vec![0.0f32; 97];
        peaked[0] = 20.0;
        assert!(restricted_ce(&peaked) < 1e-4);
        assert!(argmax0(&peaked));
        assert!(argmax0(&flat), "all-ties argmax must keep index 0");
        let mut wrong = vec![0.0f32; 97];
        wrong[5] = 10.0;
        assert!(!argmax0(&wrong));
        assert!(restricted_ce(&wrong) > 9.0);
    }

    #[test]
    fn aligned_wave_offset_histogram_matches_the_inspection_harness() {
        let cfg = GrokConfig::default();
        let model = dashi_model::tiny::TinyModel::new(cfg.tiny_config());
        let pairs = mixed_probe_pairs(&cfg, 40);
        // the fourier offset histogram must equal inspect::offset_histogram
        let mut hist = vec![0u32; cfg.p as usize];
        for &(a, b) in &pairs {
            let wave = aligned_wave(&model, a, b, cfg.p);
            hist[argmax_index(&wave)] += 1;
        }
        assert_eq!(hist, offset_histogram(&model, &pairs, cfg.p));
    }

    #[test]
    fn analyze_checkpoint_is_well_formed() {
        let cfg = GrokConfig::default();
        let model = dashi_model::tiny::TinyModel::new(cfg.tiny_config());
        let pairs = mixed_probe_pairs(&cfg, 32);
        let c = analyze_checkpoint(42, &model, &pairs, cfg.p);
        assert_eq!(c.mean_wave.len(), cfg.p as usize);
        assert_eq!(c.coh_power.len(), cfg.p as usize / 2 + 1);
        assert_eq!(c.incoh_power.len(), cfg.p as usize / 2 + 1);
        assert_eq!(c.ranking.len(), cfg.p as usize / 2 + 1);
        assert_eq!(c.progress.len(), cfg.p as usize / 2 + 1);
        // ranking is a permutation of the bins, sorted by power desc
        let mut sorted = c.ranking.clone();
        sorted.sort();
        assert_eq!(sorted, (0..cfg.p as usize / 2 + 1).collect::<Vec<_>>());
        assert!(c
            .ranking
            .windows(2)
            .all(|w| c.incoh_power[w[0]] >= c.incoh_power[w[1]]));
        // restricted loss at full k reproduces the raw restricted CE
        let (k_last, l_last, _) = *c.progress.last().unwrap();
        assert_eq!(k_last, cfg.p as usize / 2 + 1);
        assert!(
            (l_last - c.full_loss).abs() < 0.05,
            "{l_last} vs {}",
            c.full_loss
        );
        // an untrained model is at chance: CE near ln(p) and beyond +0.25 never
        assert!(c.full_loss > ((cfg.p + 1) as f32).ln() - 1.0);
        // the offset distribution sums to the probe count
        assert_eq!(c.offsets.iter().sum::<u32>(), pairs.len() as u32);
        // error-mode DC magnitude: |E_0| = 1 (a normalized distribution)
        assert!((c.err_mag[0] - 1.0).abs() < 1e-5);
        // k* is within the ladder and monotone in the tolerance
        assert!(k_star(&c, 0.05) >= k_star(&c, 0.25));
        assert!(k_star(&c, 0.05) <= cfg.p as usize / 2 + 1);
    }

    /// End-to-end on a tiny synthetic stream: the plan runs, TWO runs
    /// produce byte-identical outputs (the harness determinism gate), and
    /// the stream loader fails loudly on a missing checkpoint.
    #[test]
    fn full_plan_runs_and_is_bit_deterministic() {
        let dir = scratch_dir("plan");
        let stem = dir.join("run");
        let cfg = small_cfg();
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        run(&cfg, &mut out);
        let ckpt_dir = out.as_ref().unwrap().store_dir();
        assert!(ckpt_dir.is_dir());

        let plan = FourierPlan {
            cfg: cfg.clone(),
            ckpt_dir: ckpt_dir.clone(),
            steps: vec![10, 20, 30],
            probe_n: 16,
        };
        let a = run_plan(&plan).unwrap();
        let b = run_plan(&plan).unwrap();
        assert_eq!(a.modes, b.modes);
        assert_eq!(a.error_modes, b.error_modes);
        assert_eq!(a.progress, b.progress);
        assert_eq!(a.waves, b.waves);
        assert_eq!(a.summary, b.summary);
        assert!(a.modes.starts_with("step,kind,k,power\n"));
        assert!(a.error_modes.starts_with("step,k,mag\n"));
        assert!(a
            .progress
            .starts_with("step,k,rest_loss,rest_acc,full_loss\n"));
        assert!(a.waves.starts_with("step,delta,offset,mean_logit\n"));
        // rows: steps x (2 kinds x bins + bins + bins + p)
        let bins = cfg.p as usize / 2 + 1;
        assert_eq!(a.modes.lines().count(), 1 + 3 * 2 * bins);
        assert_eq!(a.progress.lines().count(), 1 + 3 * bins);
        assert_eq!(a.waves.lines().count(), 1 + 3 * cfg.p as usize);

        // write_outputs lands the files and honors the replay gate
        let out_dir = dir.join("results");
        write_outputs(&plan, &out_dir, None, None).unwrap();
        let summary = fs::read_to_string(out_dir.join("fourier-summary.md")).unwrap();
        assert!(summary.contains("REPLAY GATE: SKIPPED"));
        assert!(fs::read_to_string(out_dir.join("fourier-modes.csv")).unwrap() == a.modes);
        fs::write(dir.join("recorded.csv"), "chronology").unwrap();
        fs::write(dir.join("same.csv"), "chronology").unwrap();
        fs::write(dir.join("diff.csv"), "chronologz").unwrap();
        let out2 = dir.join("results2");
        write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
        )
        .unwrap();
        assert!(fs::read_to_string(out2.join("fourier-summary.md"))
            .unwrap()
            .contains("REPLAY GATE: PASS"));
        let err = write_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("diff.csv")),
        )
        .unwrap_err();
        assert!(err.contains("REPLAY GATE: FAIL"), "{err}");

        // a missing checkpoint fails loudly, never silently
        let mut broken = plan.clone();
        broken.steps.push(999);
        assert!(run_plan(&broken).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ablation_zeroed_bin_equals_keep_set_exclusion_bitwise() {
        let p = 97usize;
        let t = DftTable::new(p);
        let wave: Vec<f32> = (0..p)
            .map(|s| {
                ((s * 7 % p) as f32).sin() * 3.0
                    + ((s * 31 % p) as f32).cos() * 0.5
                    + s as f32 * 0.01
            })
            .collect();
        let bins = t.analyze(&wave);
        let via_keep = t.reconstruct(&bins, &keep_all_except(t.bins(), 40));
        let mut zeroed = bins.clone();
        zeroed[40] = (0.0, 0.0);
        let all: Vec<usize> = (0..t.bins()).collect();
        let via_zero = t.reconstruct(&zeroed, &all);
        for (a, b) in via_keep.iter().zip(&via_zero) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "zeroing a bin must equal excluding it"
            );
        }
    }

    /// The ablation arithmetic against an INDEPENDENT formula computed
    /// straight from the wave: ablated(s) = wave(s) − P_k wave(s), where
    /// P_k is the projection onto the k-th frequency pair.
    #[test]
    fn ablated_reconstruction_is_the_projection_complement() {
        let p = 97usize;
        let t = DftTable::new(p);
        let wave: Vec<f32> = (0..p)
            .map(|s| ((s * s % p) as f32).sin() * 2.0 + ((s * 31 % p) as f32).cos() + 1.5)
            .collect();
        let bins = t.analyze(&wave);
        let target = 40usize;
        let ablated = t.reconstruct(&bins, &keep_all_except(t.bins(), target));
        let (re, im) = bins[target];
        let inv_p = 1.0f32 / p as f32;
        for s in 0..p {
            let theta = 2.0 * std::f32::consts::PI * ((target * s) % p) as f32 / p as f32;
            let proj = 2.0 * inv_p * (re * theta.cos() - im * theta.sin());
            let expect = wave[s] - proj;
            assert!(
                (ablated[s] - expect).abs() < 1e-3,
                "s={s}: ablated {} vs wave−proj {}",
                ablated[s],
                expect
            );
        }
    }

    /// The hand-check on pure-frequency vectors: dropping k=40 deletes a
    /// pure k=40 wave and leaves any other pure frequency untouched.
    #[test]
    fn ablation_hand_check_on_pure_frequencies() {
        let p = 97usize;
        let t = DftTable::new(p);
        let wave: Vec<f32> = (0..p)
            .map(|s| (2.0 * std::f32::consts::PI * ((40 * s) % p) as f32 / p as f32).cos() * 5.0)
            .collect();
        let bins = t.analyze(&wave);
        let ablated = t.reconstruct(&bins, &keep_all_except(t.bins(), 40));
        assert!(
            ablated.iter().all(|&x| x.abs() < 1e-3),
            "dropping k=40 must delete the pure k=40 wave (max {})",
            ablated.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
        );
        let untouched = t.reconstruct(&bins, &keep_all_except(t.bins(), 39));
        for (a, b) in wave.iter().zip(&untouched) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn best_k_exclusion_skips_the_target_and_keeps_k() {
        let ranking = vec![24, 12, 40, 7, 14, 15, 17, 3, 5, 9, 11, 2];
        let keep = keep_best_excluding(&ranking, 10, 40);
        assert_eq!(keep.len(), 10);
        assert!(!keep.contains(&40));
        assert_eq!(keep[..9], [24, 12, 7, 14, 15, 17, 3, 5, 9]);
        assert_eq!(keep[9], 11);
        // a target outside the top-k leaves the plain top-k unchanged
        assert_eq!(
            keep_best_excluding(&ranking, 10, 11),
            ranking[..10].to_vec()
        );
        // a k larger than the ranking takes everything but the target
        let all_but = keep_best_excluding(&ranking, 20, 12);
        assert_eq!(all_but.len(), 11);
        assert!(!all_but.contains(&12));
    }

    #[test]
    fn control_bin_is_deterministic_mid_power_and_excluded() {
        let power: Vec<f32> = (0..49).map(|k| ((k * 37 % 49) as f32) + 0.5).collect();
        let c = control_bin(&power, &[39, 40, 41]);
        assert_eq!(
            c,
            control_bin(&power, &[39, 40, 41]),
            "control bin not pure"
        );
        assert!(c != 39 && c != 40 && c != 41 && c > 0);
        let mut cands: Vec<f32> = (1..49)
            .filter(|k| ![39usize, 40, 41].contains(k))
            .map(|k| power[k])
            .collect();
        cands.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            (power[c] - cands[(cands.len() - 1) / 2]).abs() < 1e-6,
            "not the median"
        );
        // tiny-p guard: the draw must still exist when every low bin is a target
        let tiny: Vec<f32> = (0..7).map(|k| k as f32).collect();
        let tc = control_bin(&tiny, &[1, 2, 3]);
        assert!(tc >= 4 && tc <= 6);
    }

    /// End-to-end on a tiny synthetic stream: TWO runs produce
    /// byte-identical outputs (the determinism gate), the schemas hold,
    /// and the loader fails loudly on missing checkpoints and
    /// out-of-range targets.
    #[test]
    fn ablation_plan_runs_and_is_bit_deterministic() {
        let dir = scratch_dir("ablate");
        let stem = dir.join("run");
        let cfg = small_cfg();
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        run(&cfg, &mut out);
        let ckpt_dir = dir.join(format!("run-store/run-{}", cfg.model_seed));
        assert!(ckpt_dir.is_dir());

        let plan = AblationPlan {
            cfg: cfg.clone(),
            ckpt_dir: ckpt_dir.clone(),
            steps: vec![10, 20, 30],
            targets: vec![2, 3, 4],
            probe_n: 16,
        };
        let a = run_ablation(&plan).unwrap();
        let b = run_ablation(&plan).unwrap();
        assert_eq!(a.table, b.table);
        assert_eq!(a.offsets, b.offsets);
        assert_eq!(a.summary, b.summary);
        assert!(a
            .table
            .starts_with("step,mode,target,rest_acc,rest_ce,lobe_mass\n"));
        assert!(a.offsets.starts_with("step,mode,target,offset,share\n"));
        // per step: model + full + 4 drops + best10 + 4 best10drops = 11 rows
        assert_eq!(a.table.lines().count(), 1 + 3 * 11);
        // the offsets cover the model/full/drop arms, share sums to 1 per arm
        for (step, mode, target) in [
            ("10", "model", "none"),
            ("20", "drop", "2"),
            ("30", "full", "none"),
        ] {
            let total: f32 = a
                .offsets
                .lines()
                .skip(1)
                .filter_map(|l| {
                    let f: Vec<&str> = l.split(',').collect();
                    (f[0] == step && f[1] == mode && f[2] == target)
                        .then(|| f[4].parse::<f32>().unwrap())
                })
                .sum();
            assert!(
                (total - 1.0).abs() < 1e-4,
                "{step} {mode} {target}: shares sum to {total}"
            );
        }

        // write path + replay gate
        let out_dir = dir.join("results");
        write_ablation_outputs(&plan, &out_dir, None, None).unwrap();
        let summary = fs::read_to_string(out_dir.join("bin40-ablation-summary.md")).unwrap();
        assert!(summary.contains("REPLAY GATE: SKIPPED"));
        assert!(fs::read_to_string(out_dir.join("bin40-ablation.csv")).unwrap() == a.table);
        fs::write(dir.join("recorded.csv"), "chronology").unwrap();
        fs::write(dir.join("same.csv"), "chronology").unwrap();
        fs::write(dir.join("diff.csv"), "chronologz").unwrap();
        let out2 = dir.join("results2");
        write_ablation_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
        )
        .unwrap();
        assert!(fs::read_to_string(out2.join("bin40-ablation-summary.md"))
            .unwrap()
            .contains("REPLAY GATE: PASS"));
        let err = write_ablation_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("diff.csv")),
        )
        .unwrap_err();
        assert!(err.contains("REPLAY GATE: FAIL"), "{err}");

        // a missing checkpoint and an out-of-range target fail loudly
        let mut broken = plan.clone();
        broken.steps.push(999);
        assert!(run_ablation(&broken).is_err());
        let mut bad_target = plan.clone();
        bad_target.targets.push(99);
        assert!(run_ablation(&bad_target).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
