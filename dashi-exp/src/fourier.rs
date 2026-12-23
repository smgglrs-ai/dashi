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
        assert!(p >= 3 && p % 2 == 1, "the table assumes odd p (Z_p prime here)");
        let mut cos_tab = Vec::with_capacity(p);
        let mut sin_tab = Vec::with_capacity(p);
        for j in 0..p {
            let theta = (2.0 * std::f32::consts::PI * j as f32) / p as f32;
            cos_tab.push(theta.cos());
            sin_tab.push(theta.sin());
        }
        DftTable { p, cos_tab, sin_tab }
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
    (0..p as usize).map(|d| row[(target + d) % p as usize]).collect()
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

    let ranking: Vec<usize> = {
        let mut order: Vec<usize> = (0..bins).collect();
        order.sort_by(|&x, &y| {
            incoh_power[y]
                .partial_cmp(&incoh_power[x])
                .unwrap()
                .then(x.cmp(&y))
        });
        order
    };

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
        FourierPlan { cfg, ckpt_dir: ckpt_dir.into(), steps, probe_n: FOURIER_PROBE_N }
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
    ckpt
        .progress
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
            let signed = if signed > plan.cfg.p as i64 / 2 { signed - plan.cfg.p as i64 } else { signed };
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
            c.err_mag[y].partial_cmp(&c.err_mag[x]).unwrap().then(x.cmp(&y))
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

    Ok(FourierOutput { modes, error_modes, progress, waves, summary })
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
        summary.find("# Fourier decomposition").unwrap() + "# Fourier decomposition — grok-long readout\n\n".len(),
        &gate,
    );
    let write = |name: &str, text: &str| -> Result<(), String> {
        fs::write(out_dir.join(name), text).map_err(|e| format!("write {}: {e}", out_dir.join(name).display()))
    };
    write("fourier-modes.csv", &out.modes)?;
    write("fourier-error-modes.csv", &out.error_modes)?;
    write("fourier-progress.csv", &out.progress)?;
    write("fourier-waves.csv", &out.waves)?;
    write("fourier-summary.md", &summary)?;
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
            let wave: Vec<f32> = (0..p).map(|s| ((s * s % 97) as f32).sin() + 0.25 * s as f32).collect();
            let bins = t.analyze(&wave);
            let time_energy: f32 = wave.iter().map(|x| x * x).sum();
            let freq_energy = bins[0].0 * bins[0].0
                + 2.0 * bins[1..].iter().map(|&(re, im)| re * re + im * im).sum::<f32>();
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
        let wave: Vec<f32> = (0..13).map(|s| ((s as f32) * 0.7).sin() * 4.0 - 1.0).collect();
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
        assert!((l_last - c.full_loss).abs() < 0.05, "{l_last} vs {}", c.full_loss);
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
        assert!(a.progress.starts_with("step,k,rest_loss,rest_acc,full_loss\n"));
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
        write_outputs(&plan, &out2, Some(&dir.join("recorded.csv")), Some(&dir.join("same.csv"))).unwrap();
        assert!(fs::read_to_string(out2.join("fourier-summary.md"))
            .unwrap()
            .contains("REPLAY GATE: PASS"));
        let err = write_outputs(&plan, &out2, Some(&dir.join("recorded.csv")), Some(&dir.join("diff.csv")))
            .unwrap_err();
        assert!(err.contains("REPLAY GATE: FAIL"), "{err}");

        // a missing checkpoint fails loudly, never silently
        let mut broken = plan.clone();
        broken.steps.push(999);
        assert!(run_plan(&broken).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
