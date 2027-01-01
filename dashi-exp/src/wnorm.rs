//! The weight-statistics trajectory harness (`wnorm` subcommand, dashi #3
//! item 2): per-tensor latent / quantized / noise norms across a recorded
//! checkpoint stream — the f32 fossil (`.bin`) and the ternary v2/v3 stores
//! load through the same `StreamCheckpoint` dispatch.
//!
//! Everything here is a pure function of (config, checkpoint bytes): two
//! runs produce byte-identical output files. The quantized-weight stats
//! reuse the training path's own `ternarize` kernel, so `scale` is exactly
//! the scale the forward applied and `Q(w) = code·scale` is exactly the
//! effective weight the loss saw — the noise `n = w − Q(w)` is the
//! implicit-regularizer magnitude, never a reimplementation.
//!
//! The science question (the grok-tern one-variable read): the absmean
//! quantization noise acts as an implicit regularizer — this harness puts
//! numbers on it. Per tensor: the absmean scale, the noise-to-weight ratio,
//! the zero/±1 code fractions. Per step (aggregate): the latent-projection
//! L2 vs the f32-resident L2, the standing noise L2, and the comparison
//! against the explicit weight-decay term (`lr·wd·||w||` per step).

use std::fs;
use std::path::{Path, PathBuf};

use crate::inspect::StreamCheckpoint;
use dashi_kernels::ternary::ternarize;
use dashi_model::tiny::{TinyConfig, TinyModel};

/// The seven per-layer projections the ternary config quantizes (the f32
/// model's same-named tensors are the comparison side; embedding, norms,
/// lm_head and the two sub-norm gains stay f32-resident in both).
pub fn is_latent_projection(name: &str) -> bool {
    name.ends_with(".wq")
        || name.ends_with(".wk")
        || name.ends_with(".wv")
        || name.ends_with(".wo")
        || name.ends_with(".w_gate")
        || name.ends_with(".w_up")
        || name.ends_with(".w_down")
}

/// One tensor's statistics at one checkpoint. The `scale`/`q_l2`/`noise_*`/
/// code-fraction fields are meaningful only when the model quantizes the
/// tensor (`quantized && is_latent_projection`); they stay `None` otherwise.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorStats {
    pub name: String,
    pub n: usize,
    pub l2: f64,
    pub rms: f64,
    pub scale: Option<f32>,
    pub q_l2: Option<f64>,
    pub noise_l2: Option<f64>,
    pub noise_rel: Option<f64>,
    pub noise_mae: Option<f64>,
    pub zero_frac: Option<f64>,
    pub plus_frac: Option<f64>,
    pub minus_frac: Option<f64>,
}

impl TensorStats {
    pub fn csv_line(&self, step: u64) -> String {
        let opt = |v: &Option<f64>| v.map(|x| format!("{x:.6}")).unwrap_or_default();
        let optf = |v: &Option<f32>| v.map(|x| format!("{x:.6}")).unwrap_or_default();
        format!(
            "{},{},{},{:.6},{:.6},{},{},{},{},{},{},{},{}\n",
            step,
            self.name,
            self.n,
            self.l2,
            self.rms,
            optf(&self.scale),
            opt(&self.q_l2),
            opt(&self.noise_l2),
            opt(&self.noise_rel),
            opt(&self.noise_mae),
            opt(&self.zero_frac),
            opt(&self.plus_frac),
            opt(&self.minus_frac),
        )
    }
}

pub const TENSORS_HEADER: &str =
    "step,tensor,n,l2,rms,scale,q_l2,noise_l2,noise_rel,noise_mae,zero_frac,plus_frac,minus_frac\n";

/// Ascending-index f64 sums (fixed reduction order, the analysis-harness
/// tier — the same discipline as `svd`'s Gram matrix).
fn stats_for(name: &str, w: &[f32], quantized: bool) -> TensorStats {
    let n = w.len();
    let mut sq = 0.0f64;
    for &x in w {
        sq += (x as f64) * (x as f64);
    }
    let l2 = sq.sqrt();
    let rms = l2 / (n as f64).sqrt();

    if !quantized || !is_latent_projection(name) {
        return TensorStats {
            name: name.to_string(),
            n,
            l2,
            rms,
            scale: None,
            q_l2: None,
            noise_l2: None,
            noise_rel: None,
            noise_mae: None,
            zero_frac: None,
            plus_frac: None,
            minus_frac: None,
        };
    }

    let mut scale = 0.0f32;
    let mut codes = vec![0i8; n];
    ternarize(w, &mut scale, &mut codes);
    let mut q_sq = 0.0f64;
    let mut n_sq = 0.0f64;
    let mut n_abs = 0.0f64;
    let (mut zeros, mut plus, mut minus) = (0u64, 0u64, 0u64);
    for i in 0..n {
        let eff = codes[i] as f32 * scale;
        let d = w[i] as f64 - eff as f64;
        q_sq += (eff as f64) * (eff as f64);
        n_sq += d * d;
        n_abs += d.abs();
        match codes[i] {
            0 => zeros += 1,
            1 => plus += 1,
            _ => minus += 1,
        }
    }
    let q_l2 = q_sq.sqrt();
    let noise_l2 = n_sq.sqrt();
    TensorStats {
        name: name.to_string(),
        n,
        l2,
        rms,
        scale: Some(scale),
        q_l2: Some(q_l2),
        noise_l2: Some(noise_l2),
        noise_rel: Some(noise_l2 / l2),
        noise_mae: Some(n_abs / n as f64),
        zero_frac: Some(zeros as f64 / n as f64),
        plus_frac: Some(plus as f64 / n as f64),
        minus_frac: Some(minus as f64 / n as f64),
    }
}

/// One checkpoint's aggregate row: the latent/f32 L2 split, the standing
/// noise, and the wd-term comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct StepStats {
    pub step: u64,
    pub lat_l2: f64,
    pub f32_l2: f64,
    pub lat_n: u64,
    pub f32_n: u64,
    pub noise_l2: f64,
    pub noise_rel: f64,
    pub mean_zero_frac: f64,
    pub mean_scale: f64,
    pub rows: Vec<TensorStats>,
}

impl StepStats {
    pub fn csv_line(&self, lr: f32, wd: f32) -> String {
        let wd_step_l2 = lr as f64 * wd as f64 * self.lat_l2;
        let ratio = if wd_step_l2 > 0.0 {
            Some(self.noise_l2 / wd_step_l2)
        } else {
            None
        };
        format!(
            "{},{:.6},{:.6},{},{},{:.6},{:.6},{:.6},{:.6},{},{}\n",
            self.step,
            self.lat_l2,
            self.f32_l2,
            self.lat_n,
            self.f32_n,
            self.noise_l2,
            self.noise_rel,
            self.mean_zero_frac,
            self.mean_scale,
            format!("{:.6}", (lr * wd) as f64),
            ratio.map(|x| format!("{x:.1}")).unwrap_or_default(),
        )
    }
}

pub const STEPS_HEADER: &str =
    "step,lat_l2,f32_l2,lat_n,f32_n,noise_l2,noise_rel,mean_zero_frac,mean_scale,wd_step_frac,noise_over_wdstep\n";

pub struct WnormPlan {
    pub config: TinyConfig,
    pub ckpt_dir: PathBuf,
    pub steps: Vec<u64>,
    pub lr: f32,
    pub wd: f32,
}

pub struct WnormOutput {
    pub tensors: String,
    pub steps: String,
    pub summary: String,
}

pub fn step_stats(plan: &WnormPlan, step: u64) -> Result<StepStats, String> {
    let ck = StreamCheckpoint::load_step(&plan.ckpt_dir, step)?;
    let model = TinyModel::from_params(plan.config.clone(), ck.params);
    let quantized = plan.config.ternary;
    let mut rows = Vec::new();
    let mut lat_sq = 0.0f64;
    let mut f32_sq = 0.0f64;
    let (mut lat_n, mut f32_n) = (0u64, 0u64);
    let mut noise_sq = 0.0f64;
    let mut zero_acc = 0.0f64;
    let mut scale_acc = 0.0f64;
    let mut quant_tensors = 0u64;
    for i in 0..model.params.manifest().len() {
        let entry = &model.params.manifest()[i];
        let w = model.params.view_at(i);
        let latent = is_latent_projection(&entry.name);
        let s = stats_for(&entry.name, w, quantized);
        if latent {
            lat_sq += s.l2 * s.l2;
            lat_n += s.n as u64;
            if let (Some(nl), Some(zf), Some(sc)) = (s.noise_l2, s.zero_frac, s.scale) {
                noise_sq += nl * nl;
                zero_acc += zf;
                scale_acc += sc as f64;
                quant_tensors += 1;
            }
        } else {
            f32_sq += s.l2 * s.l2;
            f32_n += s.n as u64;
        }
        rows.push(s);
    }
    let noise_l2 = noise_sq.sqrt();
    let lat_l2 = lat_sq.sqrt();
    Ok(StepStats {
        step,
        lat_l2,
        f32_l2: f32_sq.sqrt(),
        lat_n,
        f32_n,
        noise_l2,
        noise_rel: if lat_l2 > 0.0 { noise_l2 / lat_l2 } else { 0.0 },
        mean_zero_frac: if quant_tensors > 0 {
            zero_acc / quant_tensors as f64
        } else {
            0.0
        },
        mean_scale: if quant_tensors > 0 {
            scale_acc / quant_tensors as f64
        } else {
            0.0
        },
        rows,
    })
}

pub fn run_wnorm(plan: &WnormPlan) -> Result<WnormOutput, String> {
    let mut tensors = String::from(TENSORS_HEADER);
    let mut steps = String::from(STEPS_HEADER);
    let mut stats = Vec::new();
    for &step in &plan.steps {
        let s = step_stats(plan, step)?;
        for row in &s.rows {
            tensors.push_str(&row.csv_line(step));
        }
        steps.push_str(&s.csv_line(plan.lr, plan.wd));
        stats.push(s);
    }

    let mut summary = String::new();
    summary.push_str("# Weight-statistics trajectory (wnorm)\n\n");
    summary.push_str(&format!(
        "stream: {} | ternary: {} | steps: {} checkpoints\n\n",
        plan.ckpt_dir.display(),
        plan.config.ternary,
        plan.steps.len()
    ));
    summary.push_str("## Per-step aggregates (latent projections vs f32-resident)\n\n");
    summary.push_str("| step | lat L2 | f32 L2 | noise L2 | noise/lat | mean zero frac | mean scale | noise/(wd step) |\n");
    summary.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for s in &stats {
        let wd_step_l2 = plan.lr as f64 * plan.wd as f64 * s.lat_l2;
        let ratio = if wd_step_l2 > 0.0 {
            format!("{:.1}", s.noise_l2 / wd_step_l2)
        } else {
            "—".into()
        };
        summary.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.5} | {} |\n",
            s.step,
            s.lat_l2,
            s.f32_l2,
            s.noise_l2,
            s.noise_rel,
            s.mean_zero_frac,
            s.mean_scale,
            ratio
        ));
    }
    summary.push_str("\n## Per-tensor detail at the last requested step\n\n");
    if let Some(last) = stats.last() {
        summary.push_str("| tensor | n | l2 | rms | scale | q_l2 | noise_l2 | noise_rel | noise_mae | zero | +1 | -1 |\n");
        summary.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for r in &last.rows {
            let opt = |v: &Option<f64>| v.map(|x| format!("{x:.4}")).unwrap_or_else(|| "—".into());
            let optf = |v: &Option<f32>| v.map(|x| format!("{x:.5}")).unwrap_or_else(|| "—".into());
            summary.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                r.name,
                r.n,
                r.l2,
                r.rms,
                optf(&r.scale),
                opt(&r.q_l2),
                opt(&r.noise_l2),
                opt(&r.noise_rel),
                opt(&r.noise_mae),
                opt(&r.zero_frac),
                opt(&r.plus_frac),
                opt(&r.minus_frac),
            ));
        }
    }
    Ok(WnormOutput {
        tensors,
        steps,
        summary,
    })
}

pub fn write_outputs(plan: &WnormPlan, out_dir: &Path, tag: &str) -> Result<(), String> {
    let out = run_wnorm(plan)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    fs::write(
        out_dir.join(format!("{tag}-wnorm-tensors.csv")),
        out.tensors,
    )
    .map_err(|e| format!("write tensors csv: {e}"))?;
    fs::write(out_dir.join(format!("{tag}-wnorm-steps.csv")), out.steps)
        .map_err(|e| format!("write steps csv: {e}"))?;
    fs::write(out_dir.join(format!("{tag}-wnorm-summary.md")), out.summary)
        .map_err(|e| format!("write summary: {e}"))?;
    Ok(())
}

/// Parse a checkpoint-step request: either `a:b:c` (from:to:stride, both
/// ends inclusive, stride ≥ 1) or a comma-separated list.
pub fn parse_steps(spec: &str) -> Result<Vec<u64>, String> {
    if let Some((a, rest)) = spec.split_once(':') {
        if let Some((b, c)) = rest.rsplit_once(':') {
            let (a, b, c): (u64, u64, u64) = (
                a.parse().map_err(|_| format!("bad range start {a:?}"))?,
                b.parse().map_err(|_| format!("bad range end {b:?}"))?,
                c.parse().map_err(|_| format!("bad stride {c:?}"))?,
            );
            if c == 0 {
                return Err("stride must be >= 1".into());
            }
            if b < a {
                return Err(format!("range end {b} < start {a}"));
            }
            let mut v = Vec::new();
            let mut s = a;
            while s <= b {
                v.push(s);
                s += c;
            }
            return Ok(v);
        }
    }
    let mut v = Vec::new();
    for part in spec.split(',') {
        let s: u64 = part
            .trim()
            .parse()
            .map_err(|_| format!("bad step {part:?}"))?;
        v.push(s);
    }
    if v.is_empty() {
        return Err("empty step list".into());
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grokking::{run, GrokConfig, ModelKind, RunOutput};

    fn small_cfg(ternary: bool) -> GrokConfig {
        GrokConfig {
            model: if ternary {
                ModelKind::TinyTernary
            } else {
                ModelKind::Tiny
            },
            p: 13,
            train_frac: 0.4,
            split_seed: 0x5EED_5411,
            batch_seed: 0xBA7C_E5,
            model_seed: 0x900D,
            batch: 8,
            steps: 20,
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
        let dir = base.join(format!("dashi-wnorm-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn step_spec_parses_ranges_and_lists() {
        assert_eq!(parse_steps("0:10:5").unwrap(), vec![0, 5, 10]);
        assert_eq!(parse_steps("3:3:1").unwrap(), vec![3]);
        assert_eq!(parse_steps("4,2,4").unwrap(), vec![4, 2, 4]);
        assert!(parse_steps("10:0:1").is_err());
        assert!(parse_steps("a:b:c").is_err());
        assert!(parse_steps("0:5:0").is_err());
    }

    #[test]
    fn tensor_stats_pin_the_ternarize_doc_vector() {
        // the ternary kernel's own doc example: latent (0.1, -0.05, 0.3,
        // -0.4) -> scale 0.2125, codes (0, 0, 1, -1); noise =
        // (0.1, -0.05, 0.0875, -0.1875), ||noise|| = sqrt(0.0553125)
        let w = [0.1f32, -0.05, 0.3, -0.4];
        let s = stats_for("l0.wq", &w, true);
        assert!((s.scale.unwrap() - 0.2125).abs() < 1e-6);
        assert!((s.zero_frac.unwrap() - 0.5).abs() < 1e-9);
        assert!((s.plus_frac.unwrap() - 0.25).abs() < 1e-9);
        assert!((s.minus_frac.unwrap() - 0.25).abs() < 1e-9);
        assert!((s.noise_l2.unwrap() - 0.0553125f64.sqrt()).abs() < 1e-6);
        assert!((s.q_l2.unwrap() - 0.2125f64 * (2.0f64).sqrt()).abs() < 1e-6);
        // non-quantized tensors carry no quant fields
        let f = stats_for("l0.wq", &w, false);
        assert_eq!(f.scale, None);
        assert_eq!(f.noise_l2, None);
        // the latent-classifier matches exactly the seven projections
        for name in [
            "l0.wq",
            "l0.wk",
            "l0.wv",
            "l0.wo",
            "l0.w_gate",
            "l0.w_up",
            "l0.w_down",
        ] {
            assert!(is_latent_projection(name), "{name}");
        }
        for name in [
            "tok_emb",
            "l0.attn_norm",
            "l0.attn_sub_norm",
            "l0.ffn_sub_norm",
            "final_norm",
            "lm_head",
        ] {
            assert!(!is_latent_projection(name), "{name}");
        }
    }

    #[test]
    fn wnorm_runs_on_both_model_paths_and_is_bit_deterministic() {
        for ternary in [false, true] {
            let dir = scratch_dir(&format!("run{ternary}"));
            let stem = dir.join("run");
            let cfg = small_cfg(ternary);
            let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
            run(&cfg, &mut out);
            let ckpt_dir = out.as_ref().unwrap().store_dir();
            let plan = WnormPlan {
                config: cfg.tiny_config(),
                ckpt_dir: ckpt_dir.clone(),
                steps: vec![10, 20],
                lr: 0.01,
                wd: 0.1,
            };
            let a = run_wnorm(&plan).unwrap();
            let b = run_wnorm(&plan).unwrap();
            assert_eq!(a.tensors, b.tensors);
            assert_eq!(a.steps, b.steps);
            assert_eq!(a.summary, b.summary);
            assert!(a.tensors.starts_with("step,tensor,n,l2,rms"));
            assert!(a.steps.starts_with("step,lat_l2,f32_l2"));
            // the aggregate split covers every parameter exactly once
            let expect_n = TinyModel::new(cfg.tiny_config()).params.param_count();
            assert_eq!(a.steps.lines().count(), 3);
            for line in a.steps.lines().skip(1) {
                let f: Vec<&str> = line.split(',').collect();
                let (ln, fn_): (u64, u64) = (f[3].parse().unwrap(), f[4].parse().unwrap());
                assert_eq!(ln + fn_, expect_n as u64);
            }
            // quantized tensors: every element's noise respects the round
            // invariant |w - code*scale| <= scale/2 + slack for the clamp
            for line in a.tensors.lines().skip(1) {
                let f: Vec<&str> = line.split(',').collect();
                if f[5].is_empty() {
                    continue;
                }
                let scale: f32 = f[5].parse().unwrap();
                let mae: f64 = f[9].parse().unwrap();
                assert!(mae < scale as f64, "noise MAE {mae} exceeds scale {scale}");
            }
            // write_outputs lands the files
            write_outputs(&plan, &dir.join("results"), "t").unwrap();
            assert!(dir.join("results/t-wnorm-tensors.csv").is_file());
            assert!(dir.join("results/t-wnorm-summary.md").is_file());
            let _ = fs::remove_dir_all(&dir);
        }
    }

    /// The real recorded streams (laptop-resident, git-ignored): a few
    /// sentinel steps of both the ternary v3 store and the f32 fossil.
    /// Env-gated the same way as tests/fossil_load.rs.
    #[test]
    fn real_streams_load_and_stats_hold() {
        let Ok(root) = std::env::var("DASHI_REAL_STREAMS") else {
            return;
        };
        let mut tern_cfg = GrokConfig::default();
        tern_cfg.model = ModelKind::TinyTernary;
        let tern_dir = PathBuf::from(&root).join("checkpoints-grok-tern/run-2416795373");
        let plan = WnormPlan {
            config: tern_cfg.tiny_config(),
            ckpt_dir: tern_dir,
            steps: vec![12500, 15000, 60000],
            lr: 1e-3,
            wd: 0.1,
        };
        let out = run_wnorm(&plan).unwrap();
        assert_eq!(out.steps.lines().count(), 4);
        // latent projections: 2 layers x (4x128x128 + 3x512x128) = 524288;
        // f32-resident: 550016 - 524288 + 2x(128+512) sub-norm gains = 27008
        for line in out.steps.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            assert_eq!(f[3].parse::<u64>().unwrap(), 524_288);
            assert_eq!(f[4].parse::<u64>().unwrap(), 27_008);
            let noise_rel: f64 = f[6].parse().unwrap();
            // the measured class: a heavily zero-peaked latent distribution
            // (most codes 0) puts the standing noise at ~0.75 of the latent
            // L2 — far above a normal-distribution prior (~0.26). The bound
            // is sanity (finite, sub-destructive), not a distribution claim.
            assert!(noise_rel > 0.0 && noise_rel < 1.5, "noise_rel {noise_rel}");
        }
        let f32_dir = PathBuf::from(&root).join("checkpoints-grok-long");
        let plan = WnormPlan {
            config: GrokConfig::default().tiny_config(),
            ckpt_dir: f32_dir,
            steps: vec![12500, 42500],
            lr: 1e-3,
            wd: 0.1,
        };
        let out = run_wnorm(&plan).unwrap();
        for line in out.steps.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            // f32 fossil: no quantization, noise columns are zero; the
            // projection/f32 split still applies by name
            assert_eq!(f[3].parse::<u64>().unwrap(), 524_288);
            assert_eq!(f[4].parse::<u64>().unwrap(), 25_728);
            assert_eq!(f[5], "0.000000");
        }
    }
}
