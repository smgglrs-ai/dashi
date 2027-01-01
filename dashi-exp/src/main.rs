//! The experiment driver: `smoke`, `det-gate`, `run`, `analyze`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use dashi_exp::grokking::{
    self, parse_records_csv, records_csv, GrokConfig, ModelKind, RunOutput, SchedKind,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("smoke") => smoke(),
        Some("det-gate") => det_gate(&args[2..]),
        Some("fingerprint") => fingerprint_cmd(),
        Some("analyze") => {
            let path = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
                eprintln!("usage: dashi-exp analyze <chronology.csv>");
                std::process::exit(2);
            });
            analyze_csv(&path);
        }
        Some("run") => {
            // The M1b round's explicit ON-arm driver (dashi #4, behind
            // `cutile`): `--gpu-offload` routes a tinymlm run's
            // training step through the batched GPU composition (the
            // mixer bridge + the input side). Without the feature the
            // flag is unknown to parse_flags and errors — fail closed,
            // never a silent CPU run.
            #[cfg(feature = "cutile")]
            let gpu_flag = args[2..].iter().any(|f| f == "--gpu-offload");
            #[cfg(feature = "cutile")]
            let run_flags: Vec<String> = args[2..]
                .iter()
                .filter(|f| !(gpu_flag && *f == "--gpu-offload"))
                .cloned()
                .collect();
            #[cfg(feature = "cutile")]
            let flags: &[String] = &run_flags;
            #[cfg(not(feature = "cutile"))]
            let flags: &[String] = &args[2..];
            let mut cfg = GrokConfig::default();
            let mut stem = PathBuf::from("results/grok-pilot");
            let mut resume: Option<PathBuf> = None;
            let mut parent_manifest: Option<PathBuf> = None;
            parse_flags(
                flags,
                &mut cfg,
                &mut stem,
                &mut resume,
                &mut parent_manifest,
            );
            #[cfg(feature = "cutile")]
            if gpu_flag {
                if cfg.model != grokking::ModelKind::TinyMLM
                    && cfg.model != grokking::ModelKind::TinyTernary
                {
                    eprintln!(
                        "--gpu-offload requires --model tinymlm (the M1b batched arm) or --model \
                         tiny-ternary (the production offload)"
                    );
                    std::process::exit(2);
                }
                cfg.gpu_offload = grokking::OffloadMode::MlmBatched;
            }
            match resume {
                None => run_pilot(&cfg, &stem),
                Some(rp) => {
                    let pm = parent_manifest.unwrap_or_else(|| {
                        eprintln!("--resume requires --parent-manifest (the BOM discipline: a segment without parent provenance is a broken record)");
                        std::process::exit(2);
                    });
                    run_segment(&cfg, &stem, &rp, &pm);
                }
            }
        }
        Some("inspect") => inspect_cmd(&args[2..]),
        Some("wnorm") => wnorm_cmd(&args[2..]),
        Some("curv") => curv_cmd(&args[2..]),
        Some("export") => export_cmd(&args[2..]),
        Some("fourier") => fourier_cmd(&args[2..]),
        Some("ablate") => ablate_cmd(&args[2..]),
        Some("svd") => svd_cmd(&args[2..]),
        _ => {
            eprintln!(
                "usage: dashi-exp <smoke|det-gate|run|analyze|inspect|wnorm|curv|fourier|ablate|svd|export|fingerprint> \
                 [--steps N] [--wd F] [--frac F] [--lr F] \
                 [--lr-schedule constant|cosine|halving] [--lr-min F] [--warmup N] \
                 [--halve-every N] [--batch-size N] [--eval-every N] \
                 [--checkpoint-every N] [--resume-every N] [--p N] [--d-model N] \
                 [--n-layers N] [--d-ff N] [--model tiny|tinymlm|tiny-ternary] [--tag NAME] \
                 [--resume resume-N.dshk --parent-manifest run.manifest] \
                 export --checkpoint <step-N.dshk> [--flavor f32|tq2_0] [--out <file.gguf>] \
                 (det-gate defaults to 500 steps; analyze takes a CSV path; inspect takes \
                 --ckpt-dir/--out-dir/--recorded-csv/--replay-csv/--allow-host-mismatch; \
                 fourier takes the inspect-style checkpoint args; ablate/svd take the \
                 inspect-style checkpoint args without --allow-host-mismatch; \
                 --resume + changed flags = the step-N BRANCH: the run continues \
                 from the checkpoint under the modified config and cites the \
                 parent in its manifest)"
            );
            std::process::exit(2);
        }
    }
}

/// The host-class canary: print this host's fingerprint + host facts. Two
/// invocations on the same host must agree — the empirical test that a
/// replay host matches the recording host class (the manifest is the
/// debuggable claim, this is the test).
fn fingerprint_cmd() {
    let fp = dashi_data::fingerprint::host_class_fingerprint();
    let facts = dashi_model::manifest::HostFacts::gather();
    println!("host_class_fingerprint: {fp:#018x}");
    println!("host_arch: {}", facts.arch);
    println!("host_uname_m: {}", facts.uname_m);
    println!("host_glibc: {}", facts.glibc);
    println!("host_rustc: {}", facts.rustc);
}

fn parse_flag_value<T: std::str::FromStr>(key: &str, val: &str) -> T {
    match val.parse::<T>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("bad value for {key}: {val:?}");
            std::process::exit(2);
        }
    }
}

fn parse_flags(
    flags: &[String],
    cfg: &mut GrokConfig,
    stem: &mut PathBuf,
    resume: &mut Option<PathBuf>,
    parent_manifest: &mut Option<PathBuf>,
) {
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i].as_str();
        let mut val = || {
            i += 1;
            flags.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("missing value for {key}");
                std::process::exit(2);
            })
        };
        match key {
            "--steps" => cfg.steps = parse_flag_value(key, val()),
            "--wd" => cfg.weight_decay = parse_flag_value(key, val()),
            "--frac" => cfg.train_frac = parse_flag_value(key, val()),
            "--lr" => cfg.lr = parse_flag_value(key, val()),
            "--lr-schedule" => {
                let s = val();
                cfg.lr_schedule = SchedKind::parse(&s).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--lr-min" => cfg.lr_min = parse_flag_value(key, val()),
            "--warmup" => cfg.warmup_steps = parse_flag_value(key, val()),
            "--halve-every" => cfg.halve_every = parse_flag_value(key, val()),
            "--batch-size" => cfg.batch = parse_flag_value(key, val()),
            "--eval-every" => cfg.eval_every = parse_flag_value(key, val()),
            "--checkpoint-every" => cfg.checkpoint_every = parse_flag_value(key, val()),
            "--resume-every" => cfg.resume_every = parse_flag_value(key, val()),
            "--p" => cfg.p = parse_flag_value(key, val()),
            "--d-model" => cfg.d_model = parse_flag_value(key, val()),
            "--n-layers" => cfg.n_layers = parse_flag_value(key, val()),
            "--d-ff" => cfg.d_ff = parse_flag_value(key, val()),
            "--model" => {
                let m = val();
                cfg.model = ModelKind::parse(&m).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--resume" => *resume = Some(PathBuf::from(val())),
            "--parent-manifest" => *parent_manifest = Some(PathBuf::from(val())),
            "--tag" => {
                let tag = val().to_string();
                *stem = PathBuf::from(format!("results/grok-{tag}"));
            }
            // The production offload's explicit CPU arm (dashi #4 rung
            // 3.5, the owner's flip): force the verbatim CPU batch step
            // even on a GPU host. Exists only in `cutile` builds — the
            // CPU-only build rejects the flag as unknown (fail closed,
            // never a silent mode).
            #[cfg(feature = "cutile")]
            "--no-gpu-offload" => cfg.gpu_offload = grokking::OffloadMode::Off,
            _ => {
                eprintln!("unknown flag {key}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
}

/// Gate before the long run: 200 steps of the PILOT config, train loss
/// must decrease meaningfully (mean of the last 20 step losses vs the
/// first 20).
fn smoke() {
    let mut cfg = GrokConfig::default();
    cfg.steps = 200;
    cfg.eval_every = 50;
    let mut out = Some(RunOutput::create(Path::new("results/grok-smoke"), &cfg).expect("output"));
    let t0 = Instant::now();
    let result = grokking::run(&cfg, &mut out);
    if let Some(o) = out.as_mut() {
        o.finish().expect("finish");
    }
    let n = result.step_losses.len();
    let first: f32 = result.step_losses[..20].iter().sum::<f32>() / 20.0;
    let last: f32 = result.step_losses[n - 20..].iter().sum::<f32>() / 20.0;
    println!("smoke: {} steps in {:.1}s", n, t0.elapsed().as_secs_f32());
    println!("smoke: first-20 mean batch loss {first:.6}, last-20 mean {last:.6}");
    if last < first - 0.25 && result.step_losses.iter().all(|l| l.is_finite()) {
        println!("smoke: PASS");
    } else {
        println!("smoke: FAIL (gate: last-20 mean < first-20 mean - 0.25)");
        std::process::exit(1);
    }
}

/// Determinism gate: the first 500 steps of the given config (the pilot
/// defaults, or whatever `run` flags override) run TWICE — the chronology
/// (per-step losses, every eval record) must be bit-identical, and the CSV
/// text derived from it exactly equal.
fn det_gate(flags: &[String]) {
    let mut cfg = GrokConfig::default();
    cfg.steps = 500;
    cfg.eval_every = 250;
    let mut stem = PathBuf::from("results/grok-detgate");
    // rung 3 (dashi #4, behind `cutile`): the --gpu-offload arm — the
    // offload switch's exit criterion (ON vs OFF bit-identical). Without
    // the feature the flag is unknown to parse_flags and errors — fail
    // closed, never a silent CPU run.
    #[cfg(feature = "cutile")]
    let gpu_offload = flags.iter().any(|f| f == "--gpu-offload");
    #[cfg(feature = "cutile")]
    let flags_v: Vec<String> = flags
        .iter()
        .filter(|f| !(gpu_offload && *f == "--gpu-offload"))
        .cloned()
        .collect();
    #[cfg(feature = "cutile")]
    let flags: &[String] = &flags_v;
    parse_flags(flags, &mut cfg, &mut stem, &mut None, &mut None);
    #[cfg(feature = "cutile")]
    if gpu_offload {
        println!("det-gate: {}", grokking::host_provenance());
        println!("det-gate: gpu-offload arm (dashi #4 rung 3): ON vs OFF bit-identity gate");
        if !grokking::det_gate_gpu(&cfg) {
            std::process::exit(1);
        }
        return;
    }
    println!("det-gate: {}", grokking::host_provenance());
    let t0 = Instant::now();
    let a = grokking::run(&cfg, &mut None);
    let b = grokking::run(&cfg, &mut None);
    println!(
        "det-gate: 2 x {} steps in {:.1}s",
        cfg.steps,
        t0.elapsed().as_secs_f32()
    );

    let mut ok = a.step_losses.len() == b.step_losses.len() && a.step_losses.len() == cfg.steps;
    for (i, (x, y)) in a.step_losses.iter().zip(&b.step_losses).enumerate() {
        if x.to_bits() != y.to_bits() {
            println!("det-gate: step loss {i} diverged: {x} vs {y}");
            ok = false;
            break;
        }
    }
    if a.records.len() != b.records.len() {
        ok = false;
    }
    for (x, y) in a.records.iter().zip(&b.records) {
        let same = x.step == y.step
            && x.train_loss.to_bits() == y.train_loss.to_bits()
            && x.train_acc.to_bits() == y.train_acc.to_bits()
            && x.val_loss.to_bits() == y.val_loss.to_bits()
            && x.val_acc.to_bits() == y.val_acc.to_bits();
        if !same {
            println!(
                "det-gate: eval record at step {} diverged: {x:?} vs {y:?}",
                x.step
            );
            ok = false;
            break;
        }
    }
    let csv_a = records_csv(&a.records);
    let csv_b = records_csv(&b.records);
    if csv_a != csv_b {
        println!("det-gate: CSV text diverged");
        ok = false;
    }
    if ok {
        println!(
            "det-gate: PASS ({} step losses + {} eval records bit-identical, CSV equal)",
            cfg.steps,
            a.records.len()
        );
    } else {
        println!("det-gate: FAIL");
        std::process::exit(1);
    }
}

/// Post-hoc analysis of a chronology CSV (deadline-truncated runs never
/// print their verdict): parse the recorded eval records, run the same
/// signature analyzer the live run uses.
fn analyze_csv(path: &Path) {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("analyze: cannot read {}: {e}", path.display());
        std::process::exit(2);
    });
    let records = parse_records_csv(&text).unwrap_or_else(|e| {
        eprintln!("analyze: {e}");
        std::process::exit(2);
    });
    if records.is_empty() {
        eprintln!("analyze: no records in {}", path.display());
        std::process::exit(2);
    }
    println!(
        "analyze: {} — {} eval records, steps {}..{}",
        path.display(),
        records.len(),
        records.first().unwrap().step,
        records.last().unwrap().step
    );
    let v = grokking::analyze(&records);
    match (v.memorization_step, v.val_acc_at_memorization) {
        (Some(s), Some(va)) => println!("memorization step: {s} (val_acc {va:.4} there)"),
        _ => println!("memorization step: none (train acc never reached 99%)"),
    }
    match v.generalization_step {
        Some(s) => println!("generalization step (val_acc >= 0.90): {s}"),
        None => println!("generalization step: none (val acc never reached 90%)"),
    }
    if v.signature_observed {
        println!("GROKKING SIGNATURE: OBSERVED");
    } else {
        println!("GROKKING SIGNATURE: NOT observed");
    }
    let r = records.last().unwrap();
    println!(
        "final @ step {}: train_loss={:.6} train_acc={:.4} val_loss={:.6} val_acc={:.4}",
        r.step, r.train_loss, r.train_acc, r.val_loss, r.val_acc
    );
}

/// The transition inspection: carry localization, per-layer activation
/// localization, attention shift over a recorded checkpoint stream — plus
/// the replay gate when a regenerated chronology is supplied.
/// The rung-2 exporter: a trained ternary checkpoint → a llama-arch
/// GGUF tempura serves through its validated forward_quantized path
/// (see `gguf_export` for the full mapping record). The `f32` flavor
/// is the stage-1 arch-parity file, `tq2_0` the stage-2 file.
fn export_cmd(flags: &[String]) {
    let mut checkpoint: Option<PathBuf> = None;
    let mut flavor = dashi_exp::gguf_export::ExportFlavor::Tq2_0;
    let mut out: Option<PathBuf> = None;
    let mut model_kind = "tiny".to_string();
    let mut verify = false;
    let mut it = flags.iter().peekable();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--checkpoint" => {
                checkpoint = it.next().map(PathBuf::from);
            }
            "--flavor" => {
                let val = it.next().map(String::as_str).unwrap_or("");
                flavor = dashi_exp::gguf_export::ExportFlavor::parse(val).unwrap_or_else(|e| {
                    eprintln!("export: {e}");
                    std::process::exit(2);
                });
            }
            "--out" => {
                out = it.next().map(PathBuf::from);
            }
            "--model" => {
                model_kind = it.next().cloned().unwrap_or_default();
            }
            // The round-trip gate as receipts: after the export, re-read
            // the file and verify EVERY tensor against the model (the
            // M2 form of the loader round-trip gate). tinymlm-only —
            // the tiny arm is the validated closed surface.
            "--verify" => {
                verify = true;
            }
            other => {
                eprintln!("export: unknown flag {other:?}");
                std::process::exit(2);
            }
        }
    }
    let checkpoint = checkpoint.unwrap_or_else(|| {
        eprintln!("export: --checkpoint <step-N.dshk> is required (a trained ternary model)");
        std::process::exit(2);
    });
    match model_kind.as_str() {
        "tinymlm" => {
            if verify && flavor != dashi_exp::gguf_export::ExportFlavor::Tq2_0 {
                eprintln!("export: --verify is the tq2_0 round-trip gate (pass --flavor tq2_0)");
                std::process::exit(2);
            }
            let out = out.unwrap_or_else(|| {
                let stem = checkpoint
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                PathBuf::from(format!("results/tinymlm-{stem}.gguf"))
            });
            let model = match dashi_exp::gguf_export::load_mlm_from_checkpoint(&checkpoint) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("export: cannot load {}: {e}", checkpoint.display());
                    std::process::exit(2);
                }
            };
            let n_params = model.params.param_count();
            match dashi_exp::gguf_export::export_gguf_mlm(&model, flavor, &out) {
                Ok(()) => {
                    let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
                    println!(
                        "export: {} ({n_params} params, flavor {:?}) -> {} ({size} bytes)",
                        checkpoint.display(),
                        flavor,
                        out.display()
                    );
                    if verify {
                        match dashi_exp::gguf_export::verify_mlm_round_trip(&model, flavor, &out) {
                            Ok(()) => println!(
                                "export: round-trip VERIFIED — every tensor re-reads bit-faithfully"
                            ),
                            Err(e) => {
                                eprintln!("export: round-trip FAILED: {e}");
                                std::process::exit(1);
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("export: {e}");
                    std::process::exit(1);
                }
            }
        }
        "tiny" | "tiny-ternary" => {
            if verify {
                eprintln!("export: --verify is the tinymlm arm's gate (the tiny arm is the validated closed surface)");
                std::process::exit(2);
            }
            let out = out.unwrap_or_else(|| {
                let stem = checkpoint
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                PathBuf::from(format!("results/grok-tern-{stem}.gguf"))
            });
            let model = match dashi_exp::gguf_export::load_model_from_checkpoint(&checkpoint) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("export: cannot load {}: {e}", checkpoint.display());
                    std::process::exit(2);
                }
            };
            let n_params = model.params.param_count();
            match dashi_exp::gguf_export::export_gguf(&model, flavor, &out) {
                Ok(()) => {
                    let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
                    println!(
                        "export: {} ({n_params} params, flavor {:?}) -> {} ({size} bytes)",
                        checkpoint.display(),
                        flavor,
                        out.display()
                    );
                }
                Err(e) => {
                    eprintln!("export: {e}");
                    std::process::exit(1);
                }
            }
        }
        other => {
            eprintln!("export: unknown --model {other:?} (expected tiny|tiny-ternary|tinymlm)");
            std::process::exit(2);
        }
    }
}

fn inspect_cmd(flags: &[String]) {
    let mut ckpt_dir = PathBuf::from("results/checkpoints-grok-long");
    let mut out_dir = PathBuf::from("results");
    let mut recorded = PathBuf::from("results/grok-long.csv");
    let mut replay: Option<PathBuf> = None;
    let mut allow_host_mismatch = false;
    let mut plan_name = "grok-long".to_string();
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i].as_str();
        let mut val = || {
            i += 1;
            flags.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("missing value for {key}");
                std::process::exit(2);
            })
        };
        match key {
            "--ckpt-dir" => ckpt_dir = PathBuf::from(val()),
            "--out-dir" => out_dir = PathBuf::from(val()),
            "--recorded-csv" => recorded = PathBuf::from(val()),
            "--replay-csv" => replay = Some(PathBuf::from(val())),
            "--allow-host-mismatch" => allow_host_mismatch = true,
            "--plan" => plan_name = val().to_string(),
            _ => {
                eprintln!("unknown inspect flag {key}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let plan = match plan_name.as_str() {
        "grok-long" => dashi_exp::inspect::InspectPlan::grok_long(&ckpt_dir),
        "grok-tern" => dashi_exp::inspect::InspectPlan::grok_tern(&ckpt_dir),
        _ => {
            eprintln!("unknown plan {plan_name:?} (expected grok-long|grok-tern)");
            std::process::exit(2);
        }
    };
    println!("inspect: plan: {plan_name}");
    println!("inspect: config: {}", plan.cfg.one_line());
    println!("inspect: checkpoint stream: {}", ckpt_dir.display());
    match dashi_exp::inspect::write_outputs(
        &plan,
        &out_dir,
        Some(&recorded),
        replay.as_deref(),
        allow_host_mismatch,
    ) {
        Ok(()) => {
            for name in [
                "inspection-carry.csv",
                "inspection-layers.csv",
                "inspection-attn.csv",
                "inspection-offsets.csv",
                "inspection-sums.csv",
                "inspection-summary.md",
            ] {
                println!("inspect: wrote {}", out_dir.join(name).display());
            }
        }
        Err(e) => {
            eprintln!("inspect: {e}");
            std::process::exit(1);
        }
    }
}

/// `wnorm`: the weight-statistics trajectory harness (dashi #3 item 2) —
/// per-tensor latent/quantized/noise norms across a recorded checkpoint
/// stream; both the pre-v2 `.bin` fossil and the v2/v3 stores load.
fn wnorm_cmd(flags: &[String]) {
    let mut ckpt_dir = PathBuf::from("results/checkpoints-grok-tern/run-2416795373");
    let mut out_dir = PathBuf::from("results");
    let mut model = "tiny-ternary".to_string();
    let mut steps_spec = "500:60000:500".to_string();
    let mut lr = 1e-3f32;
    let mut wd = 0.1f32;
    let mut tag = "wnorm".to_string();
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i].as_str();
        let mut val = || {
            i += 1;
            flags.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("missing value for {key}");
                std::process::exit(2);
            })
        };
        match key {
            "--ckpt-dir" => ckpt_dir = PathBuf::from(val()),
            "--out-dir" => out_dir = PathBuf::from(val()),
            "--model" => model = val().to_string(),
            "--steps" => steps_spec = val().to_string(),
            "--lr" => lr = val().parse().unwrap_or_else(|_| panic!("bad --lr")),
            "--wd" => wd = val().parse().unwrap_or_else(|_| panic!("bad --wd")),
            "--tag" => tag = val().to_string(),
            _ => {
                eprintln!("unknown wnorm flag {key}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let mut cfg = dashi_exp::grokking::GrokConfig::default();
    cfg.model =
        dashi_exp::grokking::ModelKind::parse(&model).unwrap_or_else(|e| panic!("--model: {e}"));
    let steps =
        dashi_exp::wnorm::parse_steps(&steps_spec).unwrap_or_else(|e| panic!("--steps: {e}"));
    let plan = dashi_exp::wnorm::WnormPlan {
        config: cfg.tiny_config(),
        ckpt_dir,
        steps,
        lr,
        wd,
    };
    println!("wnorm: config: {}", cfg.one_line());
    println!("wnorm: stream: {}", plan.ckpt_dir.display());
    println!("wnorm: {} checkpoints", plan.steps.len());
    match dashi_exp::wnorm::write_outputs(&plan, &out_dir, &tag) {
        Ok(()) => {
            for name in [
                format!("{tag}-wnorm-tensors.csv"),
                format!("{tag}-wnorm-steps.csv"),
                format!("{tag}-wnorm-summary.md"),
            ] {
                println!("wnorm: wrote {}", out_dir.join(name).display());
            }
        }
        Err(e) => {
            eprintln!("wnorm: {e}");
            std::process::exit(1);
        }
    }
}

/// `curv`: the val-curvature harness — finite-difference dynamics of a
/// recorded eval chronology, with an optional transition-anchored join
/// across two arms on a common relative axis.
fn curv_cmd(flags: &[String]) {
    let mut csvs: Vec<PathBuf> = Vec::new();
    let mut centers: Vec<u64> = Vec::new();
    let mut half = 3500u64;
    let mut out_dir = PathBuf::from("results");
    let mut tag = "curv".to_string();
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i].as_str();
        let mut val = || {
            i += 1;
            flags.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("missing value for {key}");
                std::process::exit(2);
            })
        };
        match key {
            "--csv" => csvs.push(PathBuf::from(val())),
            "--center" => {
                let spec = val();
                centers = spec
                    .split(':')
                    .map(|p| {
                        p.parse()
                            .unwrap_or_else(|_| panic!("bad --center {spec:?}"))
                    })
                    .collect();
            }
            "--half" => half = val().parse().unwrap_or_else(|_| panic!("bad --half")),
            "--out-dir" => out_dir = PathBuf::from(val()),
            "--tag" => tag = val().to_string(),
            _ => {
                eprintln!("unknown curv flag {key}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if csvs.is_empty() || centers.is_empty() {
        eprintln!("curv: needs --csv <a.csv> [--csv <b.csv>] --center <c>[:<c2>] [--half N]");
        std::process::exit(2);
    }
    if centers.len() != csvs.len() {
        eprintln!(
            "curv: one --center per --csv (got {} csvs, {} centers)",
            csvs.len(),
            centers.len()
        );
        std::process::exit(2);
    }
    let parse = |p: &Path| -> Vec<dashi_exp::curv::EvalRow> {
        let text =
            std::fs::read_to_string(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        dashi_exp::curv::parse_csv(&text).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()))
    };
    let mut tables = Vec::new();
    let mut summaries = String::new();
    for (path, &center) in csvs.iter().zip(&centers) {
        let rows = parse(path);
        let (table, summary) = dashi_exp::curv::curvature(&rows, center, half)
            .unwrap_or_else(|e| panic!("curv {}: {e}", path.display()));
        summaries.push_str(&format!(
            "## {} (center {})\n\n{}\n",
            path.display(),
            center,
            summary
        ));
        tables.push(table);
    }
    let mut out = String::from(dashi_exp::curv::CURV_HEADER);
    for t in &tables {
        for r in t {
            out.push_str(&r.csv_line());
        }
        out.push('\n');
    }
    if tables.len() == 2 {
        out.push_str(&dashi_exp::curv::aligned_join(&tables[0], &tables[1]));
    }
    let path = out_dir.join(format!("{tag}-curv.csv"));
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(&path, &out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    std::fs::write(out_dir.join(format!("{tag}-curv-summary.md")), &summaries)
        .unwrap_or_else(|e| panic!("write summary: {e}"));
    println!("curv: wrote {} (+ summary)", path.display());
    print!("{summaries}");
}

/// The Fourier-mode decomposition of the readout through the transition:
/// mode spectra, Nanda-style restricted-loss progress measures, and the
/// error-mode decomposition over a recorded checkpoint stream — plus the
/// replay gate when a regenerated chronology is supplied.
fn fourier_cmd(flags: &[String]) {
    let mut ckpt_dir = PathBuf::from("results/checkpoints-grok-long");
    let mut out_dir = PathBuf::from("results");
    let mut recorded = PathBuf::from("results/grok-long.csv");
    let mut replay: Option<PathBuf> = None;
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i].as_str();
        let mut val = || {
            i += 1;
            flags.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("missing value for {key}");
                std::process::exit(2);
            })
        };
        match key {
            "--ckpt-dir" => ckpt_dir = PathBuf::from(val()),
            "--out-dir" => out_dir = PathBuf::from(val()),
            "--recorded-csv" => recorded = PathBuf::from(val()),
            "--replay-csv" => replay = Some(PathBuf::from(val())),
            _ => {
                eprintln!("unknown fourier flag {key}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let plan = dashi_exp::fourier::FourierPlan::grok_long(&ckpt_dir);
    println!("fourier: config: {}", plan.cfg.one_line());
    println!("fourier: checkpoint stream: {}", ckpt_dir.display());
    match dashi_exp::fourier::write_outputs(&plan, &out_dir, Some(&recorded), replay.as_deref()) {
        Ok(()) => {
            for name in [
                "fourier-modes.csv",
                "fourier-error-modes.csv",
                "fourier-progress.csv",
                "fourier-waves.csv",
                "fourier-summary.md",
            ] {
                println!("fourier: wrote {}", out_dir.join(name).display());
            }
        }
        Err(e) => {
            eprintln!("fourier: {e}");
            std::process::exit(1);
        }
    }
}

/// The bin-40 ablation of the plateau readout: zero Fourier bins of the
/// aligned answer wave (k=40 plus controls), reconstruct, measure.
fn ablate_cmd(flags: &[String]) {
    let (ckpt_dir, out_dir, recorded, replay) = parse_stream_flags(flags, "ablate");
    let plan = dashi_exp::fourier::AblationPlan::grok_long(&ckpt_dir);
    println!("ablate: config: {}", plan.cfg.one_line());
    println!("ablate: checkpoint stream: {}", ckpt_dir.display());
    match dashi_exp::fourier::write_ablation_outputs(
        &plan,
        &out_dir,
        Some(&recorded),
        replay.as_deref(),
    ) {
        Ok(()) => {
            for name in [
                "bin40-ablation.csv",
                "bin40-ablation-offsets.csv",
                "bin40-ablation-summary.md",
            ] {
                println!("ablate: wrote {}", out_dir.join(name).display());
            }
        }
        Err(e) => {
            eprintln!("ablate: {e}");
            std::process::exit(1);
        }
    }
}

/// The l1.ffn SVD/rank trajectory across the transition: weight spectra,
/// activation-delta rank, top-direction Fourier projections.
fn svd_cmd(flags: &[String]) {
    // --plan selects the trajectory (grok-long is the recorded default);
    // the remaining flags go to the shared stream-flag parser
    let mut plan_name = "grok-long".to_string();
    let stream_flags: Vec<String> = flags
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            if f == "--plan" {
                plan_name = flags.get(i + 1).cloned().unwrap_or_else(|| {
                    eprintln!("missing value for --plan");
                    std::process::exit(2);
                });
                None
            } else if i > 0 && flags[i - 1] == "--plan" {
                None
            } else {
                Some(f.clone())
            }
        })
        .collect();
    let (ckpt_dir, out_dir, recorded, replay) = parse_stream_flags(&stream_flags, "svd");
    let plan = match plan_name.as_str() {
        "grok-long" => dashi_exp::svd::SvdPlan::grok_long(&ckpt_dir),
        "grok-tern" => dashi_exp::svd::SvdPlan::grok_tern(&ckpt_dir),
        _ => {
            eprintln!("unknown plan {plan_name:?} (expected grok-long|grok-tern)");
            std::process::exit(2);
        }
    };
    println!("svd: plan: {plan_name}");
    println!("svd: config: {}", plan.cfg.one_line());
    println!("svd: checkpoint stream: {}", ckpt_dir.display());
    match dashi_exp::svd::write_svd_outputs(&plan, &out_dir, Some(&recorded), replay.as_deref()) {
        Ok(()) => {
            for name in [
                "svd-trajectory.csv",
                "svd-trajectory-dirfourier.csv",
                "svd-trajectory-summary.md",
            ] {
                println!("svd: wrote {}", out_dir.join(name).display());
            }
        }
        Err(e) => {
            eprintln!("svd: {e}");
            std::process::exit(1);
        }
    }
}

/// The inspect-style checkpoint flags shared by the fourier/ablate/svd
/// subcommands: `--ckpt-dir`, `--out-dir`, `--recorded-csv`,
/// `--replay-csv` (`--allow-host-mismatch` is inspect-only — these
/// subcommands run the plain replay gate).
fn parse_stream_flags(flags: &[String], cmd: &str) -> (PathBuf, PathBuf, PathBuf, Option<PathBuf>) {
    let mut ckpt_dir = PathBuf::from("results/checkpoints-grok-long");
    let mut out_dir = PathBuf::from("results");
    let mut recorded = PathBuf::from("results/grok-long.csv");
    let mut replay: Option<PathBuf> = None;
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i].as_str();
        let mut val = || {
            i += 1;
            flags.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("missing value for {key}");
                std::process::exit(2);
            })
        };
        match key {
            "--ckpt-dir" => ckpt_dir = PathBuf::from(val()),
            "--out-dir" => out_dir = PathBuf::from(val()),
            "--recorded-csv" => recorded = PathBuf::from(val()),
            "--replay-csv" => replay = Some(PathBuf::from(val())),
            _ => {
                eprintln!("unknown {cmd} flag {key}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    (ckpt_dir, out_dir, recorded, replay)
}

fn run_pilot(cfg: &GrokConfig, stem: &Path) {
    let mut out = Some(RunOutput::create(stem, cfg).expect("output"));
    if let Some(o) = out.as_mut() {
        o.log_line(&format!("[start] {}", cfg.one_line()));
        o.log_line(&format!("[host] {}", grokking::host_provenance()));
    }
    let t0 = Instant::now();
    let result = grokking::run(cfg, &mut out);
    let elapsed = t0.elapsed();
    if let Some(o) = out.as_mut() {
        o.log_line(&format!(
            "[done] wall {}",
            grokking::format_duration(elapsed)
        ));
        o.finish().expect("finish");
    }
    print_verdict(cfg, stem, &result, elapsed);
}

/// A continuation/branch segment: load the parent's resume checkpoint,
/// continue under `cfg` (identical = a bit-identical resume; modified =
/// a step-N branch), and record the parent citation in the segment's
/// manifest.
fn run_segment(cfg: &GrokConfig, stem: &Path, resume_path: &Path, parent_manifest: &Path) {
    let prov = dashi_exp::branch::ParentProvenance::load(cfg, resume_path, parent_manifest)
        .unwrap_or_else(|e| {
            eprintln!("segment: {e}");
            std::process::exit(2);
        });
    let start = grokking::start_resumed(cfg, resume_path).unwrap_or_else(|e| {
        eprintln!("segment: {e}");
        std::process::exit(2);
    });
    println!(
        "=== {} from step {} of run {:?} ===",
        prov.kind(),
        prov.step,
        prov.run
    );
    println!("parent fingerprint: {:#018x}", prov.fingerprint);
    println!("parent config: {}", prov.config_line);
    if prov.delta.is_empty() {
        println!("delta: - (a pure resume — the continuation must be bit-identical)");
    } else {
        println!("delta: {}", prov.delta);
    }

    let mut out = Some(RunOutput::create_segment(stem, cfg, &prov).expect("output"));
    if let Some(o) = out.as_mut() {
        o.log_line(&format!("[start] {}", cfg.one_line()));
        o.log_line(&format!(
            "[{}] from step {} of run {:?} (parent fingerprint {:#018x})",
            prov.kind(),
            prov.step,
            prov.run,
            prov.fingerprint
        ));
        if !prov.delta.is_empty() {
            o.log_line(&format!("[delta] {}", prov.delta));
        }
        o.log_line(&format!("[host] {}", grokking::host_provenance()));
    }
    let t0 = Instant::now();
    let result = grokking::run_resumed(cfg, start, &mut out);
    let elapsed = t0.elapsed();
    if let Some(o) = out.as_mut() {
        o.log_line(&format!(
            "[done] wall {}",
            grokking::format_duration(elapsed)
        ));
        o.finish().expect("finish");
    }
    print_verdict(cfg, stem, &result, elapsed);
}

fn print_verdict(
    cfg: &GrokConfig,
    stem: &Path,
    result: &grokking::RunResult,
    elapsed: std::time::Duration,
) {
    let v = &result.verdict;
    println!("=== grokking pilot: {} ===", stem.display());
    println!("config: {}", cfg.one_line());
    println!(
        "wall: {} ({:.1} steps/s)",
        grokking::format_duration(elapsed),
        result.step_losses.len().max(1) as f32 / elapsed.as_secs_f32()
    );
    match (v.memorization_step, v.val_acc_at_memorization) {
        (Some(s), Some(va)) => println!("memorization step: {s} (val_acc {va:.4} there)"),
        _ => println!("memorization step: none (train acc never reached 99%)"),
    }
    match v.generalization_step {
        Some(s) => println!("generalization step (val_acc >= 0.90): {s}"),
        None => println!("generalization step: none (val acc never reached 90%)"),
    }
    if let Some(r) = result.records.last() {
        println!(
            "final @ step {}: train_loss={:.6} train_acc={:.4} val_loss={:.6} val_acc={:.4}",
            r.step, r.train_loss, r.train_acc, r.val_loss, r.val_acc
        );
    }
    if v.signature_observed {
        println!("GROKKING SIGNATURE: OBSERVED");
    } else {
        println!("GROKKING SIGNATURE: NOT observed");
    }
}
