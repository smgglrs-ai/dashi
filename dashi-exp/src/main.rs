//! The experiment driver: `smoke`, `det-gate`, `run`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use dashi_exp::grokking::{
    self, records_csv, GrokConfig, RunOutput,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("smoke") => smoke(),
        Some("det-gate") => det_gate(),
        Some("run") => {
            let mut cfg = GrokConfig::default();
            let mut stem = PathBuf::from("results/grok-pilot");
            parse_flags(&args[2..], &mut cfg, &mut stem);
            run_pilot(&cfg, &stem);
        }
        _ => {
            eprintln!(
                "usage: dashi-exp <smoke|det-gate|run> [--steps N] [--wd F] [--frac F] \
                 [--lr F] [--eval-every N] [--tag NAME]"
            );
            std::process::exit(2);
        }
    }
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

fn parse_flags(flags: &[String], cfg: &mut GrokConfig, stem: &mut PathBuf) {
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
            "--eval-every" => cfg.eval_every = parse_flag_value(key, val()),
            "--tag" => {
                let tag = val().to_string();
                *stem = PathBuf::from(format!("results/grok-{tag}"));
            }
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

/// Determinism gate: the first 500 steps of the pilot config run TWICE —
/// the chronology (per-step losses, every eval record) must be
/// bit-identical, and the CSV text derived from it exactly equal.
fn det_gate() {
    let mut cfg = GrokConfig::default();
    cfg.steps = 500;
    cfg.eval_every = 250;
    let t0 = Instant::now();
    let a = grokking::run(&cfg, &mut None);
    let b = grokking::run(&cfg, &mut None);
    println!("det-gate: 2 x 500 steps in {:.1}s", t0.elapsed().as_secs_f32());

    let mut ok = a.step_losses.len() == b.step_losses.len() && a.step_losses.len() == 500;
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
            println!("det-gate: eval record at step {} diverged: {x:?} vs {y:?}", x.step);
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
        println!("det-gate: PASS (500 step losses + {} eval records bit-identical, CSV equal)", a.records.len());
    } else {
        println!("det-gate: FAIL");
        std::process::exit(1);
    }
}

fn run_pilot(cfg: &GrokConfig, stem: &Path) {
    let mut out = Some(RunOutput::create(stem, cfg).expect("output"));
    if let Some(o) = out.as_mut() {
        o.log_line(&format!("[start] {}", cfg.one_line()));
    }
    let t0 = Instant::now();
    let result = grokking::run(cfg, &mut out);
    let elapsed = t0.elapsed();
    if let Some(o) = out.as_mut() {
        o.log_line(&format!("[done] wall {}", grokking::format_duration(elapsed)));
        o.finish().expect("finish");
    }

    let v = &result.verdict;
    println!("=== grokking pilot: {} ===", stem.display());
    println!("config: {}", cfg.one_line());
    println!(
        "wall: {} ({:.1} steps/s)",
        grokking::format_duration(elapsed),
        cfg.steps as f32 / elapsed.as_secs_f32()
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
