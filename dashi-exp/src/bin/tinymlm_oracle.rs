//! The M3 bridge oracle — the TinyMLM two-engine gate (tempura#62 T1
//! exit criterion a; dashi #4 M2's cross-check consumer). Feature-gated
//! behind `serve-oracle` (the default workspace battery never builds
//! tempura-engine).
//!
//! Two forwards, one truth: the SAME trained anchor evaluated (a) by
//! dashi's own kernels straight from the replayed DSHK checkpoint (the
//! recorded cutile identity) and (b) by tempura's new MLGRU reference
//! forward from the exported GGUF — on the same probe sequences, token
//! ids in, response-position logits out. Teacher-forced CE + argmax
//! agreement (the org's ppl-over-token-agreement rule) — never
//! free-generation argmax as the gate.
//!
//! Stages (the dashi #2 serve-oracle pattern, the ternary loop's):
//! - **stage 1** (`--gguf` at the f32-flavor export): both sides
//!   compute the same dequantized trit·scale math through different
//!   kernels — the delta isolates the ARCHITECTURE mapping (the
//!   BitLinear sub-norm placement, the recurrence order, the residual
//!   folds, the name wiring) plus the train→serve transcendental seam
//!   (dashi's cutile-identity exp vs tempura's own). Expected: a tight
//!   band; a delta beyond it is a mapping bug.
//! - **stage 2** (`--gguf` at the tq2_0 export): adds exactly the one
//!   fp16 rounding of the per-tensor absmean scale (the recorded
//!   stage-2 seam; tempura's d=128 route dequantizes — no activation
//!   quantization on this route).
//!
//! Anti-vacuity: the `--recorded-ce` arm re-evaluates the dashi side
//! over the eval protocol's own 3000-pair stride subsample — the number
//! must reproduce the recorded eval line (val_loss=4.596737,
//! val_acc=0.0087 at step 200, the M1b/M2 record) before any band is
//! trusted. A dashi side that drifted from the recorded trajectory
//! invalidates the oracle.

use std::path::{Path, PathBuf};

use dashi_exp::gguf_export;
use dashi_exp::grokking::{encode, GrokConfig, GrokData};
use tempura_engine::model::InferenceModel;
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut gguf: Option<PathBuf> = None;
    let mut checkpoint: Option<PathBuf> = None;
    let mut limit: usize = usize::MAX;
    let mut recorded_ce = false;
    let mut it = args.iter().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--gguf" => gguf = it.next().map(PathBuf::from),
            "--checkpoint" => checkpoint = it.next().map(PathBuf::from),
            "--probes" => limit = it.next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX),
            "--recorded-ce" => recorded_ce = true,
            other => {
                eprintln!("unknown flag {other:?}");
                eprintln!(
                    "usage: tinymlm-oracle --gguf <file.gguf> --checkpoint <step-N.dshk> \
                     [--probes N] [--recorded-ce]"
                );
                std::process::exit(2);
            }
        }
    }
    let gguf = gguf.unwrap_or_else(|| {
        eprintln!("--gguf is required (the exported model)");
        std::process::exit(2);
    });
    let checkpoint = checkpoint.unwrap_or_else(|| {
        eprintln!("--checkpoint is required (the training-side anchor)");
        std::process::exit(2);
    });

    // ---- the dashi side: the trained model, dashi's own kernels ----
    let model = match gguf_export::load_mlm_from_checkpoint(&checkpoint) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("oracle: cannot load {}: {e}", checkpoint.display());
            std::process::exit(2);
        }
    };
    let v = model.config().vocab;
    let p = (v - 1) as u32;

    // ---- the tempura side: the exported GGUF, the MLGRU forward ----
    let tmodel = match tempura_engine::mlgru::MlgruModel::from_gguf(Path::new(&gguf)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("oracle: tempura cannot load {}: {e}", gguf.display());
            std::process::exit(1);
        }
    };
    let tcfg = tmodel.config().clone();
    println!(
        "oracle: tempura loaded {} (d={} ffn={} layers={} vocab={} ctx={})",
        gguf.display(),
        tcfg.hidden_size,
        tcfg.intermediate_size,
        tcfg.num_layers,
        tcfg.vocab_size,
        tcfg.max_seq_len,
    );

    // ---- the probe set: the recorded dataset identity's val split ----
    let mut gcfg = GrokConfig::default();
    gcfg.p = p;
    let data = GrokData::new(&gcfg);
    let probes: Vec<(u32, u32)> = data.val_pairs.into_iter().take(limit).collect();
    let eq = p; // token id p is '='
    println!("oracle: {} val probes (p={p}, full split)", probes.len());

    // Anti-vacuity: the dashi side must reproduce the recorded eval
    // line (the M1b/M2 anchor record) before the band means anything.
    if recorded_ce {
        let val_sample = dashi_exp::grokking::subsample(&probes, 3000);
        let (vl, va) = eval_subset_dashi(&model, &val_sample, p, v);
        println!(
            "oracle: recorded-protocol CE over the 3000-pair subsample = \
             val_loss={vl:.6} val_acc={va:.4} (recorded: 4.596737 / 0.0087)"
        );
    }

    let mut max_abs_diff = 0.0f32;
    let mut sum_abs_diff = 0.0f64;
    let mut worst: Option<(u32, u32, f32, f32)> = None;
    let mut ce_dashi = 0.0f64;
    let mut ce_served = 0.0f64;
    let mut argmax_agree = 0usize;
    let mut argmax_correct_dashi = 0usize;
    let mut argmax_correct_served = 0usize;

    for &(a, b) in &probes {
        let tokens = encode(a, b, p);
        // prompt = [a, b, '=']; the response position predicts s
        let prompt: [u32; 3] = [tokens[0], tokens[1], eq];
        let answer = tokens[3];

        // dashi: full forward, take the RESPONSE position's row
        let dlogits = model.forward(&tokens);
        let drow = &dlogits[dashi_exp::grokking::RESPONSE_POS * v..][..v];

        // tempura: fresh session per probe (independent sequences —
        // the session's carried state must not leak across probes)
        let mut session = InferenceSession::new(&tcfg, TraceLevel::Off, 42);
        let srow = tmodel.forward(&mut session, &prompt);

        debug_assert_eq!(drow.len(), srow.len());
        let mut d_max = -f32::INFINITY;
        let mut s_max = -f32::INFINITY;
        let mut d_arg = 0usize;
        let mut s_arg = 0usize;
        let mut d_sum = 0.0f32;
        let mut s_sum = 0.0f32;
        for j in 0..v {
            let dl = drow[j];
            let sl = srow[j];
            let diff = (dl - sl).abs();
            sum_abs_diff += diff as f64;
            if diff > max_abs_diff {
                max_abs_diff = diff;
                worst = Some((a, b, dl, sl));
            }
            d_sum += dl.exp();
            s_sum += sl.exp();
            if dl > d_max {
                d_max = dl;
                d_arg = j;
            }
            if sl > s_max {
                s_max = sl;
                s_arg = j;
            }
        }
        // CE = ln Z - logit[answer]
        let d_ce = d_sum.ln() as f64 - drow[answer as usize] as f64;
        let s_ce = s_sum.ln() as f64 - srow[answer as usize] as f64;
        ce_dashi += d_ce;
        ce_served += s_ce;
        if d_arg == s_arg {
            argmax_agree += 1;
        }
        if d_arg == answer as usize {
            argmax_correct_dashi += 1;
        }
        if s_arg == answer as usize {
            argmax_correct_served += 1;
        }
    }
    let n = probes.len() as f64;
    println!("oracle: probes                 = {}", probes.len());
    println!(
        "oracle: mean |Δlogit|          = {:.6}",
        sum_abs_diff / n / v as f64
    );
    println!("oracle: max  |Δlogit|          = {:.6}", max_abs_diff);
    if let Some((a, b, dl, sl)) = worst {
        println!("oracle: worst probe (a={a}, b={b}): dashi {dl:.6} vs served {sl:.6}");
    }
    println!("oracle: mean CE  dashi         = {:.6}", ce_dashi / n);
    println!("oracle: mean CE  served        = {:.6}", ce_served / n);
    println!(
        "oracle: mean ΔCE (served-dashi)= {:+.6}",
        (ce_served - ce_dashi) / n
    );
    let ratio = (ce_served / n) / (ce_dashi / n);
    println!(
        "oracle: CE ratio served/dashi = {:.6} (the standing band is ≤ 1.10)",
        ratio
    );
    println!(
        "oracle: argmax agreement       = {}/{} ({:.4}%)",
        argmax_agree,
        probes.len(),
        100.0 * argmax_agree as f64 / n
    );
    println!(
        "oracle: argmax correct  dashi  = {}/{} ({:.4}%)",
        argmax_correct_dashi,
        probes.len(),
        100.0 * argmax_correct_dashi as f64 / n
    );
    println!(
        "oracle: argmax correct  served = {}/{} ({:.4}%)",
        argmax_correct_served,
        probes.len(),
        100.0 * argmax_correct_served as f64 / n
    );
}

/// The recorded eval protocol (grokking.rs eval_subset, verbatim): the
/// stabilized softmax CE + accuracy at the response position.
fn eval_subset_dashi(
    model: &dashi_model::tinymlm::TinyMLM,
    pairs: &[(u32, u32)],
    p: u32,
    v: usize,
) -> (f32, f32) {
    let mut total_loss = 0.0f32;
    let mut correct = 0usize;
    let rp = dashi_exp::grokking::RESPONSE_POS;
    for &(a, b) in pairs {
        let tokens = encode(a, b, p);
        let logits = model.forward(&tokens);
        let row = &logits[rp * v..(rp + 1) * v];
        let target = tokens[rp + 1] as usize;
        let m = row.iter().fold(f32::NEG_INFINITY, |acc, &x| acc.max(x));
        let mut sum = 0.0f32;
        for &x in row {
            sum += (x - m).exp();
        }
        total_loss += (m + sum.ln()) - row[target];
        let mut best = 0usize;
        let mut best_v = row[0];
        for (i, &x) in row.iter().enumerate().skip(1) {
            if x > best_v {
                best = i;
                best_v = x;
            }
        }
        if best == target {
            correct += 1;
        }
    }
    (
        total_loss / pairs.len() as f32,
        correct as f32 / pairs.len() as f32,
    )
}
