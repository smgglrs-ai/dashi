//! The rung-3 serving oracle — the dashi-trains-tempura-serves bridge's
//! gate (dashi #2). Feature-gated behind `serve-oracle` (the default
//! workspace battery never builds tempura-engine).
//!
//! Two forwards, one truth: the SAME trained model evaluated (a) by
//! dashi's own kernels straight from the DSHK checkpoint and (b) by
//! tempura's validated `forward_quantized` path from the exported
//! GGUF — on the same probe sequences, token ids in, response-position
//! logits out. The comparison stages:
//!
//! - **stage 1** (`--gguf` pointing at the `f32`-flavor export): both
//!   sides compute the SAME math (dequantized `trit · scale` weights)
//!   through different kernels — the delta isolates the ARCHITECTURE
//!   mapping (RoPE-identity, sub-norm placement, SwiGLU branch, causal
//!   mask, tensor-name wiring). Expected: a tight band (different
//!   reduction orders, f32). A delta beyond it is a mapping bug —
//!   find it before trusting stage 2.
//! - **stage 2** (`--gguf` pointing at the `tq2_0` export): adds
//!   exactly the two recorded seams — the fp16 per-block scale
//!   rounding (one f16 rounding of the per-tensor absmean) and the
//!   serving-side activation quantization (TQ2_0's `vec_dot_type` is
//!   Q8K). The stage-2 − stage-1 delta MEASURES the seams;
//!   `TEMPURA_QMM_F32=1` (tempura's own bisect arm) attributes them.
//!
//! Probe set: the grok task's full val split (a pure function of the
//! recorded config — default seeds match the run), teacher-forced at
//! the response position. Per the org's ppl-over-token-agreement rule:
//! teacher-forced CE + argmax agreement, never free-generation argmax
//! as the gate.

use std::path::{Path, PathBuf};

use dashi_exp::gguf_export;
use dashi_exp::grokking::{encode, GrokConfig, GrokData};
use tempura_engine::gguf_loader::GgufLoader;
use tempura_engine::model::TransformerModel;
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut gguf: Option<PathBuf> = None;
    let mut checkpoint: Option<PathBuf> = None;
    let mut limit: usize = usize::MAX;
    // The serving route: `quantized` = tempura's typed/mmap path (TQ2_0
    // trit dots + Q8K activations — requires reduction dims ≡ 0 mod
    // 256); `f32` = the dequantizing loader route (tempura's corrected
    // C-vector-gated TQ2_0 decoder → f32 tensors → the f32 matmul
    // path — works at any shape, gates the PACKING and measures the
    // fp16-scale seam; the activation-quant seam is structurally absent
    // on this route).
    let mut route = String::from("quantized");
    let mut it = args.iter().skip(1).peekable();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--gguf" => gguf = it.next().map(PathBuf::from),
            "--checkpoint" => checkpoint = it.next().map(PathBuf::from),
            "--probes" => limit = it.next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX),
            "--route" => route = it.next().cloned().unwrap_or_default(),
            other => {
                eprintln!("unknown flag {other:?}");
                eprintln!(
                    "usage: dashi-oracle --gguf <file.gguf> --checkpoint <step-N.dshk> \
                     [--probes N] [--route quantized|f32]"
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
        eprintln!("--checkpoint is required (the training-side model)");
        std::process::exit(2);
    });

    // ---- the dashi side: the trained model, dashi's own kernels ----
    let model = match gguf_export::load_model_from_checkpoint(&checkpoint) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("oracle: cannot load {}: {e}", checkpoint.display());
            std::process::exit(2);
        }
    };
    let p = (model.config().vocab - 1) as u32;
    let v = model.config().vocab;

    // ---- the tempura side: the exported GGUF, tempura's own path ----
    let gg = match route.as_str() {
        "quantized" => GgufLoader::from_file_quantized(Path::new(&gguf)),
        "f32" => GgufLoader::from_file(Path::new(&gguf)),
        other => {
            eprintln!("unknown route {other:?} (expected quantized|f32)");
            std::process::exit(2);
        }
    };
    let gg = match gg {
        Ok(g) => g,
        Err(e) => {
            eprintln!("oracle: tempura cannot load {}: {e}", gguf.display());
            std::process::exit(1);
        }
    };
    let tcfg = gg.config.clone();
    let qweights = gg.to_quantized_weights();
    let pipeline = KernelPipeline::cpu_verified();
    let mut tmodel = TransformerModel::new(tcfg.clone(), pipeline);
    tmodel.quantized_weights = Some(qweights);
    println!(
        "oracle: {} loaded via the {route} route (hidden={} layers={} heads={} vocab={})",
        gguf.display(),
        tcfg.hidden_size,
        tcfg.num_layers,
        tcfg.num_attention_heads,
        tcfg.vocab_size
    );

    // ---- the probe set: the recorded dataset identity's val split ----
    let mut gcfg = GrokConfig::default();
    gcfg.p = p;
    let data = GrokData::new(&gcfg);
    let probes: Vec<(u32, u32)> = data.val_pairs.into_iter().take(limit).collect();
    let eq = p; // token id p is '='
    println!("oracle: {} val probes (p={p}, full split)", probes.len());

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

        // dashi: full forward, take the LAST position's row
        let dlogits = model.forward(&prompt);
        let drow = &dlogits[(prompt.len() - 1) * v..prompt.len() * v];

        // tempura: fresh session per probe (independent sequences —
        // the session's KV state must not leak across probes)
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
