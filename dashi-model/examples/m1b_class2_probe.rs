//! The M1b class-2 input-side probe (dashi #4): the batched
//! composition's per-site gradient bits vs the OFF arm's own per-seq
//! fold, in its OWN process (the wedge discipline). Runs BOTH tiers:
//! first the CPU fallback (no GPU init — the composition test's own
//! tier, localized per site), then the GPU arm (after
//! `tinymlm_gpu::init`) — the det-gate's localization scalpel.

use dashi_model::tinymlm::{TinyMLM, TinyMLMConfig};

fn site_names(n_layers: usize) -> Vec<String> {
    let mut v = vec!["tok_emb".to_string()];
    for l in 0..n_layers {
        v.push(format!("l{l}.attn_norm"));
        for s in ["f", "c", "g", "o"] {
            v.push(format!("l{l}.mixer.w_{s}"));
            v.push(format!("l{l}.mixer.gain_{s}"));
            v.push(format!("l{l}.mixer.b_{s}"));
        }
        v.push(format!("l{l}.ffn_norm"));
        for s in ["gate", "up", "down"] {
            v.push(format!("l{l}.ffn.w_{s}"));
            v.push(format!("l{l}.ffn.gain_{s}"));
        }
    }
    v.push("final_norm".to_string());
    v.push("lm_head".to_string());
    v
}

fn main() {
    let shape = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "science".to_string());
    let (cfg, b) = if shape == "small" {
        (
            TinyMLMConfig {
                vocab: 16,
                d_model: 32,
                n_layers: 2,
                d_ff: 64,
                max_seq: 64,
                seed: 0x7175CE,
            },
            8usize,
        )
    } else {
        (
            TinyMLMConfig {
                vocab: 98,
                d_model: 128,
                n_layers: 2,
                d_ff: 512,
                max_seq: 8,
                seed: 0x900D_5EED,
            },
            8usize,
        )
    };
    let t_len = 4usize;
    let model = TinyMLM::new(cfg);
    // a fixed batch (SplitMix64, the test's own draw form)
    let seqs: Vec<Vec<u32>> = (0..b)
        .map(|s| {
            let mut rng = dashi_data::SplitMix64::new(0xBA7C5 + s as u64);
            (0..t_len)
                .map(|_| (rng.next_u64() % model.config().vocab as u64) as u32)
                .collect()
        })
        .collect();
    let d_loss = 1.0 / b as f32;

    // the OFF arm's own per-seq fold (the reference — no GPU state)
    let mut loss_ref = 0.0f32;
    let mut grads_ref = vec![0.0f32; model.params.param_count()];
    for tokens in &seqs {
        let (loss, grads) = model.loss_and_backward(tokens, d_loss);
        loss_ref += loss;
        for (a, g) in grads_ref.iter_mut().zip(&grads) {
            *a += *g;
        }
    }

    let compare = |tag: &str, loss_b: f32, grads_b: &[f32]| {
        println!("== {tag} ==");
        println!(
            "  loss: ref {:.9} vs batched {:.9} (bits {})",
            loss_ref,
            loss_b,
            if loss_ref.to_bits() == loss_b.to_bits() {
                "MATCH"
            } else {
                "DIVERGED"
            }
        );
        let mut total_mm = 0usize;
        for name in site_names(model.config().n_layers) {
            let off = model.params.offset_of(&name);
            let len = model.params.view(&name).len();
            let mut mm = 0usize;
            let mut first_delta = f64::NAN;
            let mut max_rel = 0.0f64;
            for (a, x) in grads_ref[off..off + len]
                .iter()
                .zip(&grads_b[off..off + len])
            {
                if a.to_bits() != x.to_bits() {
                    mm += 1;
                    if first_delta.is_nan() {
                        first_delta = (*x - *a) as f64;
                    }
                    let rel = ((*x - *a) as f64) / (a.abs() as f64 + 1e-30);
                    if rel.abs() > max_rel {
                        max_rel = rel;
                    }
                }
            }
            if mm > 0 {
                println!(
                    "  {name}: {mm}/{len} mismatched (first delta {first_delta:+e}, max rel {max_rel:+e})"
                );
            }
            total_mm += mm;
        }
        println!("  total: {total_mm}/{} mismatched", grads_ref.len());
    };

    // tier 1: the CPU fallback (the GPU state absent)
    let (loss_f, grads_f) = model.batch_loss_and_backward(&seqs, d_loss);
    compare("cpu-fallback tier", loss_f, &grads_f);

    // tier 2: the GPU arm (init pays the JIT; anti-vacuity via the counters)
    match dashi_model::tinymlm_gpu::init(
        t_len,
        model.config().d_model,
        model.config().d_ff,
        model.config().n_layers,
        b,
        model.config().vocab,
    ) {
        Ok(()) => {
            println!(
                "gpu init OK (input_launches so far: {})",
                dashi_model::tinymlm_gpu::input_launches()
            );
            let (loss_g, grads_g) = dashi_model::tinymlm_gpu::batch_step(&model, &seqs, d_loss);
            println!(
                "  anti-vacuity: input {} (exp 1x{}x22={}), ffn {} (exp 1x{}x17={}), mixer {} (exp {}), head {} (exp 5)",
                dashi_model::tinymlm_gpu::input_launches(),
                model.config().n_layers,
                model.config().n_layers * 22,
                dashi_model::tinymlm_gpu::ffn_launches(),
                model.config().n_layers,
                model.config().n_layers * 17,
                dashi_model::tinymlm_gpu::batched_launches(),
                model.config().n_layers * 2,
                dashi_model::tinymlm_gpu::head_launches()
            );
            // tier-vs-tier: do the two arms produce the SAME (wrong) answer?
            let same = grads_f
                .iter()
                .zip(&grads_g)
                .filter(|(a, x)| a.to_bits() != x.to_bits())
                .count();
            println!(
                "  tier-vs-tier grads mismatch count: {same}/{}",
                grads_f.len()
            );
            compare("gpu arm", loss_g, &grads_g);
        }
        Err(e) => println!("gpu init FAILED: {e}"),
    }
}
