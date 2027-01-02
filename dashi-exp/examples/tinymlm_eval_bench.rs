//! The tinymlm eval-path benchmark (dashi #4, the eval-path round):
//! the M1c decomposition's instrument for the eval share — the
//! per-seq eval (the production form the det-gate's OFF arm and every
//! analysis harness runs) vs the BATCHED eval (the M1b batched-step
//! pattern applied to the eval forward: the probes through
//! `TinyMLM::batch_logits` in `seqs`-sized chunks, the CE fold on
//! host) over the gate's own probe shape (5000 pairs: the 2000 + 3000
//! subsets), JIT-warmed, `Instant`-timed, BIT-COMPARED — the two
//! arms' `(loss, acc)` must be BIT-IDENTICAL (the det-gate's
//! ON≡OFF eval-record comparison is the authoritative gate; this is
//! the fast tripwire + the decomposition receipt: ~96% of the gate's
//! ms/step was amortized per-seq eval at the M1c tip).
//!
//! `tinymlm_eval_bench [d_model d_ff layers pairs batch vocab]` —
//! defaults are the recorded gate shape (128/512/2 layers, 5000
//! pairs, batch 64, vocab 98 = p 97 + 1).

use dashi_data::SplitMix64;
use dashi_model::lm::Lm;
use dashi_model::tinymlm::{TinyMLM, TinyMLMConfig};

fn main() {
    let mut args = std::env::args().skip(1);
    let d: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(128);
    let f: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(512);
    let layers: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(2);
    let pairs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(5000);
    let batch: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(64);
    let vocab: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(98);
    let p = (vocab - 1) as u32;
    let c = TinyMLMConfig {
        vocab,
        d_model: d,
        n_layers: layers,
        d_ff: f,
        max_seq: 8,
        seed: 0x5EED_0F,
    };
    let model = TinyMLM::new(c);
    let mut rng = SplitMix64::new(0xE7A1_5EED);
    let probes: Vec<(u32, u32)> = (0..pairs)
        .map(|_| {
            (
                rng.uniform(0.0, p as f32) as u32,
                rng.uniform(0.0, p as f32) as u32,
            )
        })
        .collect();

    // arm 1: the per-seq form (the production eval, verbatim)
    let t0 = std::time::Instant::now();
    let (l_seq, a_seq) = dashi_exp::grokking::eval_subset(&model, &probes, p);
    let seq_secs = t0.elapsed().as_secs_f64();

    // arm 2: the batched form (init pays the JIT + the warmup chunk,
    // then the timed pass) — cutile-only; the feature-off build runs
    // arm 1 alone
    #[cfg(feature = "cutile")]
    {
        match dashi_model::tinymlm_gpu::init(4, d, f, layers, batch, vocab) {
            Ok(()) => {
                // warmup (JIT-paid forms + steady-state caches)
                let warm: Vec<(u32, u32)> = probes.iter().take(batch).copied().collect();
                let _ = dashi_exp::grokking::eval_subset_batched(&model, &warm, p);
                let t0 = std::time::Instant::now();
                let (l_bat, a_bat) = dashi_exp::grokking::eval_subset_batched(&model, &probes, p);
                let bat_secs = t0.elapsed().as_secs_f64();
                let bit_same =
                    l_seq.to_bits() == l_bat.to_bits() && a_seq.to_bits() == a_bat.to_bits();
                println!(
                    "tinymlm-eval-bench: per-seq {:.3} s ({:.3} ms/probe) vs batched {:.3} s \
                     ({:.3} ms/probe) — {:.1}x over {} pairs at batch {batch}",
                    seq_secs,
                    seq_secs * 1e3 / pairs as f64,
                    bat_secs,
                    bat_secs * 1e3 / pairs as f64,
                    seq_secs / bat_secs.max(1e-9),
                    pairs,
                );
                println!(
                    "tinymlm-eval-bench: bit-compare {} — per-seq (loss {:.6}, acc {:.4}) vs \
                     batched (loss {:.6}, acc {:.4})",
                    if bit_same { "IDENTICAL" } else { "DIVERGED" },
                    l_seq,
                    a_seq,
                    l_bat,
                    a_bat,
                );
                if !bit_same {
                    std::process::exit(1);
                }
            }
            Err(e) => println!("tinymlm-eval-bench: gpu init FAILED: {e}"),
        }
    }
    #[cfg(not(feature = "cutile"))]
    {
        println!(
            "tinymlm-eval-bench: per-seq {:.3} s ({:.3} ms/probe) over {} pairs (feature-off \
             build: the batched arm needs --features cutile)",
            seq_secs,
            seq_secs * 1e3 / pairs as f64,
            pairs,
        );
    }
}
