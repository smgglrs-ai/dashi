//! The tinymlm step-time benchmark (dashi #4 M1c): the pure
//! `batch_step` rate at the recorded science shape, JIT-warmed,
//! `Instant`-timed over fixed batches — the round's step-decomposition
//! instrument (the change-acceptance ruling: measured numbers land with
//! the change). The CPU reference arm times the production per-sequence
//! `loss_and_backward` + the harness gradient fold over the same
//! batches, so one run records BOTH arms of the step class with NO
//! eval-path amortization (the det-gate's ms/step folds the per-seq
//! eval records in; this bench isolates the train step).
//!
//! Also times the head block standalone (the final norm + lm_head +
//! softmax-CE fwd/bwd over random state at the same shape) so the
//! head's CPU share is measured directly, not inferred.
//!
//! `tinymlm_step_bench [d_model d_ff seqs steps vocab t_len]` —
//! defaults are the recorded science shape (128/512/64 seqs × 4
//! tokens, 98 vocab).

use dashi_data::SplitMix64;
use dashi_kernels::linear::{linear_backward, linear_forward};
use dashi_kernels::loss::{softmax_ce_backward, softmax_ce_forward};
use dashi_kernels::rmsnorm::{rmsnorm_backward_f32, rmsnorm_forward_f32};
use dashi_model::tinymlm::{TinyMLM, TinyMLMConfig};

fn main() {
    let mut args = std::env::args().skip(1);
    let d: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(128);
    let f: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(512);
    let seqs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(64);
    let steps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(30);
    let vocab: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(98);
    let t_len: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(4);
    let c = TinyMLMConfig {
        vocab,
        d_model: d,
        n_layers: 2,
        d_ff: f,
        max_seq: 8,
        seed: 0x5EED_0F,
    };
    let model = TinyMLM::new(c);
    let mut rng = SplitMix64::new(0xBADC_0DE);
    let batch: Vec<Vec<u32>> = (0..seqs)
        .map(|_| {
            (0..t_len)
                .map(|_| (rng.uniform(0.0, vocab as f64)) as u32)
                .collect()
        })
        .collect();
    let d_loss = 1.0 / seqs as f32;

    // the CPU reference: the production per-sequence form (the
    // det-gate's arm B discipline), gradient-accumulated exactly like
    // train_batch_cpu
    {
        let t0 = std::time::Instant::now();
        let mut grad_acc = vec![0.0f32; model.param_count()];
        let n = steps.max(10).min(10);
        for _ in 0..n {
            for s in 0..seqs {
                let (_, grads) = model.loss_and_backward(&batch[s], d_loss);
                for (a, g) in grad_acc.iter_mut().zip(&grads) {
                    *a += *g;
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "tinymlm-step-bench: cpu per-sequence form: {:.3} ms/step ({} steps, d={d} f={f} v={vocab} b={seqs})",
            dt * 1e3 / n as f64,
            n,
        );
    }

    // the head block standalone (the CPU cost this shape pays per step:
    // per seq per position the final-norm rmsnorm + the lm_head linear
    // fwd, the softmax-CE fwd, then the CE bwd + linear bwd + rmsnorm
    // bwd — the production kernels at the production loop shapes)
    {
        let positions = t_len - 1;
        let m = t_len * d;
        let bm = seqs * m;
        let mut x_final = vec![0.0f32; bm];
        let mut normed_f = vec![0.0f32; bm];
        let mut logits = vec![0.0f32; seqs * t_len * vocab];
        let mut w_final = vec![0.0f32; d];
        let mut w_lm = vec![0.0f32; vocab * d];
        let mut g = SplitMix64::new(0x5EED_0F);
        for x in x_final.iter_mut() {
            *x = g.uniform(-2.0, 2.0) as f32;
        }
        for x in w_final.iter_mut() {
            *x = g.uniform(-1.0, 1.0) as f32;
        }
        for x in w_lm.iter_mut() {
            *x = g.uniform(-1.0, 1.0) as f32;
        }
        for x in logits.iter_mut() {
            *x = g.uniform(-4.0, 4.0) as f32;
        }
        let tokens: Vec<Vec<u32>> = batch.clone();
        let mut d_resid = vec![0.0f32; bm];
        let mut grads = vec![0.0f32; vocab * d + d];
        let t0 = std::time::Instant::now();
        let n = steps.max(10).min(10);
        for _ in 0..n {
            for s in 0..seqs {
                for t in 0..t_len {
                    rmsnorm_forward_f32(
                        &x_final[s * m + t * d..s * m + (t + 1) * d],
                        &w_final,
                        1e-6,
                        &mut normed_f[s * m + t * d..s * m + (t + 1) * d],
                    );
                    linear_forward(
                        vocab,
                        d,
                        &normed_f[s * m + t * d..s * m + (t + 1) * d],
                        &w_lm,
                        &mut logits
                            [s * t_len * vocab + t * vocab..s * t_len * vocab + (t + 1) * vocab],
                    );
                }
                let mut l = 0.0f32;
                for t in 0..positions {
                    softmax_ce_forward(
                        &logits[s * t_len * vocab + t * vocab..s * t_len * vocab + (t + 1) * vocab],
                        tokens[s][t + 1],
                        &mut l,
                    );
                }
                let mut d_logits_row = vec![0.0f32; vocab];
                let mut d_normed_f_row = vec![0.0f32; d];
                let mut d_sub = vec![0.0f32; d];
                let mut d_w_lm = vec![0.0f32; vocab * d];
                let mut d_w_norm = vec![0.0f32; d];
                let d_ce = d_loss / positions as f32;
                for t in 0..positions {
                    softmax_ce_backward(
                        &logits[s * t_len * vocab + t * vocab..s * t_len * vocab + (t + 1) * vocab],
                        tokens[s][t + 1],
                        d_ce,
                        &mut d_logits_row,
                    );
                    linear_backward(
                        vocab,
                        d,
                        &normed_f[s * m + t * d..s * m + (t + 1) * d],
                        &w_lm,
                        &d_logits_row,
                        &mut d_normed_f_row,
                        &mut d_w_lm,
                    );
                    rmsnorm_backward_f32(
                        &x_final[s * m + t * d..s * m + (t + 1) * d],
                        &w_final,
                        1e-6,
                        &d_normed_f_row,
                        &mut d_sub,
                        &mut d_w_norm,
                    );
                    d_resid[s * m + t * d..s * m + (t + 1) * d].copy_from_slice(&d_sub);
                    for (a, x) in grads.iter_mut().zip(&d_w_lm) {
                        *a += *x;
                    }
                    for (a, x) in grads[vocab * d..].iter_mut().zip(&d_w_norm) {
                        *a += *x;
                    }
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "tinymlm-step-bench: cpu head block standalone: {:.3} ms/step (fwd+bwd, {} steps)",
            dt * 1e3 / n as f64,
            n,
        );
    }

    // the batched ON arm: init pays the JIT, one warmup step, then the
    // timed loop — prints the window decomposition + the anti-vacuity
    // counts
    match dashi_model::tinymlm_gpu::init(t_len, d, f, 2, seqs, vocab) {
        Ok(()) => {
            let _ = dashi_model::tinymlm_gpu::batch_step(&model, &batch, d_loss);
            let t0 = std::time::Instant::now();
            for _ in 0..steps {
                let _ = dashi_model::tinymlm_gpu::batch_step(&model, &batch, d_loss);
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "tinymlm-step-bench: gpu batched form: {:.3} ms/step ({} steps)",
                dt * 1e3 / steps as f64,
                steps,
            );
            println!(
                "tinymlm-step-bench: windows/step: mixer {:.3} ms, input {:.3} ms, ffn {:.3} ms, head {:.3} ms; launches: mixer {}, input {}, ffn {}, head {} (exp {}/{}/{}/{})",
                dashi_model::tinymlm_gpu::batched_window_secs() * 1e3 / (steps + 1) as f64,
                dashi_model::tinymlm_gpu::input_window_secs() * 1e3 / (steps + 1) as f64,
                dashi_model::tinymlm_gpu::ffn_window_secs() * 1e3 / (steps + 1) as f64,
                dashi_model::tinymlm_gpu::head_window_secs() * 1e3 / (steps + 1) as f64,
                dashi_model::tinymlm_gpu::batched_launches(),
                dashi_model::tinymlm_gpu::input_launches(),
                dashi_model::tinymlm_gpu::ffn_launches(),
                dashi_model::tinymlm_gpu::head_launches(),
                (steps + 1) * 4,
                (steps + 1) * 44,
                (steps + 1) * 34,
                (steps + 1) * 5,
            );
        }
        Err(e) => println!("tinymlm-step-bench: gpu init FAILED: {e}"),
    }
}
