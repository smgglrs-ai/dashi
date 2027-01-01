//! The offloaded step-time benchmark (dashi #4): the pure `batch_step`
//! rate at a recorded shape, JIT-warmed, `Instant`-timed over a fixed
//! batch — the step-decomposition instrument for the wiring rungs (the
//! change-acceptance ruling: measured numbers land with the change).
//! The CPU reference arm times the production per-sequence form over
//! the same batch, so one run records both arms of the step class.
//!
//! `offload_bench [d_model d_ff seqs steps]` — defaults are the
//! recorded arm shape (128/512/64 seqs × 4 tokens, 100 steps).

use dashi_data::SplitMix64;
use dashi_model::tiny::gpu_offload::GpuOffload;
use dashi_model::tiny::{TinyConfig, TinyModel};

fn main() {
    let mut args = std::env::args().skip(1);
    let d: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(128);
    let f: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(512);
    let seqs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(64);
    let steps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(100);
    let c = TinyConfig {
        vocab: 98,
        d_model: d,
        n_heads: 4,
        n_layers: 2,
        d_ff: f,
        max_seq: 8,
        seed: 0x5EED_0F,
        ternary: true,
    };
    let model = TinyModel::new(c);
    let mut rng = SplitMix64::new(0xBADC_0DE);
    let batch: Vec<Vec<u32>> = (0..seqs)
        .map(|_| (0..4).map(|_| (rng.uniform(0.0, 98.0)) as u32).collect())
        .collect();
    let d_loss = 1.0 / seqs as f32;

    // the CPU reference: the production per-sequence form (the det-gate's
    // arm B), gradient-accumulated exactly like train_batch_cpu
    {
        let t0 = std::time::Instant::now();
        let mut grad_acc = vec![0.0f32; model.params.param_count()];
        for _ in 0..steps.max(10).min(10) {
            for s in 0..seqs {
                let (_, grads) = model.loss_and_backward(&batch[s], d_loss);
                for (a, g) in grad_acc.iter_mut().zip(&grads) {
                    *a += *g;
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "offload-bench: cpu per-sequence form: {:.3} ms/step (10 steps, d={d} f={f} b={seqs})",
            dt * 1e3 / 10.0
        );
    }

    let mut off = GpuOffload::new(&model, seqs).expect("offload init");
    // TWO warmup batch_steps pay the one-time costs before the timed
    // loop: the first pays the cutile JIT (eager), the second pays the
    // graph-capture sweep (step 2 = the one-time record+instantiate of
    // every window graph; every later step is a pure replay) — printed
    // separately so the timed loop measures the steady-state step rate
    // (the graph-class round: comparable to the pre-graph bench).
    let t_eager = std::time::Instant::now();
    let _ = off.batch_step(&model, &batch, d_loss);
    let eager_ms = t_eager.elapsed().as_secs_f64() * 1e3;
    let t_cap = std::time::Instant::now();
    let _ = off.batch_step(&model, &batch, d_loss);
    let capture_ms = t_cap.elapsed().as_secs_f64() * 1e3;
    assert!(
        off.capture_active(),
        "graph capture did not engage — the bench would measure the eager path"
    );
    println!(
        "offload-bench: warmup1 (eager+JIT) {eager_ms:.1} ms, warmup2 (capture sweep) {capture_ms:.1} ms (one-time)"
    );
    let t0 = std::time::Instant::now();
    for _ in 0..steps {
        let _ = off.batch_step(&model, &batch, d_loss);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "offload-bench: gpu offloaded batch_step: {:.3} ms/step ({steps} steps, d={d} f={f} b={seqs}, 256-token batch)",
        dt * 1e3 / steps as f64
    );
}
