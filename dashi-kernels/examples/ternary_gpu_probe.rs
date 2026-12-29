//! dashi #4 rung 1 — the ternary GPU kernel's gate battery (GB10 sm_121).
//!
//! Runs the batched cuTile ternary accumulate against the f32 CPU
//! reference (the production per-token call form). Gates, all fail-closed
//! (the process exit code IS the gate — an UNRUN harness is a vacuous
//! pass):
//!
//! - **G1 bit-exact forward**: GPU vs CPU, `to_bits()` per element, over
//!   the class shapes `(n,k) ∈ {(128,128), (512,128), (128,512)}` at the
//!   step-class token count (256 = B64 × SEQ_LEN 4) AND the genericity
//!   shapes `(1,1), (3,5), (8,4)`; two input draw classes (realistic ±3,
//!   stress ±100).
//! - **G2 GPU determinism**: two launches on identical inputs are
//!   bit-identical (the no-atomics argument, gated empirically).
//! - **G3 anti-vacuity**: the ternary code histogram is non-degenerate
//!   (all three codes present), outputs carry energy, and a
//!   fault-injected arm MUST trip the comparison — proving G1 sees real
//!   data.
//! - **G4 throughput** (the change-acceptance ruling: measured numbers
//!   land with the change): the per-step workload of the recorded
//!   grokking recipe (8×128×128 + 4×512×128 + 2×128×512 @ 256 tokens),
//!   GPU kernel-only (CUDA events, warm JIT, async pipeline) vs the same
//!   workload through the CPU production kernel; plus the offload
//!   decomposition (H2D / kernel / D2H) that rung 2's bridge design
//!   consumes.
//! - **G5 output fingerprint**: fnv1a64 over every gate output — the
//!   cross-host bit-identity check (the same binary on 9b99 and a772
//!   must print the same hash).
//!
//! Needs a CUDA device; the cutile JIT targets the local arch (sm_121 on
//! the GB10s). First launch pays the one-time JIT compile.

use std::sync::Arc;
use std::time::Instant;

use cuda_core::Device;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use dashi_data::SplitMix64;
use dashi_kernels::cutile_ternary::CutileTernary;
use dashi_kernels::ternary::{ternarize, ternary_accumulate};

/// The grokking recipe's projection shapes `(n, k)` and their per-step
/// launch counts (7 projections × 2 layers, grouped by shape).
const CLASS_SHAPES: [(usize, usize, usize); 3] = [
    (128, 128, 8), // wq/wk/wv/wo × 2 layers
    (512, 128, 4), // w_gate/w_up × 2 layers
    (128, 512, 2), // w_down × 2 layers
];
const TOKENS: usize = 256; // B=64 × SEQ_LEN=4

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hash_outs(outs: &[Vec<f32>]) -> u64 {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&(outs.len() as u64).to_le_bytes());
    for out in outs {
        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 4) };
        buf.extend_from_slice(bytes);
    }
    fnv1a64(&buf)
}

/// The CPU reference: the production per-token call form, verbatim.
fn cpu_reference(m: usize, n: usize, k: usize, x: &[f32], codes: &[i8], scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for t in 0..m {
        ternary_accumulate(k, &x[t * k..(t + 1) * k], codes, scale, &mut out[t * n..(t + 1) * n]);
    }
    out
}

fn bit_compare(gpu: &[f32], cpu: &[f32]) -> (usize, f64) {
    let mut mismatches = 0usize;
    let mut max_delta = 0.0f64;
    for (a, b) in gpu.iter().zip(cpu.iter()) {
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
        }
        let d = (*a - *b).abs() as f64;
        if d > max_delta {
            max_delta = d;
        }
    }
    (mismatches, max_delta)
}

struct GpuArm {
    x: Arc<Tensor<f32>>,
    codes: Arc<Tensor<i8>>,
    out: Arc<Tensor<f32>>,
}

fn gpu_arm(
    stream: &Arc<cuda_core::Stream>,
    m: usize,
    n: usize,
    k: usize,
    x: &[f32],
    codes: &[i8],
) -> GpuArm {
    let x_dev = api::copy_host_vec_to_device::<f32>(&Arc::new(x.to_vec()))
        .sync_on(stream)
        .expect("H2D x");
    let codes_dev = api::copy_host_vec_to_device::<i8>(&Arc::new(codes.to_vec()))
        .sync_on(stream)
        .expect("H2D codes");
    let out = api::zeros::<f32>(&[m * n]).sync_on(stream).expect("alloc out");
    GpuArm { x: Arc::new(x_dev), codes: Arc::new(codes_dev), out: Arc::new(out) }
}

/// One gate arm's pinned inputs, drawn once and shared by CPU + GPU sides.
struct ArmInputs {
    x: Vec<f32>,
    codes: Vec<i8>,
    scale: f32,
}

fn arm_inputs(n: usize, k: usize, m: usize, seed: u64, x_bound: f32) -> ArmInputs {
    let mut rng = SplitMix64::new(seed);
    let latent: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.3, 0.6)).collect();
    let x: Vec<f32> = (0..m * k).map(|_| rng.uniform(-x_bound, 2.0 * x_bound)).collect();
    let mut scale = 0.0f32;
    let mut codes = vec![0i8; n * k];
    ternarize(&latent, &mut scale, &mut codes);
    ArmInputs { x, codes, scale }
}

fn main() {
    let mut failures: Vec<String> = Vec::new();

    let device = Device::new(0).expect("no CUDA device");
    let ctx = device.primary_context().expect("primary ctx");
    let stream = ctx.new_stream().expect("stream");
    let tern = CutileTernary::from_stream(stream.clone());

    println!("== dashi #4 rung 1: ternary GPU kernel gate battery ==");
    println!(
        "arch={} tokens={} shapes={:?}",
        std::env::consts::ARCH,
        TOKENS,
        CLASS_SHAPES
    );

    let mut all_gpu_outs: Vec<Vec<f32>> = Vec::new();

    // ---- G1 + G2: bit-exact forward + launch determinism ----------------
    let mut gate_arms: Vec<(usize, usize, usize, &str)> = Vec::new();
    for &(n, k, _) in &CLASS_SHAPES {
        gate_arms.push((n, k, TOKENS, "realistic"));
        gate_arms.push((n, k, TOKENS, "stress"));
    }
    for (n, k) in [(1usize, 1usize), (3, 5), (8, 4)] {
        gate_arms.push((n, k, 4, "generic"));
    }

    for &(n, k, m, draw) in &gate_arms {
        let seed = 0x7E40_0000u64 ^ ((n as u64) << 32) ^ (k as u64) << 16 ^ m as u64;
        let x_bound = if draw == "stress" { 100.0 } else { 3.0 };
        let inp = arm_inputs(n, k, m, seed, x_bound);

        let cpu = cpu_reference(m, n, k, &inp.x, &inp.codes, inp.scale);
        let arm = gpu_arm(&stream, m, n, k, &inp.x, &inp.codes);
        tern
            .accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, m, n, k)
            .expect("launch 1");
        let gpu1 = arm.out.clone().to_host_vec().sync_on(&stream).expect("D2H 1");
        tern
            .accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, m, n, k)
            .expect("launch 2");
        let gpu2 = arm.out.clone().to_host_vec().sync_on(&stream).expect("D2H 2");

        let (mm, maxd) = bit_compare(&gpu1, &cpu);
        let (mm2, _) = bit_compare(&gpu2, &gpu1);
        let ok = mm == 0 && mm2 == 0;
        println!(
            "G1+G2 n={n} k={k} m={m} draw={draw}: mismatches_vs_cpu={mm} mismatches_launch2={mm2} max_delta={maxd:.3e} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            failures.push(format!("G1/G2 n={n} k={k} m={m} draw={draw}"));
        }
        all_gpu_outs.push(gpu1);

        if m == TOKENS {
            let mut hist = [0usize; 3];
            for &c in &inp.codes {
                hist[(c + 1) as usize] += 1;
            }
            let energy: f64 = cpu.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let hist_ok = hist.iter().all(|&h| h > 0);
            let energy_ok = energy > 0.0;
            println!(
                "G3a n={n} k={k}: codes[-1:{},0:{},+1:{}] out_energy={energy:.3e} {}",
                hist[0],
                hist[1],
                hist[2],
                if hist_ok && energy_ok { "PASS" } else { "FAIL" }
            );
            if !(hist_ok && energy_ok) {
                failures.push(format!("G3a n={n} k={k}"));
            }
        }
    }

    // ---- G3b: fault injection — the comparison must trip ----------------
    {
        let (n, k, m) = (128usize, 128usize, TOKENS);
        let inp = arm_inputs(n, k, m, 0xFA17, 3.0);
        let cpu = cpu_reference(m, n, k, &inp.x, &inp.codes, inp.scale);
        let mut corrupted = inp.codes.clone();
        for j in 0..k {
            corrupted[7 * k + j] = 1;
        }
        let arm = gpu_arm(&stream, m, n, k, &inp.x, &corrupted);
        tern
            .accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, m, n, k)
            .expect("launch");
        let gpu = arm.out.clone().to_host_vec().sync_on(&stream).expect("D2H");
        let (mm, _) = bit_compare(&gpu, &cpu);
        let tripped = mm > 0;
        println!(
            "G3b fault-injection: mismatches={mm} (expected > 0) {}",
            if tripped { "PASS" } else { "FAIL" }
        );
        if !tripped {
            failures.push("G3b fault-injection did not trip".into());
        }
    }

    // ---- G4: throughput — GPU vs CPU on THIS host ------------------------
    {
        let mut arms: Vec<(usize, usize, usize, GpuArm, ArmInputs)> = Vec::new();
        for &(n, k, launches) in &CLASS_SHAPES {
            let inp = arm_inputs(n, k, TOKENS, 0x7E4B_E4Cu64 ^ ((n as u64) << 20) ^ k as u64, 3.0);
            let arm = gpu_arm(&stream, TOKENS, n, k, &inp.x, &inp.codes);
            arms.push((n, k, launches, arm, inp));
        }

        // warmup (JIT compile + caches)
        for _ in 0..3 {
            for (n, k, launches, arm, inp) in &arms {
                for _ in 0..*launches {
                    tern.accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, TOKENS, *n, *k)
                        .expect("warmup launch");
                }
            }
            ctx.synchronize().expect("warmup sync");
        }

        // kernel-only: the full per-step workload as an async pipeline,
        // CUDA-event pair around the whole batch
        const ITERS: usize = 50;
        let start = stream
            .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
            .expect("start event");
        for _ in 0..ITERS {
            for (n, k, launches, arm, inp) in &arms {
                for _ in 0..*launches {
                    tern.accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, TOKENS, *n, *k)
                        .expect("timed launch");
                }
            }
        }
        let end = stream
            .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
            .expect("end event");
        let gpu_step_ms = start.elapsed_ms(&end).expect("elapsed") as f64 / ITERS as f64;

        // offload decomposition on one representative shape (512,128):
        // H2D x + codes, kernel, D2H out — rung 2's bridge ground truth
        let (n, k, _, arm, inp) = &arms[1];
        let t0 = Instant::now();
        let x_dev = api::copy_host_vec_to_device::<f32>(&Arc::new(inp.x.clone()))
            .sync_on(&stream)
            .expect("H2D timed");
        let t1 = Instant::now();
        tern.accumulate_batched_into(&arm.out, &Arc::new(x_dev), &arm.codes, inp.scale, TOKENS, *n, *k)
            .expect("kernel timed");
        let t2 = Instant::now();
        let _ = arm.out.clone().to_host_vec().sync_on(&stream).expect("D2H timed");
        let t3 = Instant::now();
        let h2d_us = (t1 - t0).as_secs_f64() * 1e6;
        let kernel_sync_us = (t2 - t1).as_secs_f64() * 1e6;
        let d2h_us = (t3 - t2).as_secs_f64() * 1e6;

        // CPU arm: the identical workload through the production kernel
        const CPU_ITERS: usize = 10;
        let t0 = Instant::now();
        for _ in 0..CPU_ITERS {
            for (n, k, launches, _, inp) in &arms {
                for _ in 0..*launches {
                    let _ = cpu_reference(TOKENS, *n, *k, &inp.x, &inp.codes, inp.scale);
                }
            }
        }
        let cpu_step_ms = (t0.elapsed().as_secs_f64() * 1e3) / CPU_ITERS as f64;

        let macs: u64 = CLASS_SHAPES
            .iter()
            .map(|&(n, k, launches)| (n * k) as u64 * TOKENS as u64 * launches as u64)
            .sum();
        println!(
            "G4 step-class workload ({macs} MACs/step): gpu_kernel_only={gpu_step_ms:.3} ms/step cpu_singlethread={cpu_step_ms:.3} ms/step speedup={:.1}x",
            cpu_step_ms / gpu_step_ms
        );
        println!(
            "G4 offload decomposition (shape {n}x{k}, m={TOKENS}): h2d={h2d_us:.1}us kernel_sync={kernel_sync_us:.1}us d2h={d2h_us:.1}us"
        );
        if !(gpu_step_ms > 0.0 && cpu_step_ms > 0.0) {
            failures.push("G4 timing degenerate".into());
        }
    }

    // ---- G5: cross-host fingerprint --------------------------------------
    let fp = hash_outs(&all_gpu_outs);
    println!("G5 gpu-output fingerprint: 0x{fp:016x}");

    println!("== verdict: {} failure(s) ==", failures.len());
    for f in &failures {
        println!("  FAIL: {f}");
    }
    if failures.is_empty() {
        println!("ALL GATES PASS");
    }
    std::process::exit(if failures.is_empty() { 0 } else { 1 });
}
