//! dashi #4 rung 1 — the ternary GPU kernel's gate battery (GB10 sm_121).
//! Rung 2 adds the backward class: the transpose input adjoint (B1/B2),
//! the STE outer product (B3/B4), the absmean quantization (B5), fault
//! injection (B6), determinism (B7), and the rung-2 fingerprint (G6).
//! Backwards are FD-gated + fixed-order referenced per dashi law;
//! bit-exactness is claimed only where provable (the transpose keeps the
//! ternary exact-product argument; the STE's generic products carry the
//! FMA-contraction seam — its bit verdict is RECORDED, never forced).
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
use dashi_kernels::ternary::{
    ternarize, ternary_accumulate, ternary_accumulate_transpose, ternary_weight_grad,
};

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
        ternary_accumulate(
            k,
            &x[t * k..(t + 1) * k],
            codes,
            scale,
            &mut out[t * n..(t + 1) * n],
        );
    }
    out
}

/// The transpose CPU reference: the production per-token call form
/// (`ternary_accumulate_transpose` per token — the model's backward loop).
fn cpu_transpose_reference(
    m: usize,
    n: usize,
    k: usize,
    d_y: &[f32],
    codes: &[i8],
    scale: f32,
) -> Vec<f32> {
    let mut d_x = vec![0.0f32; m * k];
    for t in 0..m {
        ternary_accumulate_transpose(
            n,
            k,
            &d_y[t * n..(t + 1) * n],
            codes,
            scale,
            &mut d_x[t * k..(t + 1) * k],
        );
    }
    d_x
}

/// The STE CPU reference: the production accumulation — per position the
/// outer-product scratch write (`ternary_weight_grad`), then the
/// ascending element-wise `add_into` into the flat gradient. Per element
/// this is the t-ascending chain of separately-rounded products and adds
/// the GPU kernel reproduces.
fn cpu_ste_reference(m: usize, n: usize, k: usize, d_y: &[f32], x: &[f32]) -> Vec<f32> {
    let mut d_latent = vec![0.0f32; n * k];
    let mut scratch = vec![0.0f32; n * k];
    for t in 0..m {
        ternary_weight_grad(
            n,
            k,
            &d_y[t * n..(t + 1) * n],
            &x[t * k..(t + 1) * k],
            &mut scratch,
        );
        for e in 0..n * k {
            d_latent[e] += scratch[e];
        }
    }
    d_latent
}

/// The SEGMENTED STE reference — the production harness's two-level
/// accumulation: each sequence's per-seq grads buffer built t-ascending
/// from 0 (the per-token outer products `add_into`'d), then the whole
/// per-seq buffer added element-wise into the batch accumulator,
/// sequences ascending. This is the op sequence the rung-3 offload must
/// reproduce bit-for-bit; the flat t-ascending chain above does NOT.
fn cpu_ste_segmented_reference(
    m: usize,
    n: usize,
    k: usize,
    seq: usize,
    d_y: &[f32],
    x: &[f32],
) -> Vec<f32> {
    assert!(m % seq == 0, "m {m} not a multiple of seq {seq}");
    let mut acc = vec![0.0f32; n * k];
    let mut g = vec![0.0f32; n * k];
    let mut scratch = vec![0.0f32; n * k];
    for s in 0..(m / seq) {
        for e in 0..n * k {
            g[e] = 0.0;
        }
        for t in 0..seq {
            let ti = s * seq + t;
            ternary_weight_grad(
                n,
                k,
                &d_y[ti * n..(ti + 1) * n],
                &x[ti * k..(ti + 1) * k],
                &mut scratch,
            );
            for e in 0..n * k {
                g[e] += scratch[e];
            }
        }
        for e in 0..n * k {
            acc[e] += g[e];
        }
    }
    acc
}

/// The rung-2 fingerprint: every B-gate output — transposes and STE
/// outputs as f32 bits, scales as f32 bits, codes as raw bytes.
fn hash_b_outputs(
    transposes: &[Vec<f32>],
    stes: &[Vec<f32>],
    scales: &[f32],
    codes: &[Vec<i8>],
) -> u64 {
    let mut buf: Vec<u8> = Vec::new();
    for v in transposes.iter().chain(stes.iter()) {
        let bits: Vec<u32> = v.iter().map(|f| f.to_bits()).collect();
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 4) };
        buf.extend_from_slice(bytes);
    }
    for f in scales {
        buf.extend_from_slice(&f.to_bits().to_le_bytes());
    }
    for c in codes {
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(c.as_ptr() as *const u8, c.len()) };
        buf.extend_from_slice(bytes);
    }
    fnv1a64(&buf)
}

/// Context-wide sync through the stream's parent context (the probe's
/// existing sync discipline, reachable from the BR5 bridge code).
fn ctx_sync(stream: &Arc<cuda_core::Stream>) {
    stream.context().synchronize().expect("ctx sync");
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

fn gpu_arm(stream: &Arc<cuda_core::Stream>, m: usize, n: usize, x: &[f32], codes: &[i8]) -> GpuArm {
    let x_dev = api::copy_host_vec_to_device::<f32>(&Arc::new(x.to_vec()))
        .sync_on(stream)
        .expect("H2D x");
    let codes_dev = api::copy_host_vec_to_device::<i8>(&Arc::new(codes.to_vec()))
        .sync_on(stream)
        .expect("H2D codes");
    let out = api::zeros::<f32>(&[m * n])
        .sync_on(stream)
        .expect("alloc out");
    GpuArm {
        x: Arc::new(x_dev),
        codes: Arc::new(codes_dev),
        out: Arc::new(out),
    }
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
    let x: Vec<f32> = (0..m * k)
        .map(|_| rng.uniform(-x_bound, 2.0 * x_bound))
        .collect();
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
        let arm = gpu_arm(&stream, m, n, &inp.x, &inp.codes);
        tern.accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, m, n, k)
            .expect("launch 1");
        let gpu1 = arm
            .out
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H 1");
        tern.accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, m, n, k)
            .expect("launch 2");
        let gpu2 = arm
            .out
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H 2");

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
        let arm = gpu_arm(&stream, m, n, &inp.x, &corrupted);
        tern.accumulate_batched_into(&arm.out, &arm.x, &arm.codes, inp.scale, m, n, k)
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

    // ---- rung 2: the backward kernels — B1..B7 ---------------------------
    let mut b_transposes: Vec<Vec<f32>> = Vec::new();
    let mut b_stes: Vec<Vec<f32>> = Vec::new();
    let mut b_scales: Vec<f32> = Vec::new();
    let mut b_codes: Vec<Vec<i8>> = Vec::new();
    let mut ste_mismatch_total: usize = 0;
    let mut ste_max_delta: f64 = 0.0;

    // B1 + B7: transpose bit-exact + determinism (class shapes at the
    // step-class token count + genericity), the same draw classes as G1.
    let mut b_arms: Vec<(usize, usize, usize, &str)> = Vec::new();
    for &(n, k, _) in &CLASS_SHAPES {
        b_arms.push((n, k, TOKENS, "realistic"));
        b_arms.push((n, k, TOKENS, "stress"));
    }
    for (n, k) in [(1usize, 1usize), (3, 5), (8, 4)] {
        b_arms.push((n, k, 4, "generic"));
    }
    for &(n, k, m, draw) in &b_arms {
        let seed = 0x8D40_0000u64 ^ ((n as u64) << 32) ^ ((k as u64) << 16) ^ m as u64;
        let x_bound = if draw == "stress" { 100.0 } else { 3.0 };
        let inp = arm_inputs(n, k, m, seed, x_bound);
        let mut rng = SplitMix64::new(seed ^ 0xD7_11);
        let d_y: Vec<f32> = (0..m * n)
            .map(|_| rng.uniform(-x_bound, 2.0 * x_bound))
            .collect();

        let cpu = cpu_transpose_reference(m, n, k, &d_y, &inp.codes, inp.scale);
        let dy_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(d_y.clone()))
                .sync_on(&stream)
                .expect("H2D d_y"),
        );
        let codes_dev = Arc::new(
            api::copy_host_vec_to_device::<i8>(&Arc::new(inp.codes.clone()))
                .sync_on(&stream)
                .expect("H2D codes"),
        );
        let d_x_dev = Arc::new(
            api::zeros::<f32>(&[m * k])
                .sync_on(&stream)
                .expect("alloc d_x"),
        );
        tern.transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, inp.scale, m, n, k)
            .expect("transpose launch 1");
        let gpu1 = d_x_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H dx 1");
        tern.transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, inp.scale, m, n, k)
            .expect("transpose launch 2");
        let gpu2 = d_x_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H dx 2");

        let (mm, maxd) = bit_compare(&gpu1, &cpu);
        let (mm2, _) = bit_compare(&gpu2, &gpu1);
        let ok = mm == 0 && mm2 == 0;
        println!(
            "B1+B7 transpose n={n} k={k} m={m} draw={draw}: mismatches_vs_cpu={mm} mismatches_launch2={mm2} max_delta={maxd:.3e} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            failures.push(format!("B1/B7 transpose n={n} k={k} m={m} draw={draw}"));
        }
        b_transposes.push(gpu1);

        // B3 + B7: STE grad vs the fixed-order reference on the same arm's
        // draw — the bit verdict is RECORDED (FMA seam); the band gate is
        // the pass bar. x: the forward's own activation draw (m·k).
        let ste_cpu = cpu_ste_reference(m, n, k, &d_y, &inp.x);
        let x_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(inp.x.clone()))
                .sync_on(&stream)
                .expect("H2D x"),
        );
        let dl_dev = Arc::new(
            api::zeros::<f32>(&[n * k])
                .sync_on(&stream)
                .expect("alloc d_latent"),
        );
        tern.ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, m, n, k)
            .expect("ste launch 1");
        let ste_gpu1 = dl_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H ste 1");
        tern.ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, m, n, k)
            .expect("ste launch 2");
        let ste_gpu2 = dl_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H ste 2");

        let (smm, smaxd) = bit_compare(&ste_gpu1, &ste_cpu);
        let (smm2, _) = bit_compare(&ste_gpu2, &ste_gpu1);
        ste_mismatch_total += smm;
        ste_max_delta = ste_max_delta.max(smaxd);
        // the band gate (the dashi-law pass bar for a float gradient path)
        let mut band_ok = true;
        for (g, c) in ste_gpu1.iter().zip(ste_cpu.iter()) {
            let d = (*g - *c).abs() as f64;
            if d > 1e-4 * (1.0 + (*c as f64).abs()) {
                band_ok = false;
            }
        }
        let ste_ok = smm2 == 0 && band_ok;
        println!(
            "B3+B7 ste n={n} k={k} m={m} draw={draw}: bit_mismatches_vs_cpu={smm} (verdict recorded) mismatches_launch2={smm2} max_delta={smaxd:.3e} band={} {}",
            if band_ok { "PASS" } else { "FAIL" },
            if ste_ok { "PASS" } else { "FAIL" }
        );
        if !ste_ok {
            failures.push(format!("B3/B7 ste n={n} k={k} m={m} draw={draw}"));
        }
        b_stes.push(ste_gpu1);
    }

    // B2: transpose FD — f64 central differences validate the adjoint
    // formula at 1e-6; the GPU f32 output sits in the f32 band (1e-4 rel)
    // vs the f64 analytic — the CPU proptest's two-tier structure.
    for &(n, k) in &[(5usize, 3usize), (8usize, 4usize)] {
        let m = 1usize;
        let seed = 0xAD1_u64 ^ ((n as u64) << 8) ^ k as u64;
        let mut rng = SplitMix64::new(seed);
        let draw = |rng: &mut SplitMix64| (rng.uniform(-2.0, 6.0)) as f64;
        let latent: Vec<f64> = (0..n * k).map(|_| draw(&mut rng)).collect();
        let x: Vec<f64> = (0..k).map(|_| draw(&mut rng)).collect();
        let r: Vec<f64> = (0..n).map(|_| draw(&mut rng)).collect();

        let latent32: Vec<f32> = latent.iter().map(|&v| v as f32).collect();
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; n * k];
        ternarize(&latent32, &mut scale, &mut codes);
        let scale = scale as f64;
        let cf = |i: usize, j: usize| codes[i * k + j] as i64 as f64;

        let j_fn = |x: &[f64]| -> f64 {
            let mut acc = 0.0f64;
            for i in 0..n {
                let mut row = 0.0f64;
                for jj in 0..k {
                    row += cf(i, jj) * x[jj];
                }
                acc += scale * row * r[i];
            }
            acc
        };
        let analytic: Vec<f64> = (0..k)
            .map(|jj| {
                let mut acc = 0.0f64;
                for i in 0..n {
                    acc += cf(i, jj) * r[i];
                }
                scale * acc
            })
            .collect();

        let h = 1e-6f64;
        let mut fd_ok = true;
        for idx in 0..k {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += h;
            xm[idx] -= h;
            let fd = (j_fn(&xp) - j_fn(&xm)) / (2.0 * h);
            if (fd - analytic[idx]).abs() > 1e-6 * (1.0 + analytic[idx].abs()) {
                fd_ok = false;
            }
        }

        // the GPU arm: d_y = r (f32) through the batched transpose kernel
        let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
        let cpu = cpu_transpose_reference(m, n, k, &r32, &codes, scale as f32);
        let dy_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(r32))
                .sync_on(&stream)
                .expect("H2D r"),
        );
        let codes_dev = Arc::new(
            api::copy_host_vec_to_device::<i8>(&Arc::new(codes.clone()))
                .sync_on(&stream)
                .expect("H2D codes"),
        );
        let d_x_dev = Arc::new(
            api::zeros::<f32>(&[m * k])
                .sync_on(&stream)
                .expect("alloc dx"),
        );
        tern.transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, scale as f32, m, n, k)
            .expect("transpose fd launch");
        let gpu = d_x_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H fd");
        let mut band_ok = true;
        for idx in 0..k {
            if (gpu[idx] as f64 - analytic[idx]).abs() > 1e-4 * (1.0 + analytic[idx].abs()) {
                band_ok = false;
            }
        }
        // the FD arm also re-pins bit-identity vs the CPU kernel (small
        // shapes, fresh draws — an extra bit-exactness data point)
        let (mm, _) = bit_compare(&gpu, &cpu);
        let ok = fd_ok && band_ok && mm == 0;
        println!(
            "B2 transpose-fd n={n} k={k}: fd_formula={} f32_band={} bit_vs_cpu={mm} {}",
            if fd_ok { "PASS" } else { "FAIL" },
            if band_ok { "PASS" } else { "FAIL" },
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            failures.push(format!("B2 transpose-fd n={n} k={k}"));
        }
        b_transposes.push(gpu);
    }

    // B4: STE FD — f64 central differences validate the surrogate-adjoint
    // formula; the GPU output sits in the f32 band vs the f64 analytic.
    {
        let (n, k, m) = (5usize, 3usize, 4usize);
        let mut rng = SplitMix64::new(0x57E1);
        let draw = |rng: &mut SplitMix64| (rng.uniform(-2.0, 6.0)) as f64;
        let d_y: Vec<f64> = (0..m * n).map(|_| draw(&mut rng)).collect();
        let x: Vec<f64> = (0..m * k).map(|_| draw(&mut rng)).collect();
        let gprime: Vec<f64> = (0..n * k).map(|_| draw(&mut rng)).collect();

        // J(d_y) = Σ_{i,j} G'[i,j] · (Σ_t d_y[t,i]·x[t,j]) — linear in d_y
        let j_fn = |dy: &[f64]| -> f64 {
            let mut acc = 0.0f64;
            for t in 0..m {
                for i in 0..n {
                    let mut row = 0.0f64;
                    for jj in 0..k {
                        row += gprime[i * k + jj] * x[t * k + jj];
                    }
                    acc += dy[t * n + i] * row;
                }
            }
            acc
        };
        // analytic G[i,j] = Σ_t d_y[t,i]·x[t,j] (the kernel's own output)
        let analytic: Vec<f64> = (0..n * k)
            .map(|e| {
                let i = e / k;
                let jj = e % k;
                let mut acc = 0.0f64;
                for t in 0..m {
                    acc += d_y[t * n + i] * x[t * k + jj];
                }
                acc
            })
            .collect();

        let h = 1e-6f64;
        let mut fd_ok = true;
        for t in 0..m {
            for i in 0..n {
                let mut dp = d_y.clone();
                let mut dm = d_y.clone();
                dp[t * n + i] += h;
                dm[t * n + i] -= h;
                let fd = (j_fn(&dp) - j_fn(&dm)) / (2.0 * h);
                // dJ/d d_y[t,i] = Σ_j G'[i,j]·x[t,j]
                let mut want = 0.0f64;
                for jj in 0..k {
                    want += gprime[i * k + jj] * x[t * k + jj];
                }
                if (fd - want).abs() > 1e-6 * (1.0 + want.abs()) {
                    fd_ok = false;
                }
            }
        }

        let d_y32: Vec<f32> = d_y.iter().map(|&v| v as f32).collect();
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let dy_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(d_y32))
                .sync_on(&stream)
                .expect("H2D dy"),
        );
        let x_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(x32))
                .sync_on(&stream)
                .expect("H2D x"),
        );
        let dl_dev = Arc::new(
            api::zeros::<f32>(&[n * k])
                .sync_on(&stream)
                .expect("alloc dl"),
        );
        tern.ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, m, n, k)
            .expect("ste fd launch");
        let gpu = dl_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H ste fd");
        let mut band_ok = true;
        for e in 0..n * k {
            if (gpu[e] as f64 - analytic[e]).abs() > 1e-4 * (1.0 + analytic[e].abs()) {
                band_ok = false;
            }
        }
        let ok = fd_ok && band_ok;
        println!(
            "B4 ste-fd n={n} k={k} m={m}: fd_formula={} f32_band={} {}",
            if fd_ok { "PASS" } else { "FAIL" },
            if band_ok { "PASS" } else { "FAIL" },
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            failures.push("B4 ste-fd".into());
        }
        b_stes.push(gpu);
    }

    // B5: ternarize bit-exact — scale bits + code bytes vs the CPU kernel,
    // over the class shapes + the 1e-5 clamp path + the exact ±0.5 ties
    // (round = NearestAway = Rust f32::round = CUDA roundf: half away
    // from zero — THE library-function seam, gate-verified here).
    {
        let mut tern_cases: Vec<(Vec<f32>, &str)> = Vec::new();
        for &(n, k, _) in &CLASS_SHAPES {
            for &(draw, bound) in &[("realistic", 0.9f32), ("stress", 100.0f32)] {
                let mut rng = SplitMix64::new(
                    0x7E5_0000u64 ^ ((n as u64) << 20) ^ ((k as u64) << 8) ^ bound.to_bits() as u64,
                );
                let latent: Vec<f32> = (0..n * k)
                    .map(|_| rng.uniform(-0.3 * bound, 0.9 * bound))
                    .collect();
                tern_cases.push((latent, draw));
            }
        }
        for (n, k) in [(1usize, 1usize), (3, 5), (8, 4)] {
            let mut rng = SplitMix64::new(0x7E5_CAFEu64 ^ ((n as u64) << 8) ^ k as u64);
            let latent: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.3, 0.9)).collect();
            tern_cases.push((latent, "generic"));
        }
        // the clamp path: all-zero latent (scale -> 1e-5) and a sub-clamp
        // latent (absmean < 1e-5)
        tern_cases.push((vec![0.0f32; 64], "zero-clamp"));
        tern_cases.push((vec![1e-6f32; 64], "sub-clamp"));
        // the exact ±0.5 round ties: [1.0, 3.0] -> scale 2.0, 1/2 = 0.5
        // -> round() = +1 (away from zero); negative mirror
        tern_cases.push((vec![1.0f32, 3.0], "tie+"));
        tern_cases.push((vec![-1.0f32, -3.0], "tie-"));

        for (latent, case) in &tern_cases {
            let len = latent.len();
            let mut scale_ref = 0.0f32;
            let mut codes_ref = vec![0i8; len];
            ternarize(latent, &mut scale_ref, &mut codes_ref);

            let latent_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(latent.clone()))
                    .sync_on(&stream)
                    .expect("H2D latent"),
            );
            let scale_dev = Arc::new(
                api::zeros::<f32>(&[1])
                    .sync_on(&stream)
                    .expect("alloc scale"),
            );
            let codes_dev = Arc::new(
                api::zeros::<i8>(&[len])
                    .sync_on(&stream)
                    .expect("alloc codes"),
            );
            tern.ternarize_into(&scale_dev, &codes_dev, &latent_dev, len)
                .expect("ternarize launch 1");
            let scale_gpu = scale_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H scale");
            let codes_gpu = codes_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H codes");
            tern.ternarize_into(&scale_dev, &codes_dev, &latent_dev, len)
                .expect("ternarize launch 2");
            let scale_gpu2 = scale_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H scale 2");
            let codes_gpu2 = codes_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H codes 2");

            let scale_ok = scale_gpu[0].to_bits() == scale_ref.to_bits();
            let codes_ok = codes_gpu == codes_ref;
            let det_ok =
                scale_gpu2[0].to_bits() == scale_gpu[0].to_bits() && codes_gpu2 == codes_gpu;
            let ok = scale_ok && codes_ok && det_ok;
            println!(
                "B5 ternarize len={len} case={case}: scale_bits={} codes_bytes={} det={} {}",
                if scale_ok { "PASS" } else { "FAIL" },
                if codes_ok { "PASS" } else { "FAIL" },
                if det_ok { "PASS" } else { "FAIL" },
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                failures.push(format!("B5 ternarize len={len} case={case}"));
            }
            b_scales.push(scale_gpu[0]);
            b_codes.push(codes_gpu);
        }
    }

    // B6: fault injection — each rung-2 kernel's comparison must trip.
    {
        // transpose: flip one code byte
        let (n, k, m) = (128usize, 128usize, TOKENS);
        let inp = arm_inputs(n, k, m, 0xFA17, 3.0);
        let mut rng = SplitMix64::new(0xFA17 ^ 0xD7);
        let d_y: Vec<f32> = (0..m * n).map(|_| rng.uniform(-3.0, 6.0)).collect();
        let cpu = cpu_transpose_reference(m, n, k, &d_y, &inp.codes, inp.scale);
        let mut corrupted = inp.codes.clone();
        corrupted[7 * k + 3] = 1 - corrupted[7 * k + 3];
        let dy_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(d_y.clone()))
                .sync_on(&stream)
                .expect("H2D dy"),
        );
        let codes_dev = Arc::new(
            api::copy_host_vec_to_device::<i8>(&Arc::new(corrupted))
                .sync_on(&stream)
                .expect("H2D codes"),
        );
        let d_x_dev = Arc::new(
            api::zeros::<f32>(&[m * k])
                .sync_on(&stream)
                .expect("alloc dx"),
        );
        tern.transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, inp.scale, m, n, k)
            .expect("transpose fi launch");
        let gpu = d_x_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H fi");
        let (mm, _) = bit_compare(&gpu, &cpu);
        let tripped = mm > 0;
        println!(
            "B6 transpose fault-injection: mismatches={mm} (expected > 0) {}",
            if tripped { "PASS" } else { "FAIL" }
        );
        if !tripped {
            failures.push("B6 transpose fault-injection did not trip".into());
        }

        // STE: perturb one d_y element
        let cpu_ste = cpu_ste_reference(m, n, k, &d_y, &inp.x);
        let mut d_y_bad = d_y.clone();
        d_y_bad[5 * n + 11] *= 1e3;
        let dy_bad_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(d_y_bad))
                .sync_on(&stream)
                .expect("H2D dy bad"),
        );
        let x_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(inp.x.clone()))
                .sync_on(&stream)
                .expect("H2D x"),
        );
        let dl_dev = Arc::new(
            api::zeros::<f32>(&[n * k])
                .sync_on(&stream)
                .expect("alloc dl"),
        );
        tern.ste_grad_batched_into(&dl_dev, &dy_bad_dev, &x_dev, m, n, k)
            .expect("ste fi launch");
        let gpu_ste = dl_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H ste fi");
        let (smm, _) = bit_compare(&gpu_ste, &cpu_ste);
        let stripped = smm > 0;
        println!(
            "B6 ste fault-injection: mismatches={smm} (expected > 0) {}",
            if stripped { "PASS" } else { "FAIL" }
        );
        if !stripped {
            failures.push("B6 ste fault-injection did not trip".into());
        }

        // ternarize: move one latent across a code boundary
        let latent_a = vec![1.0f32, 3.0];
        let mut scale_a = 0.0f32;
        let mut codes_a = vec![0i8; 2];
        ternarize(&latent_a, &mut scale_a, &mut codes_a);
        let latent_b = vec![1.0f32, 0.1];
        let latent_b_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(latent_b))
                .sync_on(&stream)
                .expect("H2D latent b"),
        );
        let scale_b_dev = Arc::new(api::zeros::<f32>(&[1]).sync_on(&stream).expect("alloc sb"));
        let codes_b_dev = Arc::new(api::zeros::<i8>(&[2]).sync_on(&stream).expect("alloc cb"));
        tern.ternarize_into(&scale_b_dev, &codes_b_dev, &latent_b_dev, 2)
            .expect("ternarize fi launch");
        let codes_b = codes_b_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H cb");
        let t_tripped = codes_a != codes_b;
        println!(
            "B6 ternarize fault-injection: codes {codes_a:?} vs {codes_b:?} {}",
            if t_tripped { "PASS" } else { "FAIL" }
        );
        if !t_tripped {
            failures.push("B6 ternarize fault-injection did not trip".into());
        }
    }

    println!(
        "B3 ste bit-verdict vs fixed-order reference: total_mismatches={ste_mismatch_total} max_delta={ste_max_delta:.3e} (recorded; band gates above are the pass bar)"
    );

    // G6: rung-2 fingerprint — the cross-host bit-identity check for the
    // backward class (the same binary on 9b99 and a772 must print this).
    let b_fp = hash_b_outputs(&b_transposes, &b_stes, &b_scales, &b_codes);
    println!("G6 rung-2 gpu-output fingerprint: 0x{b_fp:016x}");

    // ---- G4: throughput — GPU vs CPU on THIS host ------------------------
    {
        let mut arms: Vec<(usize, usize, usize, GpuArm, ArmInputs)> = Vec::new();
        for &(n, k, launches) in &CLASS_SHAPES {
            let inp = arm_inputs(
                n,
                k,
                TOKENS,
                0x7E4B_E4Cu64 ^ ((n as u64) << 20) ^ k as u64,
                3.0,
            );
            let arm = gpu_arm(&stream, TOKENS, n, &inp.x, &inp.codes);
            arms.push((n, k, launches, arm, inp));
        }

        // warmup (JIT compile + caches)
        for _ in 0..3 {
            for (n, k, launches, arm, inp) in &arms {
                for _ in 0..*launches {
                    tern.accumulate_batched_into(
                        &arm.out, &arm.x, &arm.codes, inp.scale, TOKENS, *n, *k,
                    )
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
                    tern.accumulate_batched_into(
                        &arm.out, &arm.x, &arm.codes, inp.scale, TOKENS, *n, *k,
                    )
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
        tern.accumulate_batched_into(
            &arm.out,
            &Arc::new(x_dev),
            &arm.codes,
            inp.scale,
            TOKENS,
            *n,
            *k,
        )
        .expect("kernel timed");
        let t2 = Instant::now();
        let _ = arm
            .out
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H timed");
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

    // ---- rung 2 wave B: the batched step-level bridge — BR1..BR3 ---------
    // The bridge's claim: codes quantized ONCE per step (the production
    // forward re-quantizes all 14 tensors on each of the 64 sequence
    // forwards — 896 ternarizes for 14 distinct results, the ×64 waste),
    // every kernel batched (ONE launch per projection per class), the
    // crossings kept μs-class. BR2 pins the COMPOSITION bit-exactly vs
    // the production call form; BR3 measures the before/after step-time
    // decomposition (the change-acceptance ruling: numbers land with the
    // change), including the pure-hoist CPU control that isolates the
    // 64× kill from the GPU offload.
    {
        const SEQ_FORWARDS: usize = 64; // B=64 × SEQ_LEN=4 → 256 tokens
        const TOKENS_PER_SEQ: usize = TOKENS / SEQ_FORWARDS;

        struct BridgeTensor {
            n: usize,
            k: usize,
            latent: Vec<f32>,
            x: Vec<f32>,
            d_y: Vec<f32>,
            codes_ref: Vec<i8>,
            scale_ref: f32,
        }
        let mut bt: Vec<BridgeTensor> = Vec::new();
        for &(n, k, launches) in &CLASS_SHAPES {
            for l in 0..launches {
                let seed = 0x8D6E_0000u64 ^ ((n as u64) << 24) ^ ((k as u64) << 12) ^ l as u64;
                let mut rng = SplitMix64::new(seed);
                let latent: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.3, 0.6)).collect();
                let x: Vec<f32> = (0..TOKENS * k).map(|_| rng.uniform(-3.0, 6.0)).collect();
                let d_y: Vec<f32> = (0..TOKENS * n).map(|_| rng.uniform(-3.0, 6.0)).collect();
                let mut scale_ref = 0.0f32;
                let mut codes_ref = vec![0i8; n * k];
                ternarize(&latent, &mut scale_ref, &mut codes_ref);
                bt.push(BridgeTensor {
                    n,
                    k,
                    latent,
                    x,
                    d_y,
                    codes_ref,
                    scale_ref,
                });
            }
        }
        println!(
            "BR1 workload: {} tensors (7 projections x 2 layers), {} tokens, {} seq-forwards/step",
            bt.len(),
            TOKENS,
            SEQ_FORWARDS
        );

        // the GPU bridge arms: latents/activations resident, codes/scales
        // computed ONCE per step on device
        struct DevArm {
            n: usize,
            k: usize,
            latent: Arc<Tensor<f32>>,
            x: Arc<Tensor<f32>>,
            dy: Arc<Tensor<f32>>,
            scale: Arc<Tensor<f32>>,
            codes: Arc<Tensor<i8>>,
            fwd: Arc<Tensor<f32>>,
            dx: Arc<Tensor<f32>>,
            dl: Arc<Tensor<f32>>,
        }
        let mut arms: Vec<DevArm> = Vec::new();
        for b in &bt {
            let latent = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(b.latent.clone()))
                    .sync_on(&stream)
                    .expect("H2D latent"),
            );
            let x = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(b.x.clone()))
                    .sync_on(&stream)
                    .expect("H2D x"),
            );
            let dy = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(b.d_y.clone()))
                    .sync_on(&stream)
                    .expect("H2D d_y"),
            );
            let scale = Arc::new(
                api::zeros::<f32>(&[1])
                    .sync_on(&stream)
                    .expect("alloc scale"),
            );
            let codes = Arc::new(
                api::zeros::<i8>(&[b.n * b.k])
                    .sync_on(&stream)
                    .expect("alloc codes"),
            );
            let fwd = Arc::new(
                api::zeros::<f32>(&[TOKENS * b.n])
                    .sync_on(&stream)
                    .expect("alloc fwd"),
            );
            let dx = Arc::new(
                api::zeros::<f32>(&[TOKENS * b.k])
                    .sync_on(&stream)
                    .expect("alloc dx"),
            );
            let dl = Arc::new(
                api::zeros::<f32>(&[b.n * b.k])
                    .sync_on(&stream)
                    .expect("alloc dl"),
            );
            arms.push(DevArm {
                n: b.n,
                k: b.k,
                latent,
                x,
                dy,
                scale,
                codes,
                fwd,
                dx,
                dl,
            });
        }

        // bridge phase 1: the quantization, ONCE per step + the μs-class
        // scale sync (the launch-scalar dependency — 14 × 4B D2H, a
        // mid-step sync point; measured as its own seam in BR3. The
        // rung-3 lever: a batched scale buffer or a device-side-scale
        // kernel variant).
        let bridge_quantize = |arms: &Vec<DevArm>| -> Vec<f32> {
            let mut scales = Vec::with_capacity(arms.len());
            for a in arms {
                tern.ternarize_into(&a.scale, &a.codes, &a.latent, a.n * a.k)
                    .expect("bridge ternarize");
            }
            for a in arms {
                scales.push(
                    a.scale
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("scale sync")[0],
                );
            }
            scales
        };
        // bridge phase 2: ONE batched launch per projection per class
        let bridge_kernels = |arms: &Vec<DevArm>, scales: &Vec<f32>| {
            for (a, &s) in arms.iter().zip(scales.iter()) {
                tern.accumulate_batched_into(&a.fwd, &a.x, &a.codes, s, TOKENS, a.n, a.k)
                    .expect("bridge fwd");
            }
            for (a, &s) in arms.iter().zip(scales.iter()) {
                tern.transpose_batched_into(&a.dx, &a.dy, &a.codes, s, TOKENS, a.n, a.k)
                    .expect("bridge transpose");
            }
            for a in arms {
                tern.ste_grad_batched_into(&a.dl, &a.dy, &a.x, TOKENS, a.n, a.k)
                    .expect("bridge ste");
            }
        };

        let bridge_scales = bridge_quantize(&arms);
        bridge_kernels(&arms, &bridge_scales);
        ctx.synchronize().expect("bridge sync");

        // BR2: the composed bridge outputs vs the production per-token
        // call form over the SAME pinned inputs — every kernel is
        // individually gated (B1/B3/B5); this pins the COMPOSITION.
        let mut br2_ok = true;
        for (i, (a, b)) in arms.iter().zip(bt.iter()).enumerate() {
            if bridge_scales[i].to_bits() != b.scale_ref.to_bits() {
                br2_ok = false;
                println!("BR2 tensor {i}: scale bits differ");
            }
            let codes_gpu = a
                .codes
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("codes");
            if codes_gpu != b.codes_ref {
                br2_ok = false;
                println!("BR2 tensor {i}: codes differ");
            }
            let fwd_ref = cpu_reference(TOKENS, b.n, b.k, &b.x, &b.codes_ref, b.scale_ref);
            let fwd_gpu = a.fwd.clone().to_host_vec().sync_on(&stream).expect("fwd");
            let (mm, _) = bit_compare(&fwd_gpu, &fwd_ref);
            let dx_ref =
                cpu_transpose_reference(TOKENS, b.n, b.k, &b.d_y, &b.codes_ref, b.scale_ref);
            let dx_gpu = a.dx.clone().to_host_vec().sync_on(&stream).expect("dx");
            let (mm2, _) = bit_compare(&dx_gpu, &dx_ref);
            let dl_ref = cpu_ste_reference(TOKENS, b.n, b.k, &b.d_y, &b.x);
            let dl_gpu = a.dl.clone().to_host_vec().sync_on(&stream).expect("dl");
            let (mm3, _) = bit_compare(&dl_gpu, &dl_ref);
            if mm != 0 || mm2 != 0 || mm3 != 0 {
                br2_ok = false;
                println!("BR2 tensor {i}: fwd={mm} dx={mm2} dl={mm3} mismatches");
            }
        }
        println!(
            "BR2 bridge-vs-production composition: {} (scales/codes/fwd/dx/dl bit-compared per tensor)",
            if br2_ok { "PASS" } else { "FAIL" }
        );
        if !br2_ok {
            failures.push("BR2 bridge composition".into());
        }

        // BR3: the timing decomposition. CPU arms single-threaded (the
        // probe is taskset-pinned); the GPU arm decomposed.
        const CPU_ITERS: usize = 5;
        const GPU_ITERS: usize = 20;

        let max_n = bt.iter().map(|b| b.n).max().unwrap();
        let max_k = bt.iter().map(|b| b.k).max().unwrap();
        let max_nk = bt.iter().map(|b| b.n * b.k).max().unwrap();
        // per-tensor code buffers — the production form quantizes every
        // tensor every forward and keeps all 14 code sets live
        let mut codes_all: Vec<Vec<i8>> = bt.iter().map(|b| vec![0i8; b.n * b.k]).collect();
        let mut scales_all = vec![0.0f32; bt.len()];
        let mut fwd_buf = vec![0.0f32; TOKENS * max_n];
        let mut dx_buf = vec![0.0f32; TOKENS * max_k];
        let mut scratch = vec![0.0f32; max_nk];
        let mut grad_buf = vec![0.0f32; max_nk];
        let mut sink = 0.0f32;

        // (a) the production form: 64 forwards × 14 ternarizes + the
        // per-token accumulate/transpose/weight-grad + add_into calls
        let t0 = Instant::now();
        for _ in 0..CPU_ITERS {
            for _seq in 0..SEQ_FORWARDS {
                for (bi, b) in bt.iter().enumerate() {
                    ternarize(&b.latent, &mut scales_all[bi], &mut codes_all[bi]);
                }
                for t in 0..TOKENS_PER_SEQ {
                    for (bi, b) in bt.iter().enumerate() {
                        ternary_accumulate(
                            b.k,
                            &b.x[t * b.k..(t + 1) * b.k],
                            &codes_all[bi],
                            scales_all[bi],
                            &mut fwd_buf[t * b.n..(t + 1) * b.n],
                        );
                    }
                }
            }
            for b in &bt {
                for e in 0..b.n * b.k {
                    grad_buf[e] = 0.0;
                }
                for t in 0..TOKENS {
                    ternary_accumulate_transpose(
                        b.n,
                        b.k,
                        &b.d_y[t * b.n..(t + 1) * b.n],
                        &b.codes_ref,
                        b.scale_ref,
                        &mut dx_buf[t * b.k..(t + 1) * b.k],
                    );
                    ternary_weight_grad(
                        b.n,
                        b.k,
                        &b.d_y[t * b.n..(t + 1) * b.n],
                        &b.x[t * b.k..(t + 1) * b.k],
                        &mut scratch[..b.n * b.k],
                    );
                    for e in 0..b.n * b.k {
                        grad_buf[e] += scratch[e];
                    }
                }
                sink += grad_buf[0];
            }
        }
        let cpu_prod_ms = t0.elapsed().as_secs_f64() * 1e3 / CPU_ITERS as f64;

        // (b) the pure-hoist control: 14 ternarizes, then the same calls
        let t0 = Instant::now();
        for _ in 0..CPU_ITERS {
            for (bi, b) in bt.iter().enumerate() {
                ternarize(&b.latent, &mut scales_all[bi], &mut codes_all[bi]);
            }
            for b in &bt {
                for t in 0..TOKENS {
                    ternary_accumulate(
                        b.k,
                        &b.x[t * b.k..(t + 1) * b.k],
                        &b.codes_ref,
                        b.scale_ref,
                        &mut fwd_buf[t * b.n..(t + 1) * b.n],
                    );
                }
            }
            for b in &bt {
                for e in 0..b.n * b.k {
                    grad_buf[e] = 0.0;
                }
                for t in 0..TOKENS {
                    ternary_accumulate_transpose(
                        b.n,
                        b.k,
                        &b.d_y[t * b.n..(t + 1) * b.n],
                        &b.codes_ref,
                        b.scale_ref,
                        &mut dx_buf[t * b.k..(t + 1) * b.k],
                    );
                    ternary_weight_grad(
                        b.n,
                        b.k,
                        &b.d_y[t * b.n..(t + 1) * b.n],
                        &b.x[t * b.k..(t + 1) * b.k],
                        &mut scratch[..b.n * b.k],
                    );
                    for e in 0..b.n * b.k {
                        grad_buf[e] += scratch[e];
                    }
                }
                sink += grad_buf[0];
            }
        }
        let cpu_hoisted_ms = t0.elapsed().as_secs_f64() * 1e3 / CPU_ITERS as f64;

        // (c) the GPU bridge — decomposed:
        //   kernels-only: 42 batched launches, prefetched scales (events)
        //   scale_sync:   the 14 × 4B D2H launch-scalar seam, isolated
        //   full step:    quantize + sync + kernels (the honest per-step)
        //   round trip:   + the per-step activation crossings (h2d x/d_y,
        //                 d2h grads) — what a real step pays
        for _ in 0..3 {
            let s = bridge_quantize(&arms);
            bridge_kernels(&arms, &s);
            ctx.synchronize().expect("warmup sync");
        }
        let prefetched = bridge_quantize(&arms);
        ctx.synchronize().expect("prefetch sync");

        let start_ev = stream
            .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
            .expect("start event");
        for _ in 0..GPU_ITERS {
            bridge_kernels(&arms, &prefetched);
        }
        let end_ev = stream
            .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
            .expect("end event");
        ctx.synchronize().expect("event sync");
        let gpu_kernel_ms =
            start_ev.elapsed_ms(&end_ev).expect("elapsed") as f64 / GPU_ITERS as f64;

        const SYNC_ITERS: usize = 50;
        let t0 = Instant::now();
        for _ in 0..SYNC_ITERS {
            for a in &arms {
                let _ = a
                    .scale
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("scale sync");
            }
        }
        let scale_sync_ms = t0.elapsed().as_secs_f64() * 1e3 / SYNC_ITERS as f64;

        const FULL_ITERS: usize = 10;
        let t0 = Instant::now();
        for _ in 0..FULL_ITERS {
            let s = bridge_quantize(&arms);
            bridge_kernels(&arms, &s);
            ctx.synchronize().expect("full sync");
        }
        let gpu_full_ms = t0.elapsed().as_secs_f64() * 1e3 / FULL_ITERS as f64;

        const RT_ITERS: usize = 10;
        let t0 = Instant::now();
        for _ in 0..RT_ITERS {
            for (_, b) in arms.iter().zip(bt.iter()) {
                let _ = api::copy_host_vec_to_device::<f32>(&Arc::new(b.x.clone()))
                    .sync_on(&stream)
                    .expect("h2d x");
                let _ = api::copy_host_vec_to_device::<f32>(&Arc::new(b.d_y.clone()))
                    .sync_on(&stream)
                    .expect("h2d dy");
            }
            let s = bridge_quantize(&arms);
            bridge_kernels(&arms, &s);
            for a in &arms {
                let _ =
                    a.dl.clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("d2h grads");
            }
        }
        let rt_ms = t0.elapsed().as_secs_f64() * 1e3 / RT_ITERS as f64;
        let _ = sink;

        println!("BR3 step-time decomposition (ms/step):");
        println!(
            "  cpu_production={cpu_prod_ms:.3} (896 ternarize + 3584 fwd + 3584 tr + 3584 ste + add_into)",
        );
        println!("  cpu_hoisted={cpu_hoisted_ms:.3} (14 ternarize — the pure-hoist control)");
        println!(
            "  gpu_bridge_kernels={gpu_kernel_ms:.3} (42 batched launches, prefetched scales)",
        );
        println!("  gpu_bridge_full={gpu_full_ms:.3} (quantize + scale-sync + kernels)");
        println!(
            "  gpu_bridge_roundtrip={rt_ms:.3} (full + per-step crossings: h2d x/d_y + d2h grads)",
        );
        println!(
            "BR3 seams: scale_sync={scale_sync_ms:.3} ms/step (14x4B D2H, the launch-scalar dependency; rung-3 lever: batched scale buffer)",
        );
        println!(
            "BR3 verdict: the 64x re-quantization kill is {kill:.1} ms/step on the CPU alone; the GPU bridge runs the ternary step-class {speedup:.1}x vs the production CPU form (kernels-only) and {speedup_full:.1}x (full step)",
            kill = (cpu_prod_ms - cpu_hoisted_ms).max(0.0),
            speedup = cpu_prod_ms / gpu_kernel_ms.max(1e-9),
            speedup_full = cpu_prod_ms / gpu_full_ms.max(1e-9),
        );
        if !(cpu_prod_ms > 0.0 && gpu_kernel_ms > 0.0 && gpu_full_ms > 0.0) {
            failures.push("BR3 timing degenerate".into());
        }

        // BR4: the COALESCED bridge — the rung-2 final form (wave C's wide
        // kernels in the same step-level decomposition; BR3's scalar
        // bridge stays recorded above as the wave-B form).
        let bridge_kernels_wide = |arms: &Vec<DevArm>, scales: &Vec<f32>, w: usize| {
            for (a, &s) in arms.iter().zip(scales.iter()) {
                tern.accumulate_batched_wide_into(&a.fwd, &a.x, &a.codes, s, TOKENS, a.n, a.k, w)
                    .expect("bridge fwd wide");
            }
            for (a, &s) in arms.iter().zip(scales.iter()) {
                tern.transpose_batched_wide_into(&a.dx, &a.dy, &a.codes, s, TOKENS, a.n, a.k, w)
                    .expect("bridge transpose wide");
            }
            for a in arms {
                tern.ste_grad_batched_wide_into(&a.dl, &a.dy, &a.x, TOKENS, a.n, a.k, w)
                    .expect("bridge ste wide");
            }
        };
        // the wide quantize: P1's serial chain consumes W-wide loads
        // (len % W == 0 for every bridge tensor)
        let bridge_quantize_wide = |arms: &Vec<DevArm>, w: usize| -> Vec<f32> {
            let mut scales = Vec::with_capacity(arms.len());
            for a in arms {
                tern.ternarize_wide_into(&a.scale, &a.codes, &a.latent, a.n * a.k, w)
                    .expect("bridge ternarize wide");
            }
            for a in arms {
                scales.push(
                    a.scale
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("scale sync")[0],
                );
            }
            scales
        };
        let (mut br4_full32, mut br4_rt32) = (0.0f64, 0.0f64);
        for w in [8usize, 16, 32] {
            // correctness first: the wide bridge must reproduce the
            // production form bit-for-bit before it is timed
            let s = bridge_quantize_wide(&arms, w);
            bridge_kernels_wide(&arms, &s, w);
            ctx.synchronize().expect("wide bridge sync");
            let mut br4_ok = true;
            for (a, b) in arms.iter().zip(bt.iter()) {
                let fwd_ref = cpu_reference(TOKENS, b.n, b.k, &b.x, &b.codes_ref, b.scale_ref);
                let fwd_gpu = a.fwd.clone().to_host_vec().sync_on(&stream).expect("fwd w");
                let (m1, _) = bit_compare(&fwd_gpu, &fwd_ref);
                let dx_ref =
                    cpu_transpose_reference(TOKENS, b.n, b.k, &b.d_y, &b.codes_ref, b.scale_ref);
                let dx_gpu = a.dx.clone().to_host_vec().sync_on(&stream).expect("dx w");
                let (m2, _) = bit_compare(&dx_gpu, &dx_ref);
                let dl_ref = cpu_ste_reference(TOKENS, b.n, b.k, &b.d_y, &b.x);
                let dl_gpu = a.dl.clone().to_host_vec().sync_on(&stream).expect("dl w");
                let (m3, _) = bit_compare(&dl_gpu, &dl_ref);
                if m1 != 0 || m2 != 0 || m3 != 0 {
                    br4_ok = false;
                    println!(
                        "BR4 w={w} tensor n={an} k={ak}: fwd={m1} dx={m2} dl={m3}",
                        an = a.n,
                        ak = a.k
                    );
                }
            }
            println!(
                "BR4 wide-bridge composition w={w}: {}",
                if br4_ok { "PASS" } else { "FAIL" }
            );
            if !br4_ok {
                failures.push(format!("BR4 wide bridge w={w}"));
            }
            // warm + time the full coalesced step
            for _ in 0..3 {
                let s = bridge_quantize_wide(&arms, w);
                bridge_kernels_wide(&arms, &s, w);
                ctx.synchronize().expect("warm w");
            }
            let t0 = Instant::now();
            for _ in 0..FULL_ITERS {
                let s = bridge_quantize_wide(&arms, w);
                bridge_kernels_wide(&arms, &s, w);
                ctx.synchronize().expect("full w sync");
            }
            let full_w = t0.elapsed().as_secs_f64() * 1e3 / FULL_ITERS as f64;
            let t0 = Instant::now();
            for _ in 0..RT_ITERS {
                for (_, b) in arms.iter().zip(bt.iter()) {
                    let _ = api::copy_host_vec_to_device::<f32>(&Arc::new(b.x.clone()))
                        .sync_on(&stream)
                        .expect("h2d x");
                    let _ = api::copy_host_vec_to_device::<f32>(&Arc::new(b.d_y.clone()))
                        .sync_on(&stream)
                        .expect("h2d dy");
                }
                let s = bridge_quantize_wide(&arms, w);
                bridge_kernels_wide(&arms, &s, w);
                for a in &arms {
                    let _ =
                        a.dl.clone()
                            .to_host_vec()
                            .sync_on(&stream)
                            .expect("d2h grads");
                }
            }
            let rt_w = t0.elapsed().as_secs_f64() * 1e3 / RT_ITERS as f64;
            println!(
                "BR4 coalesced bridge w={w}: full={full_w:.3} ms/step roundtrip={rt_w:.3} ms/step — {sp:.1}x vs cpu_production (full), {sp_rt:.1}x (roundtrip)",
                sp = cpu_prod_ms / full_w.max(1e-9),
                sp_rt = cpu_prod_ms / rt_w.max(1e-9),
            );
            if w == 32 {
                br4_full32 = full_w;
                br4_rt32 = rt_w;
            }
        }

        // ---- BR5: the rung-3 batched-crossing bridge --------------------
        // BR3's two measured seams are crossing-COUNT artifacts: the
        // scale-sync (14 synchronous 4-byte D2H reads, 0.121 ms — every
        // launch needs its tensor's scale as a HOST scalar) and the
        // per-tensor copy API (42 unbatched H2D/D2H crossings, ~1.2 ms
        // aggregate). BR5 batches BOTH: ONE device buffer per data class
        // (latents/codes/x/d_y/scales/outputs) with slot views, pinned
        // host staging, ONE async copy per direction, and ONE synchronous
        // scale read per step (the only host sync before the launch
        // scalars exist). Gates: BR5a composition bit-exact vs the
        // per-tensor production references, BR5b determinism, BR5c fault
        // injection, BR5d the decomposition vs BR4's 15.0/16.2 ms — and
        // the outputs hash into the G8 batched-bridge fingerprint.
        {
            const BW: usize = 32; // the shipping W (the W>=64 register-spill cliff)
            struct Slot {
                n: usize,
                k: usize,
                lat_off: usize,
                codes_off: usize,
                x_off: usize,
                dy_off: usize,
                fwd_off: usize,
                dx_off: usize,
                dl_off: usize,
            }
            let mut slots: Vec<Slot> = Vec::with_capacity(bt.len());
            let (mut lat_off, mut codes_off, mut x_off, mut dy_off) =
                (0usize, 0usize, 0usize, 0usize);
            let (mut fwd_off, mut dx_off, mut dl_off) = (0usize, 0usize, 0usize);
            for b in &bt {
                slots.push(Slot {
                    n: b.n,
                    k: b.k,
                    lat_off,
                    codes_off,
                    x_off,
                    dy_off,
                    fwd_off,
                    dx_off,
                    dl_off,
                });
                lat_off += b.n * b.k;
                codes_off += b.n * b.k;
                x_off += TOKENS * b.k;
                dy_off += TOKENS * b.n;
                fwd_off += TOKENS * b.n;
                dx_off += TOKENS * b.k;
                dl_off += b.n * b.k;
            }
            let n_tensors = bt.len();

            struct BatchedBridge {
                lat_pin: cuda_core::PinnedHostBuffer<f32>,
                x_pin: cuda_core::PinnedHostBuffer<f32>,
                dy_pin: cuda_core::PinnedHostBuffer<f32>,
                scales_pin: cuda_core::PinnedHostBuffer<f32>,
                fwd_pin: cuda_core::PinnedHostBuffer<f32>,
                dx_pin: cuda_core::PinnedHostBuffer<f32>,
                dl_pin: cuda_core::PinnedHostBuffer<f32>,
                lat_dev: Arc<Tensor<f32>>,
                codes_dev: Arc<Tensor<i8>>,
                x_dev: Arc<Tensor<f32>>,
                dy_dev: Arc<Tensor<f32>>,
                scales_dev: Arc<Tensor<f32>>,
                fwd_dev: Arc<Tensor<f32>>,
                dx_dev: Arc<Tensor<f32>>,
                dl_dev: Arc<Tensor<f32>>,
            }
            let mut bb = BatchedBridge {
                lat_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, lat_off)
                    .expect("pinned latents"),
                x_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, x_off).expect("pinned x"),
                dy_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, dy_off).expect("pinned d_y"),
                scales_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, n_tensors)
                    .expect("pinned scales"),
                fwd_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, fwd_off).expect("pinned fwd"),
                dx_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, dx_off).expect("pinned dx"),
                dl_pin: cuda_core::PinnedHostBuffer::zeroed(&ctx, dl_off).expect("pinned dl"),
                lat_dev: Arc::new(
                    api::zeros::<f32>(&[lat_off])
                        .sync_on(&stream)
                        .expect("dev latents"),
                ),
                codes_dev: Arc::new(
                    api::zeros::<i8>(&[codes_off])
                        .sync_on(&stream)
                        .expect("dev codes"),
                ),
                x_dev: Arc::new(api::zeros::<f32>(&[x_off]).sync_on(&stream).expect("dev x")),
                dy_dev: Arc::new(
                    api::zeros::<f32>(&[dy_off])
                        .sync_on(&stream)
                        .expect("dev d_y"),
                ),
                scales_dev: Arc::new(
                    api::zeros::<f32>(&[n_tensors])
                        .sync_on(&stream)
                        .expect("dev scales"),
                ),
                fwd_dev: Arc::new(
                    api::zeros::<f32>(&[fwd_off])
                        .sync_on(&stream)
                        .expect("dev fwd"),
                ),
                dx_dev: Arc::new(
                    api::zeros::<f32>(&[dx_off])
                        .sync_on(&stream)
                        .expect("dev dx"),
                ),
                dl_dev: Arc::new(
                    api::zeros::<f32>(&[dl_off])
                        .sync_on(&stream)
                        .expect("dev dl"),
                ),
            };

            impl BatchedBridge {
                /// One batched step: fill pinned staging (the write-into-
                /// pinned pattern — the real offload's producing code
                /// writes here directly), 3 async H2D, 28 ternarize
                /// launches into scale/codes slots, ONE async D2H of the
                /// whole scale batch + the step's only pre-launch sync,
                /// 42 wide launches, 3 async D2H, one final sync. Returns
                /// owned host copies of every output class.
                fn step(
                    &mut self,
                    slots: &[Slot],
                    bt: &[BridgeTensorRef],
                    tern: &CutileTernary,
                    stream: &Arc<cuda_core::Stream>,
                    w: usize,
                ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
                    for (s, b) in slots.iter().zip(bt.iter()) {
                        self.lat_pin.as_mut_slice()[s.lat_off..s.lat_off + b.n * b.k]
                            .copy_from_slice(&b.latent);
                        self.x_pin.as_mut_slice()[s.x_off..s.x_off + TOKENS * b.k]
                            .copy_from_slice(&b.x);
                        self.dy_pin.as_mut_slice()[s.dy_off..s.dy_off + TOKENS * b.n]
                            .copy_from_slice(&b.d_y);
                    }
                    unsafe {
                        cuda_core::memcpy_htod_async::<f32>(
                            self.lat_dev.device_pointer().cu_deviceptr(),
                            self.lat_pin.as_ptr(),
                            self.lat_pin.len(),
                            stream,
                        )
                        .expect("H2D latents");
                        cuda_core::memcpy_htod_async::<f32>(
                            self.x_dev.device_pointer().cu_deviceptr(),
                            self.x_pin.as_ptr(),
                            self.x_pin.len(),
                            stream,
                        )
                        .expect("H2D x");
                        cuda_core::memcpy_htod_async::<f32>(
                            self.dy_dev.device_pointer().cu_deviceptr(),
                            self.dy_pin.as_ptr(),
                            self.dy_pin.len(),
                            stream,
                        )
                        .expect("H2D d_y");
                    }
                    for (i, s) in slots.iter().enumerate() {
                        let len = s.n * s.k;
                        let scale_view =
                            dashi_kernels::cutile_ternary::slot_view_f32(&self.scales_dev, i, 1);
                        let codes_view = dashi_kernels::cutile_ternary::slot_view_i8(
                            &self.codes_dev,
                            s.codes_off,
                            len,
                        );
                        let lat_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.lat_dev,
                            s.lat_off,
                            len,
                        ));
                        tern.ternarize_wide_into(&scale_view, &codes_view, &lat_view, len, w)
                            .expect("batched ternarize");
                    }
                    unsafe {
                        cuda_core::memcpy_dtoh_async::<f32>(
                            self.scales_pin.as_mut_ptr(),
                            self.scales_dev.device_pointer().cu_deviceptr(),
                            self.scales_pin.len(),
                            stream,
                        )
                        .expect("D2H scales");
                    }
                    ctx_sync(stream);
                    let scales = self.scales_pin.as_slice().to_vec();
                    for (i, s) in slots.iter().enumerate() {
                        let codes_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_i8(
                            &self.codes_dev,
                            s.codes_off,
                            s.n * s.k,
                        ));
                        let x_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.x_dev,
                            s.x_off,
                            TOKENS * s.k,
                        ));
                        let fwd_view = dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.fwd_dev,
                            s.fwd_off,
                            TOKENS * s.n,
                        );
                        tern.accumulate_batched_wide_into(
                            &fwd_view,
                            &x_view,
                            &codes_view,
                            scales[i],
                            TOKENS,
                            s.n,
                            s.k,
                            w,
                        )
                        .expect("batched fwd");
                    }
                    for (i, s) in slots.iter().enumerate() {
                        let codes_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_i8(
                            &self.codes_dev,
                            s.codes_off,
                            s.n * s.k,
                        ));
                        let dy_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.dy_dev,
                            s.dy_off,
                            TOKENS * s.n,
                        ));
                        let dx_view = dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.dx_dev,
                            s.dx_off,
                            TOKENS * s.k,
                        );
                        tern.transpose_batched_wide_into(
                            &dx_view,
                            &dy_view,
                            &codes_view,
                            scales[i],
                            TOKENS,
                            s.n,
                            s.k,
                            w,
                        )
                        .expect("batched transpose");
                    }
                    for s in slots.iter() {
                        let dy_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.dy_dev,
                            s.dy_off,
                            TOKENS * s.n,
                        ));
                        let x_view = Arc::new(dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.x_dev,
                            s.x_off,
                            TOKENS * s.k,
                        ));
                        let dl_view = dashi_kernels::cutile_ternary::slot_view_f32(
                            &self.dl_dev,
                            s.dl_off,
                            s.n * s.k,
                        );
                        tern.ste_grad_batched_wide_into(
                            &dl_view, &dy_view, &x_view, TOKENS, s.n, s.k, w,
                        )
                        .expect("batched ste");
                    }
                    unsafe {
                        cuda_core::memcpy_dtoh_async::<f32>(
                            self.fwd_pin.as_mut_ptr(),
                            self.fwd_dev.device_pointer().cu_deviceptr(),
                            self.fwd_pin.len(),
                            stream,
                        )
                        .expect("D2H fwd");
                        cuda_core::memcpy_dtoh_async::<f32>(
                            self.dx_pin.as_mut_ptr(),
                            self.dx_dev.device_pointer().cu_deviceptr(),
                            self.dx_pin.len(),
                            stream,
                        )
                        .expect("D2H dx");
                        cuda_core::memcpy_dtoh_async::<f32>(
                            self.dl_pin.as_mut_ptr(),
                            self.dl_dev.device_pointer().cu_deviceptr(),
                            self.dl_pin.len(),
                            stream,
                        )
                        .expect("D2H dl");
                    }
                    ctx_sync(stream);
                    (
                        scales,
                        self.fwd_pin.as_slice().to_vec(),
                        self.dx_pin.as_slice().to_vec(),
                        self.dl_pin.as_slice().to_vec(),
                    )
                }
            }

            // the borrowed view of the pinned inputs the step consumes
            #[derive(Clone)]
            struct BridgeTensorRef<'a> {
                n: usize,
                k: usize,
                latent: &'a [f32],
                x: &'a [f32],
                d_y: &'a [f32],
            }
            let bt_refs: Vec<BridgeTensorRef> = bt
                .iter()
                .map(|b| BridgeTensorRef {
                    n: b.n,
                    k: b.k,
                    latent: &b.latent,
                    x: &b.x,
                    d_y: &b.d_y,
                })
                .collect();

            // BR5a: composition bit-exact vs the per-tensor production
            // references (the same comparisons as BR2/BR4, through the
            // batched buffers) + the codes bytes
            let (scales_a, fwd_a, dx_a, dl_a) = bb.step(&slots, &bt_refs, &tern, &stream, BW);
            let (scales_b, fwd_b, dx_b, dl_b) = bb.step(&slots, &bt_refs, &tern, &stream, BW);
            let mut br5_ok = true;
            for (i, (s, b)) in slots.iter().zip(bt.iter()).enumerate() {
                if scales_a[i].to_bits() != b.scale_ref.to_bits() {
                    br5_ok = false;
                    println!("BR5 tensor {i}: scale bits differ");
                }
                let fwd_ref = cpu_reference(TOKENS, b.n, b.k, &b.x, &b.codes_ref, b.scale_ref);
                let (m1, d1) = bit_compare(&fwd_a[s.fwd_off..s.fwd_off + TOKENS * b.n], &fwd_ref);
                let dx_ref =
                    cpu_transpose_reference(TOKENS, b.n, b.k, &b.d_y, &b.codes_ref, b.scale_ref);
                let (m2, d2) = bit_compare(&dx_a[s.dx_off..s.dx_off + TOKENS * b.k], &dx_ref);
                let dl_ref = cpu_ste_reference(TOKENS, b.n, b.k, &b.d_y, &b.x);
                let (m3, d3) = bit_compare(&dl_a[s.dl_off..s.dl_off + b.n * b.k], &dl_ref);
                if m1 != 0 || m2 != 0 || m3 != 0 {
                    br5_ok = false;
                    println!(
                        "BR5 tensor {i} (n={} k={}): fwd={m1} (max {d1:.3e}) dx={m2} (max {d2:.3e}) dl={m3} (max {d3:.3e})",
                        b.n, b.k
                    );
                }
            }
            // BR5b: determinism — two batched steps bit-identical
            let (det_f, _) = bit_compare(&fwd_a, &fwd_b);
            let (det_x, _) = bit_compare(&dx_a, &dx_b);
            let (det_l, _) = bit_compare(&dl_a, &dl_b);
            let sa_bits: Vec<u32> = scales_a.iter().map(|v| v.to_bits()).collect();
            let sb_bits: Vec<u32> = scales_b.iter().map(|v| v.to_bits()).collect();
            if sa_bits != sb_bits || det_f != 0 || det_x != 0 || det_l != 0 {
                br5_ok = false;
                println!("BR5 determinism: two batched steps differ");
            }
            println!(
                "BR5a+BR5b batched-crossing bridge: {}",
                if br5_ok { "PASS" } else { "FAIL" }
            );
            if !br5_ok {
                failures.push("BR5 batched bridge composition".into());
            }

            // the codes slot check (D2H the batch, compare bytes per slot)
            let codes_host = {
                let mut pin = cuda_core::PinnedHostBuffer::<i8>::zeroed(&ctx, codes_off)
                    .expect("pinned codes");
                unsafe {
                    cuda_core::memcpy_dtoh_async::<i8>(
                        pin.as_mut_ptr(),
                        bb.codes_dev.device_pointer().cu_deviceptr(),
                        pin.len(),
                        &stream,
                    )
                    .expect("D2H codes");
                }
                ctx_sync(&stream);
                pin.as_slice().to_vec()
            };
            let mut codes_ok = true;
            for (s, b) in slots.iter().zip(bt.iter()) {
                if codes_host[s.codes_off..s.codes_off + b.n * b.k] != b.codes_ref[..] {
                    codes_ok = false;
                    println!("BR5 codes differ for tensor n={} k={}", b.n, b.k);
                }
            }
            println!(
                "BR5a codes bytes: {}",
                if codes_ok { "PASS" } else { "FAIL" }
            );
            if !codes_ok {
                failures.push("BR5 codes bytes".into());
            }

            // BR5c: fault injection — one latent forced far outside its
            // draw class must trip the comparison (the absmean shifts by
            // thousands of ULPs — the trip is by construction, proving the
            // gates see real data)
            {
                let mut bad = bt_refs.clone();
                let mut bad_lat = bad[3].latent.to_vec();
                bad_lat[7] = 4.0;
                let (bn, bk) = (bad[3].n, bad[3].k);
                let (bx, bdy) = (bad[3].x, bad[3].d_y);
                let latent = bad_lat;
                bad[3] = BridgeTensorRef {
                    n: bn,
                    k: bk,
                    latent: &latent,
                    x: bx,
                    d_y: bdy,
                };
                let (scales_c, fwd_c, _, _) = bb.step(&slots, &bad, &tern, &stream, BW);
                let b3 = &bt[3];
                let trip = scales_c[3].to_bits() != b3.scale_ref.to_bits()
                    || bit_compare(
                        &fwd_c[slots[3].fwd_off..slots[3].fwd_off + TOKENS * b3.n],
                        &cpu_reference(TOKENS, b3.n, b3.k, &b3.x, &b3.codes_ref, b3.scale_ref),
                    )
                    .0 != 0;
                println!(
                    "BR5c fault injection: {}",
                    if trip {
                        "TRIPPED (PASS)"
                    } else {
                        "NO TRIP (FAIL)"
                    }
                );
                if !trip {
                    failures.push("BR5c fault injection".into());
                }
            }

            // BR5d: the decomposition — the batched seams isolated, then
            // the full step (staging fill + copies + launches + syncs)
            // vs BR4's full/roundtrip baselines
            for _ in 0..3 {
                let _ = bb.step(&slots, &bt_refs, &tern, &stream, BW);
            }
            // (i) the batched scale read alone: ONE 56B D2H + sync
            {
                const SYNC_ITERS: usize = 200;
                let t0 = Instant::now();
                for _ in 0..SYNC_ITERS {
                    unsafe {
                        cuda_core::memcpy_dtoh_async::<f32>(
                            bb.scales_pin.as_mut_ptr(),
                            bb.scales_dev.device_pointer().cu_deviceptr(),
                            bb.scales_pin.len(),
                            &stream,
                        )
                        .expect("D2H scales timed");
                    }
                    ctx_sync(&stream);
                }
                let batched_scale_ms = t0.elapsed().as_secs_f64() * 1e3 / SYNC_ITERS as f64;
                println!(
                    "BR5d batched scale read: {batched_scale_ms:.6} ms/step (ONE {n}x4B D2H + sync; BR3 unbatched: {scale_sync_ms:.3} ms over 14 reads)",
                    n = n_tensors,
                );
            }
            // (ii) the batched crossing API alone: 3 H2D + 4 D2H
            {
                const CROSS_ITERS: usize = 100;
                let t0 = Instant::now();
                for _ in 0..CROSS_ITERS {
                    unsafe {
                        cuda_core::memcpy_htod_async::<f32>(
                            bb.lat_dev.device_pointer().cu_deviceptr(),
                            bb.lat_pin.as_ptr(),
                            bb.lat_pin.len(),
                            &stream,
                        )
                        .expect("H2D timed");
                        cuda_core::memcpy_htod_async::<f32>(
                            bb.x_dev.device_pointer().cu_deviceptr(),
                            bb.x_pin.as_ptr(),
                            bb.x_pin.len(),
                            &stream,
                        )
                        .expect("H2D timed");
                        cuda_core::memcpy_htod_async::<f32>(
                            bb.dy_dev.device_pointer().cu_deviceptr(),
                            bb.dy_pin.as_ptr(),
                            bb.dy_pin.len(),
                            &stream,
                        )
                        .expect("H2D timed");
                        cuda_core::memcpy_dtoh_async::<f32>(
                            bb.fwd_pin.as_mut_ptr(),
                            bb.fwd_dev.device_pointer().cu_deviceptr(),
                            bb.fwd_pin.len(),
                            &stream,
                        )
                        .expect("D2H timed");
                        cuda_core::memcpy_dtoh_async::<f32>(
                            bb.dl_pin.as_mut_ptr(),
                            bb.dl_dev.device_pointer().cu_deviceptr(),
                            bb.dl_pin.len(),
                            &stream,
                        )
                        .expect("D2H timed");
                    }
                    ctx_sync(&stream);
                }
                let cross_ms = t0.elapsed().as_secs_f64() * 1e3 / CROSS_ITERS as f64;
                println!(
                    "BR5d batched crossings (3 H2D + 2 D2H, {mb:.1} MB): {cross_ms:.3} ms/step vs BR3's 42 unbatched copies (~1.2 ms)",
                    mb = (bb.lat_pin.num_bytes() + bb.x_pin.num_bytes() + bb.dy_pin.num_bytes()
                        + bb.fwd_pin.num_bytes() + bb.dl_pin.num_bytes()) as f64 / 1e6,
                );
            }
            // (iii) the full batched step
            let t0 = Instant::now();
            for _ in 0..FULL_ITERS {
                let _ = bb.step(&slots, &bt_refs, &tern, &stream, BW);
            }
            let br5_full_ms = t0.elapsed().as_secs_f64() * 1e3 / FULL_ITERS as f64;
            println!(
                "BR5d batched bridge full step (incl. staging fill + all crossings): {br5_full_ms:.3} ms/step — {sp:.1}x vs cpu_production, vs BR4 full {br4_full32:.3} / roundtrip {br4_rt32:.3} ms",
                sp = cpu_prod_ms / br5_full_ms.max(1e-9),
            );
            if !(br5_full_ms > 0.0) {
                failures.push("BR5 timing degenerate".into());
            }

            // G8: the batched-bridge fingerprint (the cross-host check for
            // the rung-3 form — the same binary on 9b99 and a772)
            let mut br5_outs: Vec<Vec<f32>> = Vec::new();
            br5_outs.push(scales_a.clone());
            br5_outs.push(fwd_a.clone());
            br5_outs.push(dx_a.clone());
            br5_outs.push(dl_a.clone());
            let g8 = hash_outs(&br5_outs);
            println!("G8 batched-bridge gpu-output fingerprint: 0x{g8:016x}");
        }

        // ---- B8: the SEGMENTED STE — the rung-3 offload's ---------------
        // harness-faithful accumulation form. The production harness
        // accumulates gradients PER SEQUENCE (per-seq grads buffers built
        // t-ascending from 0, then element-wise seq-ascending adds into the
        // batch accumulator) — a TWO-LEVEL grouping the flat t-ascending
        // chain does NOT reproduce bit-for-bit in general. B8 gates the
        // segmented kernel against the two-level reference, pins its
        // determinism, and proves NON-VACUITY with a crafted adversarial
        // input where the flat and grouped forms provably diverge.
        {
            const SEQ4: usize = 4;
            const BW8: usize = 32;
            let mut b8_outs: Vec<Vec<f32>> = Vec::new();
            let mut b8_ok = true;
            for (i, (a, b)) in arms.iter().zip(bt.iter()).enumerate() {
                let dl_scratch = Arc::new(
                    api::zeros::<f32>(&[b.n * b.k])
                        .sync_on(&stream)
                        .expect("alloc dl b8"),
                );
                tern.ste_grad_segmented_wide_into(
                    &dl_scratch,
                    &a.dy,
                    &a.x,
                    TOKENS,
                    b.n,
                    b.k,
                    SEQ4,
                    BW8,
                )
                .expect("segmented ste");
                let gpu1 = dl_scratch
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H b8 1");
                tern.ste_grad_segmented_wide_into(
                    &dl_scratch,
                    &a.dy,
                    &a.x,
                    TOKENS,
                    b.n,
                    b.k,
                    SEQ4,
                    BW8,
                )
                .expect("segmented ste 2");
                let gpu2 = dl_scratch
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H b8 2");
                let seg_ref = cpu_ste_segmented_reference(TOKENS, b.n, b.k, SEQ4, &b.d_y, &b.x);
                let (mm, _) = bit_compare(&gpu1, &seg_ref);
                let (det, _) = bit_compare(&gpu1, &gpu2);
                if mm != 0 || det != 0 {
                    b8_ok = false;
                    println!(
                        "B8 tensor {i} (n={} k={}): vs_seg_ref={mm} det={det}",
                        b.n, b.k
                    );
                }
                b8_outs.push(gpu1);
            }
            println!(
                "B8a+8b segmented STE vs the two-level reference: {}",
                if b8_ok { "PASS" } else { "FAIL" }
            );
            if !b8_ok {
                failures.push("B8 segmented STE".into());
            }

            // B8d: the non-vacuity control — a crafted input where the
            // flat and grouped accumulations PROVABLY diverge: sequence
            // 0 sums to exactly 2^24 (four 2^22 terms — exact), then
            // every later sequence contributes four +1s — per-sequence
            // sums S_s = 4, and 2^24 + 4 is EXACT (a multiple of
            // ulp(2^24) = 2), so the grouped chain grows
            // 2^24 + 4 + 4 + … while the flat chain's +1s each hit
            // 2^24 + 1 — not representable, ties-to-even — and round
            // back to 2^24 forever.
            // Both kernels run on it; the segmented must match the
            // grouped reference AND differ from the flat reference —
            // proving the gate sees the grouping, not a shared bug.
            {
                let (n8, k8) = (4usize, 32usize);
                let mut d_y = vec![0.0f32; TOKENS * n8];
                let x8 = vec![1.0f32; TOKENS * k8];
                for t in 0..TOKENS {
                    for i in 0..n8 {
                        d_y[t * n8 + i] = if t < SEQ4 { 4_194_304.0 } else { 1.0 };
                    }
                }
                let dy_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(d_y.clone()))
                        .sync_on(&stream)
                        .expect("H2D adv dy"),
                );
                let x_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(x8.clone()))
                        .sync_on(&stream)
                        .expect("H2D adv x"),
                );
                let dl_dev = Arc::new(
                    api::zeros::<f32>(&[n8 * k8])
                        .sync_on(&stream)
                        .expect("alloc adv dl"),
                );
                tern.ste_grad_segmented_wide_into(
                    &dl_dev, &dy_dev, &x_dev, TOKENS, n8, k8, SEQ4, BW8,
                )
                .expect("adv segmented");
                let seg_gpu = dl_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H adv seg");
                tern.ste_grad_batched_wide_into(&dl_dev, &dy_dev, &x_dev, TOKENS, n8, k8, BW8)
                    .expect("adv flat");
                let flat_gpu = dl_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H adv flat");
                let seg_ref = cpu_ste_segmented_reference(TOKENS, n8, k8, SEQ4, &d_y, &x8);
                let flat_ref = cpu_ste_reference(TOKENS, n8, k8, &d_y, &x8);
                let (mm_seg, _) = bit_compare(&seg_gpu, &seg_ref);
                let (mm_flat_vs_segref, _) = bit_compare(&flat_gpu, &seg_ref);
                let (refs_differ, _) = bit_compare(&flat_ref, &seg_ref);
                let control = mm_seg == 0 && mm_flat_vs_segref != 0 && refs_differ != 0;
                println!(
                    "B8d adversarial control: segmented==grouped_ref ({mm_seg} mismatches), flat!=grouped_ref ({mm_flat_vs_segref} mismatches), refs differ ({refs_differ}) — {}",
                    if control { "PASS (the grouping is real)" } else { "FAIL" }
                );
                if !control {
                    failures.push("B8d adversarial control".into());
                }
                b8_outs.push(seg_gpu);
            }

            // G9: the segmented-STE fingerprint (the cross-host pair-check)
            let g9 = hash_outs(&b8_outs);
            println!("G9 segmented-STE gpu-output fingerprint: 0x{g9:016x}");
        }

        // ---- E: the rung-4 spike's POC — bit-exact exp by shared ------
        // formula. The transcendental is ELIMINATED (a fixed-order f32
        // polynomial defined ONCE, evaluated by both sides); the gate
        // question is whether the two evaluations round identically —
        // the FMA-contraction seam lives in exactly these Horner
        // mul+add pairs (the rung-2 STE finding says this toolchain
        // emits separately-rounded ops; E1 pins it for the polynomial
        // class). E4 records the ACCURACY seam vs libm (the Horner
        // rounding amplified 256× by the squarings — a property of the
        // construction, not a gate failure).
        {
            use dashi_kernels::cutile_ternary::bitexact_exp;
            let mut e_outs: Vec<Vec<f32>> = Vec::new();
            // draw classes: the realistic softmax domain (score −
            // rowmax, bounded by the max subtraction) and the boundary
            // probes (the clamp edge, zero, tiny, subnormal-territory)
            let mut draws: Vec<(String, Vec<f32>)> = Vec::new();
            {
                let mut rng = SplitMix64::new(0xE4_0000);
                let realistic: Vec<f32> = (0..4096)
                    .map(|_| (rng.uniform(-40.0, 0.0)) as f32)
                    .collect();
                draws.push(("realistic[-40,0]".into(), realistic));
                let boundary: Vec<f32> = vec![
                    0.0, -0.0, -1e-30, -1.0, -86.9, -87.0, -87.1, -100.0, -104.0, -150.0, -1e38,
                ];
                draws.push(("boundary".into(), boundary));
            }
            let mut e_ok = true;
            let mut max_rel: f64 = 0.0;
            let mut worst_x: f32 = 0.0;
            for (name, xs) in &draws {
                let n = xs.len();
                let x_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(xs.clone()))
                        .sync_on(&stream)
                        .expect("H2D exp x"),
                );
                let out_dev = Arc::new(
                    api::zeros::<f32>(&[n])
                        .sync_on(&stream)
                        .expect("alloc exp out"),
                );
                tern.bitexact_exp_poc_into(&out_dev, &x_dev, n)
                    .expect("exp poc");
                let gpu1 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H exp 1");
                tern.bitexact_exp_poc_into(&out_dev, &x_dev, n)
                    .expect("exp poc 2");
                let gpu2 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H exp 2");
                let cpu: Vec<f32> = xs.iter().map(|&v| bitexact_exp(v)).collect();
                let (mm, _) = bit_compare(&gpu1, &cpu);
                let (det, _) = bit_compare(&gpu1, &gpu2);
                // E4: the accuracy seam vs libm (recorded, not gated)
                for (i, &v) in xs.iter().enumerate() {
                    if v >= -87.0 && v <= 0.0 {
                        let want = v.exp();
                        let rel = if want.abs() > 0.0 {
                            ((gpu1[i] - want) / want).abs() as f64
                        } else {
                            0.0
                        };
                        if rel > max_rel {
                            max_rel = rel;
                            worst_x = v;
                        }
                    }
                }
                println!("E1+E2 bitexact_exp {name}: bit_mismatches_vs_cpu={mm} det={det} (n={n})");
                if mm != 0 || det != 0 {
                    e_ok = false;
                }
                e_outs.push(gpu1);
            }
            // E3: fault injection — one perturbed input must trip
            {
                let mut bad = draws[0].1.clone();
                bad[7] += 0.5;
                let x_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(bad.clone()))
                        .sync_on(&stream)
                        .expect("H2D exp bad"),
                );
                let out_dev = Arc::new(
                    api::zeros::<f32>(&[bad.len()])
                        .sync_on(&stream)
                        .expect("alloc"),
                );
                tern.bitexact_exp_poc_into(&out_dev, &x_dev, bad.len())
                    .expect("poc bad");
                let gpu = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H bad");
                let ref_cpu: Vec<f32> = draws[0].1.iter().map(|&v| bitexact_exp(v)).collect();
                let (mm, _) = bit_compare(&gpu, &ref_cpu);
                let trip = mm != 0;
                println!(
                    "E3 fault injection: {}",
                    if trip {
                        "TRIPPED (PASS)"
                    } else {
                        "NO TRIP (FAIL)"
                    }
                );
                if !trip {
                    e_ok = false;
                }
            }
            println!(
                "E4 accuracy seam vs libm: max relative error {max_rel:.3e} (worst at x={worst_x}) — the construction's recorded cost (Horner rounding ×256 amplification)"
            );
            println!("E verdict: {}", if e_ok { "PASS" } else { "FAIL" });
            if !e_ok {
                failures.push("E bitexact exp".into());
            }
            let g10 = hash_outs(&e_outs);
            println!("G10 bitexact-exp gpu-output fingerprint: 0x{g10:016x}");
        }
    }

    // ---- rung 2 wave C: order-preserving coalescing — C1..C3 ------------
    // The wide kernels: W LANES = W adjacent outputs per program (the
    // transpose/STE lane form) or W-wide tile loads consumed serially via
    // extract (the forward). Each output element's op sequence is the CPU
    // reference's own — bit-exactness is preserved under coalescing (the
    // rung-1 gate's proven property), re-pinned here per (kernel, W).
    {
        // C1 + C2: bit-exactness + determinism at W ∈ {8, 16, 32} over the
        // class shapes (K % W == 0) + small-shape arms, both draws. The
        // launch-1 outputs feed the G7 wide-kernel fingerprint (the
        // cross-host bit-identity check for rung-2's final form).
        let mut c_outs: Vec<Vec<f32>> = Vec::new();
        let mut c_codes: Vec<Vec<i8>> = Vec::new();
        let mut c_scales: Vec<f32> = Vec::new();
        let mut c_arms: Vec<(usize, usize, usize, &str, usize)> = Vec::new();
        for &(n, k, _) in &CLASS_SHAPES {
            for &draw in &["realistic", "stress"] {
                for &w in &[8usize, 16, 32] {
                    c_arms.push((n, k, TOKENS, draw, w));
                }
            }
        }
        for &(n, k, w) in &[(3usize, 8usize, 8usize), (5, 16, 16)] {
            c_arms.push((n, k, 4, "generic", w));
        }
        for &(n, k, m, draw, w) in &c_arms {
            let seed = 0xC0DE_0000u64
                ^ ((n as u64) << 32)
                ^ ((k as u64) << 16)
                ^ ((w as u64) << 8)
                ^ m as u64;
            let x_bound = if draw == "stress" { 100.0 } else { 3.0 };
            let inp = arm_inputs(n, k, m, seed, x_bound);
            let mut rng = SplitMix64::new(seed ^ 0xD7_11);
            let d_y: Vec<f32> = (0..m * n)
                .map(|_| rng.uniform(-x_bound, 2.0 * x_bound))
                .collect();

            let cpu_fwd = cpu_reference(m, n, k, &inp.x, &inp.codes, inp.scale);
            let cpu_dx = cpu_transpose_reference(m, n, k, &d_y, &inp.codes, inp.scale);
            let cpu_dl = cpu_ste_reference(m, n, k, &d_y, &inp.x);

            let dy_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(d_y.clone()))
                    .sync_on(&stream)
                    .expect("H2D dy"),
            );
            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(inp.x.clone()))
                    .sync_on(&stream)
                    .expect("H2D x"),
            );
            let codes_dev = Arc::new(
                api::copy_host_vec_to_device::<i8>(&Arc::new(inp.codes.clone()))
                    .sync_on(&stream)
                    .expect("H2D codes"),
            );
            let out_dev = Arc::new(
                api::zeros::<f32>(&[m * n])
                    .sync_on(&stream)
                    .expect("alloc out"),
            );
            let dx_dev = Arc::new(
                api::zeros::<f32>(&[m * k])
                    .sync_on(&stream)
                    .expect("alloc dx"),
            );
            let dl_dev = Arc::new(
                api::zeros::<f32>(&[n * k])
                    .sync_on(&stream)
                    .expect("alloc dl"),
            );

            tern.accumulate_batched_wide_into(&out_dev, &x_dev, &codes_dev, inp.scale, m, n, k, w)
                .expect("fwd wide 1");
            let g1 = out_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h f1");
            tern.accumulate_batched_wide_into(&out_dev, &x_dev, &codes_dev, inp.scale, m, n, k, w)
                .expect("fwd wide 2");
            let g2 = out_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h f2");
            tern.transpose_batched_wide_into(&dx_dev, &dy_dev, &codes_dev, inp.scale, m, n, k, w)
                .expect("tr wide 1");
            let t1 = dx_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h t1");
            tern.transpose_batched_wide_into(&dx_dev, &dy_dev, &codes_dev, inp.scale, m, n, k, w)
                .expect("tr wide 2");
            let t2 = dx_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h t2");
            tern.ste_grad_batched_wide_into(&dl_dev, &dy_dev, &x_dev, m, n, k, w)
                .expect("ste wide 1");
            let s1 = dl_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h s1");
            tern.ste_grad_batched_wide_into(&dl_dev, &dy_dev, &x_dev, m, n, k, w)
                .expect("ste wide 2");
            let s2 = dl_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h s2");

            let (f_mm, f_max) = bit_compare(&g1, &cpu_fwd);
            let (f_mm2, _) = bit_compare(&g2, &g1);
            let (t_mm, t_max) = bit_compare(&t1, &cpu_dx);
            let (t_mm2, _) = bit_compare(&t2, &t1);
            let (s_mm, s_max) = bit_compare(&s1, &cpu_dl);
            let (s_mm2, _) = bit_compare(&s2, &s1);
            let ok = f_mm == 0 && f_mm2 == 0 && t_mm == 0 && t_mm2 == 0 && s_mm == 0 && s_mm2 == 0;
            println!(
                "C1+C2 wide n={n} k={k} m={m} w={w} draw={draw}: fwd={f_mm}/{f_max:.1e} tr={t_mm}/{t_max:.1e} ste={s_mm}/{s_max:.1e} det={f_mm2}/{t_mm2}/{s_mm2} {}",
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                failures.push(format!("C1/C2 wide n={n} k={k} m={m} w={w} draw={draw}"));
            }
            c_outs.push(g1);
            c_outs.push(t1);
            c_outs.push(s1);
        }

        // C1b: the WIDE ternarize (P1 extract-form + P2) — scale bits +
        // code bytes vs the CPU kernel, at each W (class shapes:
        // len % W == 0 for all).
        for &(n, k, _) in &CLASS_SHAPES {
            for &w in &[8usize, 16, 32] {
                let seed = 0x7E5_0000u64 ^ ((n as u64) << 20) ^ ((k as u64) << 8) ^ w as u64;
                let mut rng = SplitMix64::new(seed);
                let latent: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.3, 0.9)).collect();
                let mut scale_ref = 0.0f32;
                let mut codes_ref = vec![0i8; n * k];
                ternarize(&latent, &mut scale_ref, &mut codes_ref);
                let latent_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(latent.clone()))
                        .sync_on(&stream)
                        .expect("H2D latent"),
                );
                let scale_dev = Arc::new(api::zeros::<f32>(&[1]).sync_on(&stream).expect("s"));
                let codes_dev = Arc::new(api::zeros::<i8>(&[n * k]).sync_on(&stream).expect("c"));
                tern.ternarize_wide_into(&scale_dev, &codes_dev, &latent_dev, n * k, w)
                    .expect("ternarize wide 1");
                let s1 = scale_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("s1");
                let c1 = codes_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("c1");
                tern.ternarize_wide_into(&scale_dev, &codes_dev, &latent_dev, n * k, w)
                    .expect("ternarize wide 2");
                let s2 = scale_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("s2");
                let c2 = codes_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("c2");
                let ok = s1[0].to_bits() == scale_ref.to_bits()
                    && c1 == codes_ref
                    && s2[0].to_bits() == s1[0].to_bits()
                    && c2 == c1;
                println!(
                    "C1b ternarize-wide n={n} k={k} w={w}: scale_bits={} codes_bytes={} det={} {}",
                    if s1[0].to_bits() == scale_ref.to_bits() {
                        "PASS"
                    } else {
                        "FAIL"
                    },
                    if c1 == codes_ref { "PASS" } else { "FAIL" },
                    if s2[0].to_bits() == s1[0].to_bits() && c2 == c1 {
                        "PASS"
                    } else {
                        "FAIL"
                    },
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    failures.push(format!("C1b ternarize-wide n={n} k={k} w={w}"));
                }
                c_scales.push(s1[0]);
                c_codes.push(c1);
            }
        }

        // C3: the throughput table — per kernel class, scalar vs wide per
        // W, on the step-class workload (CUDA events, warm JIT), plus the
        // CPU production arm per class for the speedup baseline.
        println!("C3 throughput table (ms per step-class workload, 256 tokens):");
        for &(n, k, launches) in &CLASS_SHAPES {
            let inp = arm_inputs(
                n,
                k,
                TOKENS,
                0x7E4B_E4Cu64 ^ ((n as u64) << 20) ^ k as u64,
                3.0,
            );
            let mut rng = SplitMix64::new(0x7E4B_E4Cu64 ^ ((n as u64) << 21) ^ k as u64);
            let d_y: Vec<f32> = (0..TOKENS * n).map(|_| rng.uniform(-3.0, 6.0)).collect();

            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(inp.x.clone()))
                    .sync_on(&stream)
                    .expect("H2D x"),
            );
            let dy_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(d_y.clone()))
                    .sync_on(&stream)
                    .expect("H2D dy"),
            );
            let codes_dev = Arc::new(
                api::copy_host_vec_to_device::<i8>(&Arc::new(inp.codes.clone()))
                    .sync_on(&stream)
                    .expect("H2D codes"),
            );
            let out_dev = Arc::new(
                api::zeros::<f32>(&[TOKENS * n])
                    .sync_on(&stream)
                    .expect("o"),
            );
            let dx_dev = Arc::new(
                api::zeros::<f32>(&[TOKENS * k])
                    .sync_on(&stream)
                    .expect("dx"),
            );
            let dl_dev = Arc::new(api::zeros::<f32>(&[n * k]).sync_on(&stream).expect("dl"));

            const C3_ITERS: usize = 50;
            let time_it = |launch: &dyn Fn()| -> f64 {
                for _ in 0..5 {
                    launch();
                }
                ctx.synchronize().expect("c3 warm");
                let start = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
                    .expect("ev s");
                for _ in 0..C3_ITERS {
                    launch();
                }
                let end = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
                    .expect("ev e");
                ctx.synchronize().expect("c3 sync");
                start.elapsed_ms(&end).expect("ms") as f64 / C3_ITERS as f64
            };

            let fwd_scalar = time_it(&|| {
                for _ in 0..launches {
                    tern.accumulate_batched_into(
                        &out_dev, &x_dev, &codes_dev, inp.scale, TOKENS, n, k,
                    )
                    .expect("fwd s");
                }
            });
            let tr_scalar = time_it(&|| {
                for _ in 0..launches {
                    tern.transpose_batched_into(
                        &dx_dev, &dy_dev, &codes_dev, inp.scale, TOKENS, n, k,
                    )
                    .expect("tr s");
                }
            });
            let ste_scalar = time_it(&|| {
                for _ in 0..launches {
                    tern.ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, TOKENS, n, k)
                        .expect("ste s");
                }
            });

            // the CPU production arm for this class (single measurement
            // per class; the probe is X925-pinned)
            const C3_CPU_ITERS: usize = 3;
            let t0 = Instant::now();
            for _ in 0..C3_CPU_ITERS {
                for _ in 0..launches {
                    let _ = cpu_reference(TOKENS, n, k, &inp.x, &inp.codes, inp.scale);
                }
            }
            let fwd_cpu = t0.elapsed().as_secs_f64() * 1e3 / C3_CPU_ITERS as f64;
            let t0 = Instant::now();
            for _ in 0..C3_CPU_ITERS {
                for _ in 0..launches {
                    let _ = cpu_transpose_reference(TOKENS, n, k, &d_y, &inp.codes, inp.scale);
                }
            }
            let tr_cpu = t0.elapsed().as_secs_f64() * 1e3 / C3_CPU_ITERS as f64;
            let t0 = Instant::now();
            for _ in 0..C3_CPU_ITERS {
                for _ in 0..launches {
                    let _ = cpu_ste_reference(TOKENS, n, k, &d_y, &inp.x);
                }
            }
            let ste_cpu = t0.elapsed().as_secs_f64() * 1e3 / C3_CPU_ITERS as f64;

            for &w in &[8usize, 16, 32] {
                let fwd_w = time_it(&|| {
                    for _ in 0..launches {
                        tern.accumulate_batched_wide_into(
                            &out_dev, &x_dev, &codes_dev, inp.scale, TOKENS, n, k, w,
                        )
                        .expect("fwd w");
                    }
                });
                let tr_w = time_it(&|| {
                    for _ in 0..launches {
                        tern.transpose_batched_wide_into(
                            &dx_dev, &dy_dev, &codes_dev, inp.scale, TOKENS, n, k, w,
                        )
                        .expect("tr w");
                    }
                });
                let ste_w = time_it(&|| {
                    for _ in 0..launches {
                        tern.ste_grad_batched_wide_into(&dl_dev, &dy_dev, &x_dev, TOKENS, n, k, w)
                            .expect("ste w");
                    }
                });
                println!(
                    "  n={n} k={k} x{launches} w={w}: fwd {fwd_scalar:.2} -> {fwd_w:.2} ms ({fs:.1}x vs scalar, {fc:.1}x vs cpu) | tr {tr_scalar:.2} -> {tr_w:.2} ({ts:.1}x, {tc:.1}x vs cpu) | ste {ste_scalar:.2} -> {ste_w:.2} ({ss:.1}x, {sc:.1}x vs cpu)",
                    fs = fwd_scalar / fwd_w.max(1e-9),
                    fc = fwd_cpu / fwd_w.max(1e-9),
                    ts = tr_scalar / tr_w.max(1e-9),
                    tc = tr_cpu / tr_w.max(1e-9),
                    ss = ste_scalar / ste_w.max(1e-9),
                    sc = ste_cpu / ste_w.max(1e-9),
                );
            }
            println!(
                "  n={n} k={k} x{launches} cpu-arm: fwd={fwd_cpu:.2} tr={tr_cpu:.2} ste={ste_cpu:.2} ms",
            );
        }

        // G7: the wide-kernel fingerprint — the cross-host bit-identity
        // check for rung-2's final (coalesced) form.
        let c_fp = hash_b_outputs(&c_outs, &[], &c_scales, &c_codes);
        println!("G7 wide-kernel gpu-output fingerprint: 0x{c_fp:016x}");

        // C5: the software-pipelining SPIKE (timeboxed rung-3 question:
        // can double-buffered prefetch break the serial-chain latency
        // floor?). Minimal matrix: class shapes x realistic draw at the
        // shipping W=32, bit-exact + determinism + the timing verdict.
        for &(n, k, launches) in &CLASS_SHAPES {
            let inp = arm_inputs(
                n,
                k,
                TOKENS,
                0x7E4B_E4Cu64 ^ ((n as u64) << 20) ^ k as u64,
                3.0,
            );
            let mut rng = SplitMix64::new(0x7E4B_E4Cu64 ^ ((n as u64) << 22) ^ k as u64);
            let d_y: Vec<f32> = (0..TOKENS * n).map(|_| rng.uniform(-3.0, 6.0)).collect();
            let cpu_dx = cpu_transpose_reference(TOKENS, n, k, &d_y, &inp.codes, inp.scale);
            let dy_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(d_y.clone()))
                    .sync_on(&stream)
                    .expect("H2D dy"),
            );
            let codes_dev = Arc::new(
                api::copy_host_vec_to_device::<i8>(&Arc::new(inp.codes.clone()))
                    .sync_on(&stream)
                    .expect("H2D codes"),
            );
            let dx_dev = Arc::new(
                api::zeros::<f32>(&[TOKENS * k])
                    .sync_on(&stream)
                    .expect("dx"),
            );

            tern.transpose_batched_wide_pipe_into(
                &dx_dev, &dy_dev, &codes_dev, inp.scale, TOKENS, n, k, 32,
            )
            .expect("pipe 1");
            let p1 = dx_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h p1");
            tern.transpose_batched_wide_pipe_into(
                &dx_dev, &dy_dev, &codes_dev, inp.scale, TOKENS, n, k, 32,
            )
            .expect("pipe 2");
            let p2 = dx_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("d2h p2");
            let (pm, pmax) = bit_compare(&p1, &cpu_dx);
            let (pm2, _) = bit_compare(&p2, &p1);
            let ok = pm == 0 && pm2 == 0;
            println!(
                "C5a pipe-transpose n={n} k={k} w=32: mismatches_vs_cpu={pm} det={pm2} max_delta={pmax:.1e} {}",
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                failures.push(format!("C5a pipe-transpose n={n} k={k}"));
            }

            const C5_ITERS: usize = 50;
            let time_pipe = |launch: &dyn Fn()| -> f64 {
                for _ in 0..5 {
                    launch();
                }
                ctx.synchronize().expect("c5 warm");
                let start = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
                    .expect("ev s");
                for _ in 0..C5_ITERS {
                    launch();
                }
                let end = stream
                    .record_event(Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
                    .expect("ev e");
                ctx.synchronize().expect("c5 sync");
                start.elapsed_ms(&end).expect("ms") as f64 / C5_ITERS as f64
            };
            let plain = time_pipe(&|| {
                for _ in 0..launches {
                    tern.transpose_batched_wide_into(
                        &dx_dev, &dy_dev, &codes_dev, inp.scale, TOKENS, n, k, 32,
                    )
                    .expect("plain");
                }
            });
            let piped = time_pipe(&|| {
                for _ in 0..launches {
                    tern.transpose_batched_wide_pipe_into(
                        &dx_dev, &dy_dev, &codes_dev, inp.scale, TOKENS, n, k, 32,
                    )
                    .expect("pipe");
                }
            });
            println!(
                "C5b pipe-transpose timing n={n} k={k} x{launches}: plain={plain:.2} ms piped={piped:.2} ms -> {ratio:.2}x",
                ratio = plain / piped.max(1e-9),
            );
        }
    }

    // ---- rung 4 class 1: rmsnorm — R1..R5 --------------------------------
    // The first non-ternary class, bit-exact vs the PRODUCTION CPU
    // kernels (rmsnorm_forward_f32 / rmsnorm_backward_f32) — NO
    // companion: every op in the reference's fixed sequence is an IEEE
    // f32 primitive, the sqrt and both divisions emitted as
    // sqrt.rn/div.rn through the Tile IR's explicit NearestEven +
    // no-FTZ modes. THIS IS THE sqrt.rn-EMISSION PROBE rung 3 named: a
    // red R1 localizes to the sqrt/div seam and the class falls back
    // to the Newton-companion design (the rung-4 spike's decision
    // tree). Fail-closed either way.
    {
        use dashi_kernels::cutile_rung4::CutileRung4;
        use dashi_kernels::rmsnorm::{rmsnorm_backward_f32, rmsnorm_forward_f32};

        let rung4 = CutileRung4::from_stream(stream.clone());
        let eps = 1e-6f32;
        let mut r_outs: Vec<Vec<f32>> = Vec::new();
        let mut r_ok = true;

        let r_shapes: [(usize, usize); 4] = [(128, 256), (128, 5), (32, 16), (8, 3)];
        for &(d, rows) in &r_shapes {
            for draw in ["realistic", "stress"] {
                let seed = 0x5ACC_E5u64
                    ^ ((d as u64) << 24)
                    ^ ((rows as u64) << 8)
                    ^ draw.as_bytes().len() as u64;
                let mut rng = SplitMix64::new(seed);
                let (xr, wr, dr) = if draw == "realistic" {
                    // the real class: post-attention O(1) activations,
                    // trained sub-norm gains O(1), upstream grads O(1e-2)
                    (
                        (0..rows * d)
                            .map(|_| rng.uniform(-2.0, 4.0))
                            .collect::<Vec<f32>>(),
                        (0..d)
                            .map(|_| rng.uniform(0.25, 1.75))
                            .collect::<Vec<f32>>(),
                        (0..rows * d)
                            .map(|_| rng.uniform(-0.05, 0.1))
                            .collect::<Vec<f32>>(),
                    )
                } else {
                    (
                        (0..rows * d)
                            .map(|_| rng.uniform(-80.0, 160.0))
                            .collect::<Vec<f32>>(),
                        (0..d).map(|_| rng.uniform(-4.0, 8.0)).collect::<Vec<f32>>(),
                        (0..rows * d)
                            .map(|_| rng.uniform(-3.0, 6.0))
                            .collect::<Vec<f32>>(),
                    )
                };
                let x_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(xr.clone()))
                        .sync_on(&stream)
                        .expect("H2D rms x"),
                );
                let w_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(wr.clone()))
                        .sync_on(&stream)
                        .expect("H2D rms w"),
                );
                let d_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(dr.clone()))
                        .sync_on(&stream)
                        .expect("H2D rms dout"),
                );
                let out_dev = Arc::new(
                    api::zeros::<f32>(&[rows * d])
                        .sync_on(&stream)
                        .expect("alloc rms out"),
                );
                let dx_dev = Arc::new(
                    api::zeros::<f32>(&[rows * d])
                        .sync_on(&stream)
                        .expect("alloc rms dx"),
                );
                let dw_dev = Arc::new(
                    api::zeros::<f32>(&[rows * d])
                        .sync_on(&stream)
                        .expect("alloc rms dw"),
                );

                rung4
                    .rmsnorm_forward_into(&out_dev, &x_dev, &w_dev, rows, d, eps)
                    .expect("rms fwd 1");
                let g1 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H rms 1");
                rung4
                    .rmsnorm_forward_into(&out_dev, &x_dev, &w_dev, rows, d, eps)
                    .expect("rms fwd 2");
                let g2 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H rms 2");
                rung4
                    .rmsnorm_backward_into(&dx_dev, &dw_dev, &x_dev, &w_dev, &d_dev, rows, d, eps)
                    .expect("rms bwd 1");
                let bx1 = dx_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H rms dx");
                let bw1 = dw_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H rms dw");
                rung4
                    .rmsnorm_backward_into(&dx_dev, &dw_dev, &x_dev, &w_dev, &d_dev, rows, d, eps)
                    .expect("rms bwd 2");
                let bx2 = dx_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H rms dx 2");
                let bw2 = dw_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H rms dw 2");

                // the CPU reference: the PRODUCTION per-row call form
                let mut cpu_out = vec![0.0f32; rows * d];
                let mut cpu_dx = vec![0.0f32; rows * d];
                let mut cpu_dw = vec![0.0f32; rows * d];
                for r in 0..rows {
                    rmsnorm_forward_f32(
                        &xr[r * d..(r + 1) * d],
                        &wr,
                        eps,
                        &mut cpu_out[r * d..(r + 1) * d],
                    );
                    rmsnorm_backward_f32(
                        &xr[r * d..(r + 1) * d],
                        &wr,
                        eps,
                        &dr[r * d..(r + 1) * d],
                        &mut cpu_dx[r * d..(r + 1) * d],
                        &mut cpu_dw[r * d..(r + 1) * d],
                    );
                }

                let (fmm, fmax) = bit_compare(&g1, &cpu_out);
                let (fdet, _) = bit_compare(&g1, &g2);
                let (bmm, bmax) = bit_compare(&bx1, &cpu_dx);
                let (bwmm, bwmax) = bit_compare(&bw1, &cpu_dw);
                let (bdet, _) = bit_compare(&bx1, &bx2);
                let (bwdet, _) = bit_compare(&bw1, &bw2);
                let ok = fmm == 0 && fdet == 0 && bmm == 0 && bwmm == 0 && bdet == 0 && bwdet == 0;
                println!(
                    "R1+R2 rmsnorm d={d} rows={rows} draw={draw}: fwd mismatches={fmm} (max|d|={fmax:.1e}) bwd dx={bmm} (max|d|={bmax:.1e}) dw={bwmm} (max|d|={bwmax:.1e}) det={fdet}/{bdet}/{bwdet} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    r_ok = false;
                    failures.push(format!("R1/R2 rmsnorm d={d} rows={rows} draw={draw}"));
                }
                r_outs.push(g1);
                r_outs.push(bx1);
                r_outs.push(bw1);
            }
        }

        // R3: fault injection — one perturbed gain must trip the compare
        {
            let (d, rows) = (128usize, 32usize);
            let mut rng = SplitMix64::new(0xFA17_u64);
            let xr: Vec<f32> = (0..rows * d).map(|_| rng.uniform(-2.0, 4.0)).collect();
            let mut wr: Vec<f32> = (0..d).map(|_| rng.uniform(0.25, 1.75)).collect();
            let mut cpu_out = vec![0.0f32; rows * d];
            for r in 0..rows {
                rmsnorm_forward_f32(
                    &xr[r * d..(r + 1) * d],
                    &wr,
                    eps,
                    &mut cpu_out[r * d..(r + 1) * d],
                );
            }
            wr[3] += 0.5;
            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(xr))
                    .sync_on(&stream)
                    .expect("H2D rms fx"),
            );
            let w_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(wr))
                    .sync_on(&stream)
                    .expect("H2D rms fw"),
            );
            let out_dev = Arc::new(
                api::zeros::<f32>(&[rows * d])
                    .sync_on(&stream)
                    .expect("alloc"),
            );
            rung4
                .rmsnorm_forward_into(&out_dev, &x_dev, &w_dev, rows, d, eps)
                .expect("rms fx");
            let gpu = out_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H fx");
            let (mm, _) = bit_compare(&gpu, &cpu_out);
            let trip = mm != 0;
            println!(
                "R3 rmsnorm fault injection: {}",
                if trip {
                    "TRIPPED (PASS)"
                } else {
                    "NO TRIP (FAIL)"
                }
            );
            if !trip {
                r_ok = false;
                failures.push("R3 rmsnorm fault injection".into());
            }
            r_outs.push(gpu);
        }

        // R5: FD — f64 central differences validate the adjoint formula
        // (1e-6); the GPU f32 backward sits in the f32 band (1e-3 rel)
        // vs the f64 analytic — the CPU proptest's two-tier structure,
        // with the bit re-pin vs the CPU kernel.
        for &(d, rows) in &[(32usize, 4usize), (8usize, 3usize)] {
            let mut rng = SplitMix64::new(0xF0_u64 ^ (d as u64));
            let draw = |rng: &mut SplitMix64| rng.uniform(-2.0, 6.0) as f64;
            let x: Vec<f64> = (0..rows * d).map(|_| draw(&mut rng)).collect();
            let w: Vec<f64> = (0..d).map(|_| draw(&mut rng)).collect();
            let dout: Vec<f64> = (0..rows * d).map(|_| draw(&mut rng)).collect();
            let eps64 = 1e-6f64;

            let s_of = |row: &[f64]| -> f64 {
                let ms: f64 = row.iter().map(|v| v * v).sum::<f64>() / d as f64;
                1.0 / (ms + eps64).sqrt()
            };
            let j_fn = |x: &[f64]| -> f64 {
                let mut acc = 0.0f64;
                for r in 0..rows {
                    let s = s_of(&x[r * d..(r + 1) * d]);
                    for i in 0..d {
                        acc += w[i] * s * x[r * d + i] * dout[r * d + i];
                    }
                }
                acc
            };
            let analytic_dx: Vec<f64> = {
                let mut v = vec![0.0f64; rows * d];
                for r in 0..rows {
                    let s = s_of(&x[r * d..(r + 1) * d]);
                    let dot: f64 = (0..d).map(|i| w[i] * x[r * d + i] * dout[r * d + i]).sum();
                    for i in 0..d {
                        v[r * d + i] = s * w[i] * dout[r * d + i]
                            - (s * s * s / d as f64) * x[r * d + i] * dot;
                    }
                }
                v
            };
            let analytic_dw: Vec<f64> = {
                let mut v = vec![0.0f64; rows * d];
                for r in 0..rows {
                    let s = s_of(&x[r * d..(r + 1) * d]);
                    for i in 0..d {
                        v[r * d + i] = dout[r * d + i] * s * x[r * d + i];
                    }
                }
                v
            };

            let h = 1e-6f64;
            let mut fd_ok = true;
            for idx in 0..d.min(4) {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[idx] += h;
                xm[idx] -= h;
                let fd = (j_fn(&xp) - j_fn(&xm)) / (2.0 * h);
                if (fd - analytic_dx[idx]).abs() > 1e-6 * (1.0 + analytic_dx[idx].abs()) {
                    fd_ok = false;
                }
            }
            // w perturbations move every row's outputs (w is shared
            // across rows): FD of J wrt w_i vs the row-sum of the
            // analytic d_w columns
            for idx in 0..d.min(4) {
                let mut wp = w.clone();
                let mut wm = w.clone();
                wp[idx] += h;
                wm[idx] -= h;
                let jwp = {
                    let mut acc = 0.0f64;
                    for r in 0..rows {
                        let s = s_of(&x[r * d..(r + 1) * d]);
                        for i in 0..d {
                            acc += wp[i] * s * x[r * d + i] * dout[r * d + i];
                        }
                    }
                    acc
                };
                let jwm = {
                    let mut acc = 0.0f64;
                    for r in 0..rows {
                        let s = s_of(&x[r * d..(r + 1) * d]);
                        for i in 0..d {
                            acc += wm[i] * s * x[r * d + i] * dout[r * d + i];
                        }
                    }
                    acc
                };
                let fd = (jwp - jwm) / (2.0 * h);
                let col: f64 = (0..rows).map(|r| analytic_dw[r * d + idx]).sum();
                if (fd - col).abs() > 1e-6 * (1.0 + col.abs()) {
                    fd_ok = false;
                }
            }

            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let w32: Vec<f32> = w.iter().map(|&v| v as f32).collect();
            let d32: Vec<f32> = dout.iter().map(|&v| v as f32).collect();
            let mut cpu_dx = vec![0.0f32; rows * d];
            let mut cpu_dw = vec![0.0f32; rows * d];
            for r in 0..rows {
                rmsnorm_backward_f32(
                    &x32[r * d..(r + 1) * d],
                    &w32,
                    eps,
                    &d32[r * d..(r + 1) * d],
                    &mut cpu_dx[r * d..(r + 1) * d],
                    &mut cpu_dw[r * d..(r + 1) * d],
                );
            }
            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(x32))
                    .sync_on(&stream)
                    .expect("H2D fd x"),
            );
            let w_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(w32))
                    .sync_on(&stream)
                    .expect("H2D fd w"),
            );
            let d_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(d32))
                    .sync_on(&stream)
                    .expect("H2D fd d"),
            );
            let dx_dev = Arc::new(
                api::zeros::<f32>(&[rows * d])
                    .sync_on(&stream)
                    .expect("alloc fd dx"),
            );
            let dw_dev = Arc::new(
                api::zeros::<f32>(&[rows * d])
                    .sync_on(&stream)
                    .expect("alloc fd dw"),
            );
            rung4
                .rmsnorm_backward_into(&dx_dev, &dw_dev, &x_dev, &w_dev, &d_dev, rows, d, eps)
                .expect("rms fd launch");
            let gx = dx_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H fd dx");
            let gw = dw_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H fd dw");
            let mut band_ok = true;
            for i in 0..rows * d {
                if (gx[i] as f64 - analytic_dx[i]).abs() > 1e-3 * (1.0 + analytic_dx[i].abs()) {
                    band_ok = false;
                }
                if (gw[i] as f64 - analytic_dw[i]).abs() > 1e-4 * (1.0 + analytic_dw[i].abs()) {
                    band_ok = false;
                }
            }
            let (mmx, _) = bit_compare(&gx, &cpu_dx);
            let (mmw, _) = bit_compare(&gw, &cpu_dw);
            let ok = fd_ok && band_ok && mmx == 0 && mmw == 0;
            println!(
                "R5 rmsnorm-fd d={d} rows={rows}: fd_formula={} f32_band={} bit_vs_cpu(dx={mmx},dw={mmw}) {}",
                if fd_ok { "PASS" } else { "FAIL" },
                if band_ok { "PASS" } else { "FAIL" },
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                r_ok = false;
                failures.push(format!("R5 rmsnorm-fd d={d} rows={rows}"));
            }
            r_outs.push(gx);
            r_outs.push(gw);
        }

        println!("R rmsnorm verdict: {}", if r_ok { "PASS" } else { "FAIL" });
        if !r_ok {
            failures.push("R rmsnorm class".into());
        }
        let g11 = hash_outs(&r_outs);
        println!("G11 rmsnorm gpu-output fingerprint: 0x{g11:016x}");
    }

    // ---- rung 4 class 2: the bitexact attention forward — A1..A4 ------
    // The row-softmax + P·V pipeline with exp swapped for the shared
    // fixed-order polynomial — gated vs the COMPANION (the production
    // op sequence with bitexact_exp), NOT vs the production kernel
    // (whose libm exp differs by the recorded ~1.4e-5 seam — a model
    // trained on the bitexact path is a NEW experiment identity; the
    // owner's wiring decision, per the rung-4 spike). Production CPU
    // paths untouched.
    {
        use dashi_kernels::attention::attention_head_forward;
        use dashi_kernels::cutile_rung4::{attention_head_forward_bitexact, CutileRung4};

        let rung4 = CutileRung4::from_stream(stream.clone());
        let mut a_outs: Vec<Vec<f32>> = Vec::new();
        let mut a_ok = true;

        // shapes: the class head (t=4, hd=32 — the grokking recipe),
        // the smoke head (t=4, hd=8), degenerate (t=1), genericity
        // (t=7 — the GRID dim is arbitrary; the TILE dim d must be a
        // power of two, the DSL's constraint, and every production
        // head dim is)
        let a_shapes: [(usize, usize); 4] = [(4, 32), (4, 8), (1, 32), (7, 8)];
        for &(t, d) in &a_shapes {
            for draw in ["realistic", "stress"] {
                let seed = 0xA77_u64
                    ^ ((t as u64) << 20)
                    ^ ((d as u64) << 8)
                    ^ draw.as_bytes().len() as u64;
                let mut rng = SplitMix64::new(seed);
                let (qr, kr, vr) = if draw == "realistic" {
                    // the real class: post-rmsnorm O(1) activations
                    (
                        (0..t * d)
                            .map(|_| rng.uniform(-2.0, 4.0))
                            .collect::<Vec<f32>>(),
                        (0..t * d)
                            .map(|_| rng.uniform(-2.0, 4.0))
                            .collect::<Vec<f32>>(),
                        (0..t * d)
                            .map(|_| rng.uniform(-2.0, 4.0))
                            .collect::<Vec<f32>>(),
                    )
                } else {
                    (
                        (0..t * d)
                            .map(|_| rng.uniform(-40.0, 80.0))
                            .collect::<Vec<f32>>(),
                        (0..t * d)
                            .map(|_| rng.uniform(-40.0, 80.0))
                            .collect::<Vec<f32>>(),
                        (0..t * d)
                            .map(|_| rng.uniform(-40.0, 80.0))
                            .collect::<Vec<f32>>(),
                    )
                };
                let q_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(qr.clone()))
                        .sync_on(&stream)
                        .expect("H2D attn q"),
                );
                let k_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(kr.clone()))
                        .sync_on(&stream)
                        .expect("H2D attn k"),
                );
                let v_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(vr.clone()))
                        .sync_on(&stream)
                        .expect("H2D attn v"),
                );
                let out_dev = Arc::new(
                    api::zeros::<f32>(&[t * d])
                        .sync_on(&stream)
                        .expect("alloc attn out"),
                );

                rung4
                    .attention_forward_bitexact_into(&out_dev, &q_dev, &k_dev, &v_dev, t, d)
                    .expect("attn 1");
                let g1 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H attn 1");
                rung4
                    .attention_forward_bitexact_into(&out_dev, &q_dev, &k_dev, &v_dev, t, d)
                    .expect("attn 2");
                let g2 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H attn 2");

                // the companion (the production op sequence, bitexact exp)
                let mut cpu_out = vec![0.0f32; t * d];
                let mut cpu_probs = vec![0.0f32; t * t];
                attention_head_forward_bitexact(t, d, &qr, &kr, &vr, &mut cpu_out, &mut cpu_probs);

                let (mm, maxd) = bit_compare(&g1, &cpu_out);
                let (det, _) = bit_compare(&g1, &g2);
                let ok = mm == 0 && det == 0;
                println!(
                    "A1+A2 attention-bitexact t={t} d={d} draw={draw}: bit_mismatches_vs_companion={mm} (max|d|={maxd:.1e}) det={det} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    a_ok = false;
                    failures.push(format!("A1/A2 attention t={t} d={d} draw={draw}"));
                }
                a_outs.push(g1);

                // A4 (recorded, not gated): the companion-vs-production
                // seam at this shape — the exp construction's cost
                if draw == "realistic" {
                    let mut prod_out = vec![0.0f32; t * d];
                    attention_head_forward(t, d, &qr, &kr, &vr, &mut prod_out);
                    let mut max_rel = 0.0f64;
                    let mut sum_abs = 0.0f64;
                    for i in 0..t * d {
                        let delta = (cpu_out[i] - prod_out[i]).abs() as f64;
                        sum_abs += delta;
                        let rel = delta / prod_out[i].abs().max(1e-9) as f64;
                        if rel > max_rel {
                            max_rel = rel;
                        }
                    }
                    println!(
                        "A4 attention seam vs production t={t} d={d}: mean|d|={:.3e} max_rel={:.3e} (the bitexact-exp construction's recorded cost)",
                        sum_abs / (t * d) as f64,
                        max_rel
                    );
                }
            }
        }

        // A3: fault injection — one perturbed k element must trip
        {
            let (t, d) = (4usize, 32usize);
            let mut rng = SplitMix64::new(0xA17_u64);
            let qr: Vec<f32> = (0..t * d).map(|_| rng.uniform(-2.0, 4.0)).collect();
            let kr: Vec<f32> = (0..t * d).map(|_| rng.uniform(-2.0, 4.0)).collect();
            let vr: Vec<f32> = (0..t * d).map(|_| rng.uniform(-2.0, 4.0)).collect();
            let mut cpu_out = vec![0.0f32; t * d];
            let mut cpu_probs = vec![0.0f32; t * t];
            attention_head_forward_bitexact(t, d, &qr, &kr, &vr, &mut cpu_out, &mut cpu_probs);
            let mut kr_bad = kr.clone();
            kr_bad[d + 3] += 1.0;
            let q_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(qr))
                    .sync_on(&stream)
                    .expect("H2D fx q"),
            );
            let k_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(kr_bad))
                    .sync_on(&stream)
                    .expect("H2D fx k"),
            );
            let v_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(vr))
                    .sync_on(&stream)
                    .expect("H2D fx v"),
            );
            let out_dev = Arc::new(
                api::zeros::<f32>(&[t * d])
                    .sync_on(&stream)
                    .expect("alloc fx"),
            );
            rung4
                .attention_forward_bitexact_into(&out_dev, &q_dev, &k_dev, &v_dev, t, d)
                .expect("attn fx");
            let gpu = out_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H fx");
            let (mm, _) = bit_compare(&gpu, &cpu_out);
            let trip = mm != 0;
            println!(
                "A3 attention fault injection: {}",
                if trip {
                    "TRIPPED (PASS)"
                } else {
                    "NO TRIP (FAIL)"
                }
            );
            if !trip {
                a_ok = false;
                failures.push("A3 attention fault injection".into());
            }
            a_outs.push(gpu);
        }

        println!(
            "A attention verdict: {}",
            if a_ok { "PASS" } else { "FAIL" }
        );
        if !a_ok {
            failures.push("A attention class".into());
        }
        let g12 = hash_outs(&a_outs);
        println!("G12 attention gpu-output fingerprint: 0x{g12:016x}");
    }

    // ---- rung 4 class 3: the bitexact softmax-CE — CE1..CE5 ----------
    // BOTH transcendentals swapped (exp = the shared polynomial, ln =
    // the Newton-log on it), gated vs the COMPANION at ZERO delta; the
    // CE4 arm records the seam vs the production loss (libm exp/ln).
    {
        use dashi_kernels::cutile_rung4::{
            softmax_ce_backward_bitexact, softmax_ce_forward_bitexact, softmax_ce_stats_companion,
            CutileRung4,
        };
        use dashi_kernels::loss::{softmax_ce_backward, softmax_ce_forward};

        let rung4 = CutileRung4::from_stream(stream.clone());
        let mut ce_outs: Vec<Vec<f32>> = Vec::new();
        let mut ce_stats_outs: Vec<Vec<f32>> = Vec::new();
        let mut ce_ok = true;
        let d_loss = 0.05f32;

        // shapes: the class vocab (98 = p 97 + 1), the mod-13 smoke
        // vocab (14), genericity (5)
        let ce_shapes: [(usize, usize); 3] = [(98, 64), (14, 16), (5, 8)];
        for &(v, rows) in &ce_shapes {
            for draw in ["realistic", "stress"] {
                let seed = 0xCECE_u64
                    ^ ((v as u64) << 16)
                    ^ ((rows as u64) << 4)
                    ^ draw.as_bytes().len() as u64;
                let mut rng = SplitMix64::new(seed);
                let (spread, span) = if draw == "realistic" {
                    (2.0f32, 4.0f32)
                } else {
                    (40.0f32, 80.0f32)
                };
                let logits: Vec<f32> = (0..rows * v)
                    .map(|_| rng.uniform(-spread, span))
                    .collect::<Vec<f32>>();
                let targets: Vec<usize> = (0..rows)
                    .map(|_| (rng.next_u64() % v as u64) as usize)
                    .collect();
                let target_logits: Vec<f32> =
                    (0..rows).map(|r| logits[r * v + targets[r]]).collect();
                let delta: Vec<f32> = (0..rows * v)
                    .map(|idx| {
                        let (r, c) = (idx / v, idx % v);
                        if c == targets[r] {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();

                let l_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(logits.clone()))
                        .sync_on(&stream)
                        .expect("H2D ce logits"),
                );
                let tl_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(target_logits.clone()))
                        .sync_on(&stream)
                        .expect("H2D ce tl"),
                );
                let d_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(delta.clone()))
                        .sync_on(&stream)
                        .expect("H2D ce delta"),
                );
                let loss_dev = Arc::new(
                    api::zeros::<f32>(&[rows])
                        .sync_on(&stream)
                        .expect("alloc ce loss"),
                );
                let dl_dev = Arc::new(
                    api::zeros::<f32>(&[rows * v])
                        .sync_on(&stream)
                        .expect("alloc ce dl"),
                );
                let stats_dev = Arc::new(
                    api::zeros::<f32>(&[2 * rows])
                        .sync_on(&stream)
                        .expect("alloc ce stats"),
                );

                rung4
                    .softmax_ce_forward_bitexact_into(&loss_dev, &l_dev, &tl_dev, rows, v)
                    .expect("ce fwd 1");
                let gl1 = loss_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ce 1");
                rung4
                    .softmax_ce_backward_bitexact_into(
                        &dl_dev, &l_dev, &d_dev, &stats_dev, d_loss, rows, v,
                    )
                    .expect("ce bwd 1");
                let gd1 = dl_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ce d1");
                let gs1 = stats_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ce s1");
                rung4
                    .softmax_ce_forward_bitexact_into(&loss_dev, &l_dev, &tl_dev, rows, v)
                    .expect("ce fwd 2");
                let gl2 = loss_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ce 2");
                rung4
                    .softmax_ce_backward_bitexact_into(
                        &dl_dev, &l_dev, &d_dev, &stats_dev, d_loss, rows, v,
                    )
                    .expect("ce bwd 2");
                let gd2 = dl_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ce d2");
                let gs2 = stats_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ce s2");

                // the companion, per row (the production call form)
                let mut cpu_loss = vec![0.0f32; rows];
                let mut cpu_d = vec![0.0f32; rows * v];
                let mut cpu_stats = vec![0.0f32; 2 * rows];
                for r in 0..rows {
                    let (m, s) = softmax_ce_stats_companion(&logits[r * v..(r + 1) * v]);
                    cpu_stats[r] = m;
                    cpu_stats[rows + r] = s;
                    softmax_ce_forward_bitexact(
                        &logits[r * v..(r + 1) * v],
                        targets[r],
                        &mut cpu_loss[r],
                    );
                    softmax_ce_backward_bitexact(
                        &logits[r * v..(r + 1) * v],
                        targets[r],
                        d_loss,
                        &mut cpu_d[r * v..(r + 1) * v],
                    );
                }

                let (lmm, lmax) = bit_compare(&gl1, &cpu_loss);
                let (dmm, dmax) = bit_compare(&gd1, &cpu_d);
                let (ldet, _) = bit_compare(&gl1, &gl2);
                let (ddet, _) = bit_compare(&gd1, &gd2);
                // CE2b (dashi #4, the CE-bwd form round): the stats
                // stash DIRECTLY vs the companion's own chains (the
                // apply kernel reads it, but the stash is a new
                // producer surface — gate it at zero delta itself) +
                // stats determinism
                let (smm, smax) = bit_compare(&gs1, &cpu_stats);
                let (sdet, _) = bit_compare(&gs1, &gs2);
                let ok = lmm == 0 && dmm == 0 && ldet == 0 && ddet == 0 && smm == 0 && sdet == 0;
                println!(
                    "CE1+CE2 softmax-ce v={v} rows={rows} draw={draw}: loss mismatches={lmm} (max|d|={lmax:.1e}) d_logits mismatches={dmm} (max|d|={dmax:.1e}) stats mismatches={smm} (max|d|={smax:.1e}) det={ldet}/{ddet}/{sdet} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    ce_ok = false;
                    failures.push(format!("CE1/CE2 softmax-ce v={v} rows={rows} draw={draw}"));
                }
                ce_outs.push(gl1);
                ce_outs.push(gd1);
                ce_stats_outs.push(gs1);

                // CE4 (recorded, not gated): the companion-vs-production seam
                if draw == "realistic" {
                    let mut sum_dl = 0.0f64;
                    let mut max_dl = 0.0f64;
                    let mut sum_dd = 0.0f64;
                    let mut max_dd = 0.0f64;
                    for r in 0..rows {
                        let mut prod_loss = 0.0f32;
                        softmax_ce_forward(
                            &logits[r * v..(r + 1) * v],
                            targets[r] as u32,
                            &mut prod_loss,
                        );
                        sum_dl += (cpu_loss[r] - prod_loss).abs() as f64;
                        max_dl = max_dl.max((cpu_loss[r] - prod_loss).abs() as f64);
                        let mut prod_d = vec![0.0f32; v];
                        softmax_ce_backward(
                            &logits[r * v..(r + 1) * v],
                            targets[r] as u32,
                            d_loss,
                            &mut prod_d,
                        );
                        for c in 0..v {
                            sum_dd += (cpu_d[r * v + c] - prod_d[c]).abs() as f64;
                            max_dd = max_dd.max((cpu_d[r * v + c] - prod_d[c]).abs() as f64);
                        }
                    }
                    println!(
                        "CE4 softmax-ce seam vs production v={v}: loss mean|d|={:.3e} max|d|={:.3e}; d_logits mean|d|={:.3e} max|d|={:.3e} (the exp+ln constructions' recorded cost)",
                        sum_dl / rows as f64,
                        max_dl,
                        sum_dd / (rows * v) as f64,
                        max_dd
                    );
                }
            }
        }

        // CE3: fault injection — one perturbed logit must trip
        {
            let (v, rows) = (14usize, 8usize);
            let mut rng = SplitMix64::new(0xCEFA_u64);
            let logits: Vec<f32> = (0..rows * v).map(|_| rng.uniform(-2.0, 4.0)).collect();
            let targets: Vec<usize> = (0..rows)
                .map(|_| (rng.next_u64() % v as u64) as usize)
                .collect();
            let target_logits: Vec<f32> = (0..rows).map(|r| logits[r * v + targets[r]]).collect();
            let mut cpu_loss = vec![0.0f32; rows];
            for r in 0..rows {
                softmax_ce_forward_bitexact(
                    &logits[r * v..(r + 1) * v],
                    targets[r],
                    &mut cpu_loss[r],
                );
            }
            let mut bad = logits.clone();
            bad[v + 2] += 3.0;
            let l_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(bad))
                    .sync_on(&stream)
                    .expect("H2D ce fx"),
            );
            let tl_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(target_logits))
                    .sync_on(&stream)
                    .expect("H2D ce fx tl"),
            );
            let loss_dev = Arc::new(
                api::zeros::<f32>(&[rows])
                    .sync_on(&stream)
                    .expect("alloc fx"),
            );
            rung4
                .softmax_ce_forward_bitexact_into(&loss_dev, &l_dev, &tl_dev, rows, v)
                .expect("ce fx");
            let gpu = loss_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H fx");
            let (mm, _) = bit_compare(&gpu, &cpu_loss);
            let trip = mm != 0;
            println!(
                "CE3 softmax-ce fault injection: {}",
                if trip {
                    "TRIPPED (PASS)"
                } else {
                    "NO TRIP (FAIL)"
                }
            );
            if !trip {
                ce_ok = false;
                failures.push("CE3 softmax-ce fault injection".into());
            }
            ce_outs.push(gpu);
        }

        // CE5: FD — f64 central differences of J = d_loss·loss wrt
        // l_i validate the backward formula; the companion's f32
        // d_logits sit in the f32 band (the constructions' seam
        // absorbed) — the loss proptest's two-tier structure.
        for &(v, rows) in &[(5usize, 3usize)] {
            let mut rng = SplitMix64::new(0xFDCE_u64 ^ v as u64);
            let draw64 = |rng: &mut SplitMix64| rng.uniform(-2.0, 6.0) as f64;
            let logits: Vec<f64> = (0..rows * v).map(|_| draw64(&mut rng)).collect();
            let targets: Vec<usize> = (0..rows)
                .map(|_| (rng.next_u64() % v as u64) as usize)
                .collect();
            let d_loss64 = 1.0f64;
            let j_fn = |l: &[f64], t: usize| -> f64 {
                let m = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = l.iter().map(|&x| (x - m).exp()).sum();
                d_loss64 * ((m - l[t]) + s.ln())
            };
            let h = 1e-6f64;
            let mut band_ok = true;
            let l32: Vec<f32> = logits.iter().map(|&x| x as f32).collect();
            for r in 0..rows {
                let mut d32 = vec![0.0f32; v];
                softmax_ce_backward_bitexact(
                    &l32[r * v..(r + 1) * v],
                    targets[r],
                    d_loss64 as f32,
                    &mut d32,
                );
                for i in 0..v {
                    let mut lp = logits.clone();
                    let mut lm = logits.clone();
                    lp[r * v + i] += h;
                    lm[r * v + i] -= h;
                    let fd = (j_fn(&lp[r * v..(r + 1) * v], targets[r])
                        - j_fn(&lm[r * v..(r + 1) * v], targets[r]))
                        / (2.0 * h);
                    if (fd - d32[i] as f64).abs() > 1e-3 * (1.0 + fd.abs()) {
                        band_ok = false;
                    }
                }
                ce_outs.push(d32.clone());
            }
            // the bit re-pin: the companion vs the GPU kernel on the
            // same draws
            let delta: Vec<f32> = (0..rows * v)
                .map(|idx| {
                    let (r, c) = (idx / v, idx % v);
                    if c == targets[r] {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let l_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(l32.clone()))
                    .sync_on(&stream)
                    .expect("H2D fd l"),
            );
            let d_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(delta))
                    .sync_on(&stream)
                    .expect("H2D fd d"),
            );
            let dl_dev = Arc::new(
                api::zeros::<f32>(&[rows * v])
                    .sync_on(&stream)
                    .expect("alloc fd"),
            );
            let fd_stats_dev = Arc::new(
                api::zeros::<f32>(&[2 * rows])
                    .sync_on(&stream)
                    .expect("alloc fd stats"),
            );
            rung4
                .softmax_ce_backward_bitexact_into(
                    &dl_dev,
                    &l_dev,
                    &d_dev,
                    &fd_stats_dev,
                    d_loss64 as f32,
                    rows,
                    v,
                )
                .expect("ce fd");
            let gpu = dl_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H fd");
            let mut cpu_d = vec![0.0f32; rows * v];
            for r in 0..rows {
                softmax_ce_backward_bitexact(
                    &l32[r * v..(r + 1) * v],
                    targets[r],
                    d_loss64 as f32,
                    &mut cpu_d[r * v..(r + 1) * v],
                );
            }
            let (mm, _) = bit_compare(&gpu, &cpu_d);
            let ok = band_ok && mm == 0;
            println!(
                "CE5 softmax-ce-fd v={v} rows={rows}: f32_band={} bit_vs_companion={mm} {}",
                if band_ok { "PASS" } else { "FAIL" },
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                ce_ok = false;
                failures.push(format!("CE5 softmax-ce-fd v={v} rows={rows}"));
            }
        }

        println!(
            "CE softmax-ce verdict: {}",
            if ce_ok { "PASS" } else { "FAIL" }
        );
        if !ce_ok {
            failures.push("CE softmax-ce class".into());
        }
        let g13 = hash_outs(&ce_outs);
        println!("G13 softmax-ce gpu-output fingerprint: 0x{g13:016x}");
        // G18 (dashi #4, the CE-bwd form round): the NEW stats-producer
        // surface's own fingerprint — the m/s stash the apply kernel
        // reads; declared at the round's landing, never silent
        let g18 = hash_outs(&ce_stats_outs);
        println!("G18 softmax-ce-stats gpu-output fingerprint: 0x{g18:016x}");
    }

    // ---- wiring class 2: the BATCHED multi-head attention — AB1..AB5 -
    // The full `[seqs·seq][H][hd]` causal block-diagonal batch through the
    // GPU kernel vs the multi-head COMPANION (the production strided-core
    // structure with bitexact_exp) at ZERO delta — the wiring's
    // bit-identity gate; plus the companion BACKWARD's FD gate (the f64
    // true function, the production proptest's two-tier band) and the
    // multi-head wrapper bits test.
    {
        use dashi_kernels::cutile_rung4::{
            attention_backward_bitexact, attention_forward_bitexact, CutileRung4,
        };

        let rung4 = CutileRung4::from_stream(stream.clone());
        let mut ab_outs: Vec<Vec<f32>> = Vec::new();
        let mut ab_ok = true;

        // shapes: (seqs, heads, hd) with seq=4 — the arm shape
        // (16·4 tokens, H=4, hd=32), the single-sequence degenerate, and
        // a genericity arm
        let ab_shapes: [(usize, usize, usize); 3] = [(16, 4, 32), (1, 4, 32), (4, 2, 8)];
        for &(seqs, heads, hd) in &ab_shapes {
            let seq = 4usize;
            let tokens = seqs * seq;
            let d_all = heads * hd;
            for draw in ["realistic", "stress"] {
                let seed = 0xAB_u64
                    ^ ((seqs as u64) << 24)
                    ^ ((heads as u64) << 12)
                    ^ ((hd as u64) << 4)
                    ^ draw.as_bytes().len() as u64;
                let mut rng = SplitMix64::new(seed);
                let (lo, hi) = if draw == "realistic" {
                    (-2.0, 4.0)
                } else {
                    (-40.0, 80.0)
                };
                let qr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                let kr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                let vr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                let mk_dev = |v: &Vec<f32>| {
                    Arc::new(
                        api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                            .sync_on(&stream)
                            .expect("H2D ab"),
                    )
                };
                let q_dev = mk_dev(&qr);
                let k_dev = mk_dev(&kr);
                let v_dev = mk_dev(&vr);
                let out_dev = Arc::new(
                    api::zeros::<f32>(&[tokens * d_all])
                        .sync_on(&stream)
                        .expect("alloc ab"),
                );

                rung4
                    .attention_forward_batched_into(
                        &out_dev, &q_dev, &k_dev, &v_dev, seqs, seq, heads, hd, d_all,
                    )
                    .expect("ab 1");
                let g1 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ab 1");
                rung4
                    .attention_forward_batched_into(
                        &out_dev, &q_dev, &k_dev, &v_dev, seqs, seq, heads, hd, d_all,
                    )
                    .expect("ab 2");
                let g2 = out_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H ab 2");

                // the block-diagonal reference: the companion per
                // sequence (the production model's own form)
                let mut cpu_out = vec![0.0f32; tokens * d_all];
                for s in 0..seqs {
                    let r = s * seq * d_all;
                    attention_forward_bitexact(
                        seq,
                        heads,
                        hd,
                        &qr[r..r + seq * d_all],
                        &kr[r..r + seq * d_all],
                        &vr[r..r + seq * d_all],
                        &mut cpu_out[r..r + seq * d_all],
                    );
                }

                let (mm, maxd) = bit_compare(&g1, &cpu_out);
                let (det, _) = bit_compare(&g1, &g2);
                let ok = mm == 0 && det == 0;
                println!(
                    "AB1+AB2 attention-batched seqs={seqs} h={heads} hd={hd} draw={draw}: bit_mismatches_vs_companion={mm} (max|d|={maxd:.1e}) det={det} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    ab_ok = false;
                    failures.push(format!(
                        "AB1/AB2 attention-batched seqs={seqs} h={heads} hd={hd} draw={draw}"
                    ));
                }
                ab_outs.push(g1);
            }
        }

        // AB3: fault injection — one perturbed k element must trip
        {
            let (seqs, heads, hd, seq) = (4usize, 4usize, 32usize, 4usize);
            let tokens = seqs * seq;
            let d_all = heads * hd;
            let mut rng = SplitMix64::new(0xAB3_u64);
            let qr: Vec<f32> = (0..tokens * d_all)
                .map(|_| rng.uniform(-2.0, 4.0))
                .collect();
            let mut kr: Vec<f32> = (0..tokens * d_all)
                .map(|_| rng.uniform(-2.0, 4.0))
                .collect();
            let vr: Vec<f32> = (0..tokens * d_all)
                .map(|_| rng.uniform(-2.0, 4.0))
                .collect();
            let mut cpu_out = vec![0.0f32; tokens * d_all];
            for s in 0..seqs {
                let r = s * seq * d_all;
                attention_forward_bitexact(
                    seq,
                    heads,
                    hd,
                    &qr[r..r + seq * d_all],
                    &kr[r..r + seq * d_all],
                    &vr[r..r + seq * d_all],
                    &mut cpu_out[r..r + seq * d_all],
                );
            }
            kr[d_all + 3] += 1.0;
            let mk_dev = |v: &Vec<f32>| {
                Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                        .sync_on(&stream)
                        .expect("H2D ab3"),
                )
            };
            let out_dev = Arc::new(
                api::zeros::<f32>(&[tokens * d_all])
                    .sync_on(&stream)
                    .expect("alloc ab3"),
            );
            rung4
                .attention_forward_batched_into(
                    &out_dev,
                    &mk_dev(&qr),
                    &mk_dev(&kr),
                    &mk_dev(&vr),
                    seqs,
                    seq,
                    heads,
                    hd,
                    d_all,
                )
                .expect("ab3");
            let gpu = out_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H ab3");
            let (mm, _) = bit_compare(&gpu, &cpu_out);
            let trip = mm != 0;
            println!(
                "AB3 attention-batched fault injection: {}",
                if trip {
                    "TRIPPED (PASS)"
                } else {
                    "NO TRIP (FAIL)"
                }
            );
            if !trip {
                ab_ok = false;
                failures.push("AB3 attention-batched fault injection".into());
            }
            ab_outs.push(gpu);
        }

        // AB4: FD — the companion BACKWARD vs f64 central differences of
        // the TRUE single-head function (J = ⟨out, R⟩), the production
        // proptest's two-tier structure: f64 analytic == f64 FD at 1e-6
        // (formula), the f32 companion inside 1e-3 bands (implementation)
        {
            let (t, d) = (4usize, 32usize);
            let mut rng = SplitMix64::new(0xAB4_u64);
            let draw = |rng: &mut SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let q: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let k: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let v: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..t * d).map(|_| draw(&mut rng)).collect();

            let f64_fwd = |q: &[f64], k: &[f64], v: &[f64], out: &mut [f64]| {
                let scale = 1.0f64 / (d as f64).sqrt();
                for i in 0..t {
                    let mut probs = vec![0.0f64; t];
                    for j in 0..=i {
                        let mut acc = 0.0f64;
                        for e in 0..d {
                            acc += q[i * d + e] * k[j * d + e];
                        }
                        probs[j] = acc * scale;
                    }
                    let m = probs[..=i]
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let mut denom = 0.0f64;
                    for j in 0..=i {
                        probs[j] = (probs[j] - m).exp();
                        denom += probs[j];
                    }
                    for j in 0..=i {
                        probs[j] /= denom;
                    }
                    for e in 0..d {
                        out[i * d + e] = 0.0;
                    }
                    for j in 0..=i {
                        for e in 0..d {
                            out[i * d + e] += probs[j] * v[j * d + e];
                        }
                    }
                }
            };
            let j_fn = |q: &[f64], k: &[f64], v: &[f64]| -> f64 {
                let mut out = vec![0.0f64; t * d];
                f64_fwd(q, k, v, &mut out);
                out.iter().zip(&r).map(|(x, y)| x * y).sum()
            };
            // the f64 analytic backward (the production proptest's form)
            let f64_bwd = |q: &[f64],
                           k: &[f64],
                           v: &[f64],
                           dq: &mut [f64],
                           dk: &mut [f64],
                           dv: &mut [f64]| {
                let scale = 1.0f64 / (d as f64).sqrt();
                let mut probs = vec![0.0f64; t];
                let mut dp = vec![0.0f64; t];
                let mut ds = vec![0.0f64; t];
                for x in dq.iter_mut() {
                    *x = 0.0;
                }
                for x in dk.iter_mut() {
                    *x = 0.0;
                }
                for x in dv.iter_mut() {
                    *x = 0.0;
                }
                for i in 0..t {
                    for j in 0..=i {
                        let mut acc = 0.0f64;
                        for e in 0..d {
                            acc += q[i * d + e] * k[j * d + e];
                        }
                        probs[j] = acc * scale;
                    }
                    let m = probs[..=i]
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let mut denom = 0.0f64;
                    for j in 0..=i {
                        probs[j] = (probs[j] - m).exp();
                        denom += probs[j];
                    }
                    for j in 0..=i {
                        probs[j] /= denom;
                    }
                    let mut rowdot = 0.0f64;
                    for j in 0..=i {
                        let mut acc = 0.0f64;
                        for e in 0..d {
                            acc += r[i * d + e] * v[j * d + e];
                        }
                        dp[j] = acc;
                        rowdot += probs[j] * acc;
                    }
                    for j in 0..=i {
                        ds[j] = probs[j] * (dp[j] - rowdot);
                    }
                    for e in 0..d {
                        let mut acc = 0.0f64;
                        for j in 0..=i {
                            acc += ds[j] * k[j * d + e];
                        }
                        dq[i * d + e] = scale * acc;
                    }
                    for j in 0..=i {
                        for e in 0..d {
                            dv[j * d + e] += probs[j] * r[i * d + e];
                            dk[j * d + e] += ds[j] * q[i * d + e];
                        }
                    }
                }
                for x in dk.iter_mut() {
                    *x *= scale;
                }
            };
            let mut dq64 = vec![0.0f64; t * d];
            let mut dk64 = vec![0.0f64; t * d];
            let mut dv64 = vec![0.0f64; t * d];
            f64_bwd(&q, &k, &v, &mut dq64, &mut dk64, &mut dv64);

            let h = 1e-6f64;
            let mut fd_ok = true;
            let fd_for = |which: usize, idx: usize| -> f64 {
                let mut qq = q.clone();
                let mut kk = k.clone();
                let mut vv = v.clone();
                {
                    let target = match which {
                        0 => &mut qq,
                        1 => &mut kk,
                        _ => &mut vv,
                    };
                    target[idx] += h;
                }
                let jp = j_fn(&qq, &kk, &vv);
                {
                    let target = match which {
                        0 => &mut qq,
                        1 => &mut kk,
                        _ => &mut vv,
                    };
                    target[idx] -= 2.0 * h;
                }
                let jm = j_fn(&qq, &kk, &vv);
                (jp - jm) / (2.0 * h)
            };
            for idx in 0..(t * d).min(16) {
                for (which, ref64) in [(0usize, &dq64), (1usize, &dk64), (2usize, &dv64)] {
                    let fd = fd_for(which, idx);
                    if (fd - ref64[idx]).abs() > 1e-6 * (1.0 + ref64[idx].abs()) {
                        fd_ok = false;
                    }
                }
            }

            // the f32 companion inside the 1e-3 band
            let q32: Vec<f32> = q.iter().map(|x| *x as f32).collect();
            let k32: Vec<f32> = k.iter().map(|x| *x as f32).collect();
            let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();
            let r32: Vec<f32> = r.iter().map(|x| *x as f32).collect();
            let mut out32 = vec![0.0f32; t * d];
            attention_forward_bitexact(t, 1, d, &q32, &k32, &v32, &mut out32);
            let mut dq32 = vec![0.0f32; t * d];
            let mut dk32 = vec![0.0f32; t * d];
            let mut dv32 = vec![0.0f32; t * d];
            attention_backward_bitexact(
                t, 1, d, &q32, &k32, &v32, &r32, &mut dq32, &mut dk32, &mut dv32,
            );
            let mut band_ok = true;
            let mut out64 = vec![0.0f64; t * d];
            f64_fwd(&q, &k, &v, &mut out64);
            for i in 0..t * d {
                if (out32[i] as f64 - out64[i]).abs() > 1e-3 * (1.0 + out64[i].abs()) {
                    band_ok = false;
                }
                if (dq32[i] as f64 - dq64[i]).abs() > 1e-3 * (1.0 + dq64[i].abs()) {
                    band_ok = false;
                }
                if (dk32[i] as f64 - dk64[i]).abs() > 1e-3 * (1.0 + dk64[i].abs()) {
                    band_ok = false;
                }
                if (dv32[i] as f64 - dv64[i]).abs() > 1e-3 * (1.0 + dv64[i].abs()) {
                    band_ok = false;
                }
            }
            let ok = fd_ok && band_ok;
            println!(
                "AB4 attention-companion fd t={t} d={d}: fd_formula={} f32_band={} {}",
                if fd_ok { "PASS" } else { "FAIL" },
                if band_ok { "PASS" } else { "FAIL" },
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                ab_ok = false;
                failures.push(format!("AB4 attention-companion fd t={t} d={d}"));
            }
            ab_outs.push(dq32);
            ab_outs.push(dk32);
            ab_outs.push(dv32);
        }

        // AB5: the multi-head wrapper must be BIT-identical to the
        // per-head form on gathered slices (the production wrapper's own
        // gated property, mirrored)
        {
            let (t, heads, hd) = (4usize, 3usize, 8usize);
            let mut rng = SplitMix64::new(0xAB5_u64);
            let total = t * heads * hd;
            let draw = |rng: &mut SplitMix64| rng.uniform(-2.0, 4.0);
            let q: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();
            let k: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();
            let v: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();
            let d_out: Vec<f32> = (0..total).map(|_| draw(&mut rng)).collect();

            let mut out = vec![0.0f32; total];
            attention_forward_bitexact(t, heads, hd, &q, &k, &v, &mut out);
            let mut dq = vec![0.0f32; total];
            let mut dk = vec![0.0f32; total];
            let mut dv = vec![0.0f32; total];
            attention_backward_bitexact(
                t, heads, hd, &q, &k, &v, &d_out, &mut dq, &mut dk, &mut dv,
            );

            let gather = |buf: &[f32], h: usize| -> Vec<f32> {
                (0..t)
                    .flat_map(|i| {
                        let base = i * heads * hd + h * hd;
                        buf[base..base + hd].to_vec()
                    })
                    .collect()
            };
            let mut ok = true;
            for h in 0..heads {
                let (qh, kh, vh, dh) = (
                    gather(&q, h),
                    gather(&k, h),
                    gather(&v, h),
                    gather(&d_out, h),
                );
                let mut outh = vec![0.0f32; t * hd];
                attention_forward_bitexact(t, 1, hd, &qh, &kh, &vh, &mut outh);
                if outh != gather(&out, h) {
                    ok = false;
                }
                let mut dqh = vec![0.0f32; t * hd];
                let mut dkh = vec![0.0f32; t * hd];
                let mut dvh = vec![0.0f32; t * hd];
                attention_backward_bitexact(
                    t, 1, hd, &qh, &kh, &vh, &dh, &mut dqh, &mut dkh, &mut dvh,
                );
                if dqh != gather(&dq, h) || dkh != gather(&dk, h) || dvh != gather(&dv, h) {
                    ok = false;
                }
            }
            println!(
                "AB5 attention wrapper-vs-per-head bits: {}",
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                ab_ok = false;
                failures.push("AB5 attention wrapper bits".into());
            }
            ab_outs.push(out);
        }

        println!(
            "AB attention-batched verdict: {}",
            if ab_ok { "PASS" } else { "FAIL" }
        );
        if !ab_ok {
            failures.push("AB attention-batched class".into());
        }
        let g14 = hash_outs(&ab_outs);
        println!("G14 attention-batched gpu-output fingerprint: 0x{g14:016x}");

        // ---- AB6 (dashi #4 spike B): the batched attention BACKWARD ----
        // The GPU dq/dkv kernel pair vs the per-sequence COMPANION
        // (`attention_backward_bitexact` — the offload's own CPU form,
        // FD-gated by AB4 above) at ZERO delta — the feasibility gate's
        // bit-identity question. The companion's FD gate transfers: the
        // kernel is gated bit-identical to the companion, which AB4
        // already pins to the true f64 adjoint. Plus launch determinism,
        // fault injection, and the G17 fingerprint (the new surface's
        // recorded identity).
        {
            let mut ab6_outs: Vec<Vec<f32>> = Vec::new();
            let mut ab6_stats_outs: Vec<Vec<f32>> = Vec::new();
            let mut ab6_ok = true;

            // the AB shapes (arm/degenerate/genericity) x 2 draws
            for &(seqs, heads, hd) in &ab_shapes {
                let seq = 4usize;
                let tokens = seqs * seq;
                let d_all = heads * hd;
                for draw in ["realistic", "stress"] {
                    let seed = 0xB6_u64
                        ^ ((seqs as u64) << 24)
                        ^ ((heads as u64) << 12)
                        ^ ((hd as u64) << 4)
                        ^ draw.as_bytes().len() as u64;
                    let mut rng = SplitMix64::new(seed);
                    let (lo, hi) = if draw == "realistic" {
                        (-2.0, 4.0)
                    } else {
                        (-40.0, 80.0)
                    };
                    let qr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                    let kr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                    let vr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                    let dr: Vec<f32> = (0..tokens * d_all).map(|_| rng.uniform(lo, hi)).collect();
                    let mk_dev = |v: &Vec<f32>| {
                        Arc::new(
                            api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                                .sync_on(&stream)
                                .expect("H2D ab6"),
                        )
                    };
                    let q_dev = mk_dev(&qr);
                    let k_dev = mk_dev(&kr);
                    let v_dev = mk_dev(&vr);
                    let d_dev = mk_dev(&dr);
                    let mk_out = || {
                        Arc::new(
                            api::zeros::<f32>(&[tokens * d_all])
                                .sync_on(&stream)
                                .expect("alloc ab6"),
                        )
                    };
                    let dq_dev = mk_out();
                    let dk_dev = mk_out();
                    let dv_dev = mk_out();
                    // the stats stash (dashi #4, the [W]-lane grammar
                    // round): [3·tokens·heads], read back for the G19
                    // fingerprint — the new producer surface, declared
                    let stats_dev = Arc::new(
                        api::zeros::<f32>(&[3 * tokens * heads])
                            .sync_on(&stream)
                            .expect("alloc ab6 stats"),
                    );

                    rung4
                        .attention_backward_batched_into(
                            &dq_dev, &dk_dev, &dv_dev, &q_dev, &k_dev, &v_dev, &d_dev, &stats_dev,
                            seqs, seq, heads, hd, d_all,
                        )
                        .expect("ab6 1");
                    let pull = |t: &Arc<Tensor<f32>>| {
                        t.clone().to_host_vec().sync_on(&stream).expect("D2H ab6")
                    };
                    let gq1 = pull(&dq_dev);
                    let gk1 = pull(&dk_dev);
                    let gv1 = pull(&dv_dev);
                    let gs1 = pull(&stats_dev);
                    rung4
                        .attention_backward_batched_into(
                            &dq_dev, &dk_dev, &dv_dev, &q_dev, &k_dev, &v_dev, &d_dev, &stats_dev,
                            seqs, seq, heads, hd, d_all,
                        )
                        .expect("ab6 2");
                    let gq2 = pull(&dq_dev);
                    let gk2 = pull(&dk_dev);
                    let gv2 = pull(&dv_dev);

                    // the block-diagonal reference: the companion per
                    // sequence (the offload's own CPU backward form)
                    let mut cq = vec![0.0f32; tokens * d_all];
                    let mut ck = vec![0.0f32; tokens * d_all];
                    let mut cv = vec![0.0f32; tokens * d_all];
                    for s in 0..seqs {
                        let r = s * seq * d_all;
                        attention_backward_bitexact(
                            seq,
                            heads,
                            hd,
                            &qr[r..r + seq * d_all],
                            &kr[r..r + seq * d_all],
                            &vr[r..r + seq * d_all],
                            &dr[r..r + seq * d_all],
                            &mut cq[r..r + seq * d_all],
                            &mut ck[r..r + seq * d_all],
                            &mut cv[r..r + seq * d_all],
                        );
                    }

                    let (mq, _) = bit_compare(&gq1, &cq);
                    let (mk_, _) = bit_compare(&gk1, &ck);
                    let (mv, _) = bit_compare(&gv1, &cv);
                    let (dq_det, _) = bit_compare(&gq1, &gq2);
                    let (dk_det, _) = bit_compare(&gk1, &gk2);
                    let (dv_det, _) = bit_compare(&gv1, &gv2);
                    let ok =
                        mq == 0 && mk_ == 0 && mv == 0 && dq_det == 0 && dk_det == 0 && dv_det == 0;
                    println!(
                        "AB6a+6b attention-bwd-batched seqs={seqs} h={heads} hd={hd} draw={draw}: bit_mismatches_vs_companion dq={mq} dk={mk_} dv={mv} det={dq_det}/{dk_det}/{dv_det} {}",
                        if ok { "PASS" } else { "FAIL" }
                    );
                    if !ok {
                        ab6_ok = false;
                        failures.push(format!(
                            "AB6a/6b attention-bwd seqs={seqs} h={heads} hd={hd} draw={draw}"
                        ));
                    }
                    ab6_outs.push(gq1);
                    ab6_outs.push(gk1);
                    ab6_outs.push(gv1);
                    ab6_stats_outs.push(gs1);
                }
            }

            // AB6c: fault injection — one perturbed k element must trip
            {
                let (seqs, heads, hd, seq) = (4usize, 4usize, 32usize, 4usize);
                let tokens = seqs * seq;
                let d_all = heads * hd;
                let mut rng = SplitMix64::new(0xB6C_u64);
                let draw = |rng: &mut SplitMix64| rng.uniform(-2.0, 4.0);
                let qr: Vec<f32> = (0..tokens * d_all).map(|_| draw(&mut rng)).collect();
                let mut kr: Vec<f32> = (0..tokens * d_all).map(|_| draw(&mut rng)).collect();
                let vr: Vec<f32> = (0..tokens * d_all).map(|_| draw(&mut rng)).collect();
                let dr: Vec<f32> = (0..tokens * d_all).map(|_| draw(&mut rng)).collect();
                let mut cq = vec![0.0f32; tokens * d_all];
                let mut ck = vec![0.0f32; tokens * d_all];
                let mut cv = vec![0.0f32; tokens * d_all];
                for s in 0..seqs {
                    let r = s * seq * d_all;
                    attention_backward_bitexact(
                        seq,
                        heads,
                        hd,
                        &qr[r..r + seq * d_all],
                        &kr[r..r + seq * d_all],
                        &vr[r..r + seq * d_all],
                        &dr[r..r + seq * d_all],
                        &mut cq[r..r + seq * d_all],
                        &mut ck[r..r + seq * d_all],
                        &mut cv[r..r + seq * d_all],
                    );
                }
                kr[d_all + 3] += 1.0;
                let mk_dev = |v: &Vec<f32>| {
                    Arc::new(
                        api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                            .sync_on(&stream)
                            .expect("H2D ab6c"),
                    )
                };
                let mk_out = || {
                    Arc::new(
                        api::zeros::<f32>(&[tokens * d_all])
                            .sync_on(&stream)
                            .expect("alloc ab6c"),
                    )
                };
                let dq_dev = mk_out();
                let dk_dev = mk_out();
                let dv_dev = mk_out();
                let stats_dev = Arc::new(
                    api::zeros::<f32>(&[3 * tokens * heads])
                        .sync_on(&stream)
                        .expect("alloc ab6c stats"),
                );
                rung4
                    .attention_backward_batched_into(
                        &dq_dev,
                        &dk_dev,
                        &dv_dev,
                        &mk_dev(&qr),
                        &mk_dev(&kr),
                        &mk_dev(&vr),
                        &mk_dev(&dr),
                        &stats_dev,
                        seqs,
                        seq,
                        heads,
                        hd,
                        d_all,
                    )
                    .expect("ab6c");
                let pull = |t: &Arc<Tensor<f32>>| {
                    t.clone().to_host_vec().sync_on(&stream).expect("D2H ab6c")
                };
                let gq = pull(&dq_dev);
                let gk = pull(&dk_dev);
                let gv = pull(&dv_dev);
                let (mq, _) = bit_compare(&gq, &cq);
                let (mk_, _) = bit_compare(&gk, &ck);
                let (mv, _) = bit_compare(&gv, &cv);
                let trip = mq != 0 || mk_ != 0 || mv != 0;
                println!(
                    "AB6c attention-bwd-batched fault injection: {}",
                    if trip {
                        "TRIPPED (PASS)"
                    } else {
                        "NO TRIP (FAIL)"
                    }
                );
                if !trip {
                    ab6_ok = false;
                    failures.push("AB6c attention-bwd fault injection".into());
                }
                ab6_outs.push(gq);
                ab6_outs.push(gk);
                ab6_outs.push(gv);
            }

            println!(
                "AB6 attention-bwd-batched verdict: {}",
                if ab6_ok { "PASS" } else { "FAIL" }
            );
            if !ab6_ok {
                failures.push("AB6 attention-bwd-batched class".into());
            }
            let g17 = hash_outs(&ab6_outs);
            println!("G17 attention-bwd-batched gpu-output fingerprint: 0x{g17:016x}");
            // G19 (dashi #4, the [W]-lane grammar round): the stats
            // producer's own fingerprint — the m/denom/rowdot stash the
            // dq/dkv kernels read; declared at the round's landing,
            // never silent (the AB6 zero-delta arms are its
            // correctness gate — any stats divergence propagates into
            // dq/dk/dv and trips)
            let g19 = hash_outs(&ab6_stats_outs);
            println!("G19 attention-bwd-stats gpu-output fingerprint: 0x{g19:016x}");
        }
    }

    // ---- L1-L6: the lm_head linear family (dashi #4, the lm_head rung) --
    // The class determination's gates: the GENERIC-f32-products GEMM vs
    // the production CPU kernels (linear_forward/linear_backward — NO
    // companion: the identity-preserving class), the two-level (s, t)
    // accumulation grouping, the SEQ−1 t-bound (the position-(SEQ−1)
    // rows have no target — their d_logits are `d_loss·p`, NOT zero,
    // so the bound must be pinned, unlike the segmented STE), the FD
    // obligation, fault injection, and the W-sweep per form.
    {
        use dashi_kernels::cutile_rung4::CutileRung4;
        use dashi_kernels::linear::{linear_backward, linear_forward};

        let rung4 = CutileRung4::from_stream(stream.clone());
        let mut lm_ok = true;
        let mut lm_outs: Vec<Vec<f32>> = Vec::new();

        /// The lm_head d_w reference — the production harness's two-level
        /// accumulation over the batch: per sequence, the per-seq scratch
        /// built t-ascending from 0 over the VISITED positions (0..seq−1
        /// — the last position of each sequence has no target), then the
        /// whole per-seq buffer added s-ascending into the batch
        /// accumulator. The per-position contribution is linear_backward's
        /// own d_w half (d_w[i·k+l] = d_y[i]·x[l], single mul, no
        /// reduction).
        fn lm_dw_reference(
            m: usize,
            v: usize,
            k: usize,
            seq: usize,
            dy: &[f32],
            x: &[f32],
        ) -> Vec<f32> {
            assert!(m % seq == 0, "m {m} not a multiple of seq {seq}");
            let mut acc = vec![0.0f32; v * k];
            let mut g = vec![0.0f32; v * k];
            for s in 0..(m / seq) {
                for e in g.iter_mut() {
                    *e = 0.0;
                }
                for t in 0..(seq - 1) {
                    let ti = s * seq + t;
                    for i in 0..v {
                        let dyi = dy[ti * v + i];
                        for l in 0..k {
                            g[i * k + l] += dyi * x[ti * k + l];
                        }
                    }
                }
                for e in 0..v * k {
                    acc[e] += g[e];
                }
            }
            acc
        }

        // The arm set: (v, k, tokens, seq) — the recorded arm shape, the
        // smoke shape, and two genericity shapes (seq=3 pins the SEQ−1
        // bound at a second value; k=8/16 pin the W-divisibility).
        let lm_arms: [(usize, usize, usize, usize); 4] = [
            (98, 128, 256, 4), // the arm shape: v98 × d128, B64×SEQ4
            (98, 32, 64, 4),   // the smoke shape: d32 × B16
            (14, 8, 8, 2),     // genericity: k=8 (W=8), seq=2
            (5, 16, 6, 3),     // genericity: seq=3 — the bound at a second SEQ
        ];

        for &(v, k, m, seq) in &lm_arms {
            for draw in ["realistic", "stress"] {
                for &w_lane in &[8usize, 16, 32] {
                    if k % w_lane != 0 {
                        continue;
                    }
                    let seed = 0x1E40_0000u64
                        ^ ((v as u64) << 44)
                        ^ ((k as u64) << 30)
                        ^ ((m as u64) << 12)
                        ^ (seq as u64)
                        ^ (w_lane as u64)
                        ^ (draw.len() as u64);
                    let bound = if draw == "stress" { 100.0 } else { 3.0 };
                    let mut rng = SplitMix64::new(seed);
                    let w: Vec<f32> = (0..v * k)
                        .map(|_| rng.uniform(-0.5 * bound, 1.0 * bound))
                        .collect();
                    let x: Vec<f32> = (0..m * k)
                        .map(|_| rng.uniform(-bound, 2.0 * bound))
                        .collect();
                    let dy: Vec<f32> = (0..m * v)
                        .map(|_| rng.uniform(-0.5 * bound, 1.0 * bound))
                        .collect();

                    // L1: the forward — bit-exact vs the production
                    // per-token linear_forward loop (the extract×generic
                    // combination's pin: the rung's ONE new seam), plus
                    // launch determinism
                    let mut logits_cpu = vec![0.0f32; m * v];
                    for t in 0..m {
                        linear_forward(
                            v,
                            k,
                            &x[t * k..(t + 1) * k],
                            &w,
                            &mut logits_cpu[t * v..(t + 1) * v],
                        );
                    }
                    let x_dev = Arc::new(
                        api::copy_host_vec_to_device::<f32>(&Arc::new(x.clone()))
                            .sync_on(&stream)
                            .expect("H2D lm x"),
                    );
                    let w_dev = Arc::new(
                        api::copy_host_vec_to_device::<f32>(&Arc::new(w.clone()))
                            .sync_on(&stream)
                            .expect("H2D lm w"),
                    );
                    let logits_dev = Arc::new(
                        api::zeros::<f32>(&[m * v])
                            .sync_on(&stream)
                            .expect("alloc logits"),
                    );
                    rung4
                        .lm_head_forward_wide_into(&logits_dev, &x_dev, &w_dev, m, v, k, w_lane)
                        .expect("lm fwd 1");
                    let lg1 = logits_dev
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("D2H lm 1");
                    rung4
                        .lm_head_forward_wide_into(&logits_dev, &x_dev, &w_dev, m, v, k, w_lane)
                        .expect("lm fwd 2");
                    let lg2 = logits_dev
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("D2H lm 2");
                    let (mm, maxd) = bit_compare(&lg1, &logits_cpu);
                    let (mm2, _) = bit_compare(&lg2, &lg1);
                    let ok = mm == 0 && mm2 == 0;
                    println!(
                        "L1 lm fwd v={v} k={k} m={m} W={w_lane} draw={draw}: mismatches_vs_cpu={mm} mismatches_launch2={mm2} max_delta={maxd:.3e} {}",
                        if ok { "PASS" } else { "FAIL" }
                    );
                    if !ok {
                        lm_ok = false;
                        failures.push(format!(
                            "L1 lm fwd v={v} k={k} m={m} W={w_lane} draw={draw}"
                        ));
                    }
                    lm_outs.push(lg1);

                    // L2: the input adjoint — bit-exact vs the production
                    // per-row linear_backward's d_x half, ALL rows pinned
                    // (the position-(SEQ−1) rows are computed-but-unread
                    // downstream — the CE kernels' own class; the per-row
                    // chain is identical math), plus launch determinism
                    let mut dx_cpu = vec![0.0f32; m * k];
                    {
                        let mut dx_row = vec![0.0f32; k];
                        let mut dw_scratch = vec![0.0f32; v * k];
                        for t in 0..m {
                            linear_backward(
                                v,
                                k,
                                &x[t * k..(t + 1) * k],
                                &w,
                                &dy[t * v..(t + 1) * v],
                                &mut dx_row,
                                &mut dw_scratch,
                            );
                            dx_cpu[t * k..(t + 1) * k].copy_from_slice(&dx_row);
                        }
                    }
                    let dy_dev = Arc::new(
                        api::copy_host_vec_to_device::<f32>(&Arc::new(dy.clone()))
                            .sync_on(&stream)
                            .expect("H2D lm dy"),
                    );
                    let dx_dev = Arc::new(
                        api::zeros::<f32>(&[m * k])
                            .sync_on(&stream)
                            .expect("alloc dx"),
                    );
                    rung4
                        .lm_head_dx_wide_into(&dx_dev, &w_dev, &dy_dev, m, v, k, w_lane)
                        .expect("lm dx 1");
                    let dx1 = dx_dev
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("D2H dx 1");
                    rung4
                        .lm_head_dx_wide_into(&dx_dev, &w_dev, &dy_dev, m, v, k, w_lane)
                        .expect("lm dx 2");
                    let dx2 = dx_dev
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("D2H dx 2");
                    let (mm, maxd) = bit_compare(&dx1, &dx_cpu);
                    let (mm2, _) = bit_compare(&dx2, &dx1);
                    let ok = mm == 0 && mm2 == 0;
                    println!(
                        "L2 lm dx v={v} k={k} m={m} W={w_lane} draw={draw}: mismatches_vs_cpu={mm} mismatches_launch2={mm2} max_delta={maxd:.3e} {}",
                        if ok { "PASS" } else { "FAIL" }
                    );
                    if !ok {
                        lm_ok = false;
                        failures.push(format!("L2 lm dx v={v} k={k} m={m} W={w_lane} draw={draw}"));
                    }
                    lm_outs.push(dx1);

                    // L3: the weight gradient — bit-exact vs the harness's
                    // two-level (s, t) accumulation with the SEQ−1 bound,
                    // plus launch determinism
                    let dw_cpu = lm_dw_reference(m, v, k, seq, &dy, &x);
                    let dw_dev = Arc::new(
                        api::zeros::<f32>(&[v * k])
                            .sync_on(&stream)
                            .expect("alloc dw"),
                    );
                    rung4
                        .lm_head_dw_segmented_wide_into(
                            &dw_dev, &dy_dev, &x_dev, m, v, k, seq, w_lane,
                        )
                        .expect("lm dw 1");
                    let dw1 = dw_dev
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("D2H dw 1");
                    rung4
                        .lm_head_dw_segmented_wide_into(
                            &dw_dev, &dy_dev, &x_dev, m, v, k, seq, w_lane,
                        )
                        .expect("lm dw 2");
                    let dw2 = dw_dev
                        .clone()
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("D2H dw 2");
                    let (mm, maxd) = bit_compare(&dw1, &dw_cpu);
                    let (mm2, _) = bit_compare(&dw2, &dw1);
                    let ok = mm == 0 && mm2 == 0;
                    println!(
                        "L3 lm dw v={v} k={k} m={m} seq={seq} W={w_lane} draw={draw}: mismatches_vs_cpu={mm} mismatches_launch2={mm2} max_delta={maxd:.3e} {}",
                        if ok { "PASS" } else { "FAIL" }
                    );
                    if !ok {
                        lm_ok = false;
                        failures.push(format!(
                            "L3 lm dw v={v} k={k} m={m} seq={seq} W={w_lane} draw={draw}"
                        ));
                    }
                    lm_outs.push(dw1);
                }
            }
        }

        // L4: the adversarial controls (the B8d class) — prove the
        // comparison basis DISCRIMINATES the two structural properties
        // the kernel must reproduce:
        // (a) the SEQ−1 t-bound: position-(SEQ−1) d_y rows are NOT
        //     accumulated (a wrong-bound kernel picks them up; craft
        //     d_y where they are huge);
        // (b) the s-grouping: the two-level chain ≠ the flat token
        //     chain on the 2^24 construction.
        {
            let (v, k, m, seq) = (98usize, 128usize, 8usize, 4usize); // 2 sequences
            let mut dy = vec![0.0f32; m * v];
            let mut x = vec![0.0f32; m * k];

            // (a) the bound: visited rows contribute 1.0 at element
            // (0, 0); the position-3 rows carry 1e4 there — a
            // wrong-bound kernel's output differs by ~3e4 per sequence
            for s in 0..(m / seq) {
                for t in 0..(seq - 1) {
                    dy[(s * seq + t) * v] = 1.0;
                    x[(s * seq + t) * k] = 1.0;
                }
                dy[(s * seq + seq - 1) * v] = 1e4;
                x[(s * seq + seq - 1) * k] = 1.0;
            }
            let dw_bound_ref = lm_dw_reference(m, v, k, seq, &dy, &x);
            // the all-rows form (the wrong bound) — same s-grouping, but
            // t in 0..seq: must DIFFER from the bounded reference
            let mut dw_all_rows = vec![0.0f32; v * k];
            {
                let mut g = vec![0.0f32; v * k];
                for s in 0..(m / seq) {
                    for e in g.iter_mut() {
                        *e = 0.0;
                    }
                    for t in 0..seq {
                        let ti = s * seq + t;
                        for i in 0..v {
                            let dyi = dy[ti * v + i];
                            for l in 0..k {
                                g[i * k + l] += dyi * x[ti * k + l];
                            }
                        }
                    }
                    for e in 0..v * k {
                        dw_all_rows[e] += g[e];
                    }
                }
            }
            let disc_a = dw_bound_ref != dw_all_rows;

            let dy_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(dy.clone()))
                    .sync_on(&stream)
                    .expect("H2D l4 dy"),
            );
            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(x.clone()))
                    .sync_on(&stream)
                    .expect("H2D l4 x"),
            );
            let dw_dev = Arc::new(
                api::zeros::<f32>(&[v * k])
                    .sync_on(&stream)
                    .expect("alloc l4 dw"),
            );
            rung4
                .lm_head_dw_segmented_wide_into(&dw_dev, &dy_dev, &x_dev, m, v, k, seq, 32)
                .expect("l4 dw");
            let dw_gpu = dw_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H l4 dw");
            let (mm_a, _) = bit_compare(&dw_gpu, &dw_bound_ref);

            // (b) the grouping: seq 0's inner sum lands exactly on 2^24
            // (2^23 + 2^23 + 0); every later sequence contributes three
            // +1s — the grouped chain keeps them (2^24 + 3 → 2^24 + 4,
            // ulp(2^24) = 2), the flat chain's +1s each round back to
            // 2^24 forever (ties-to-even) — B8d's construction, adapted
            let mut dy2 = vec![0.0f32; m * v];
            let mut x2 = vec![0.0f32; m * k];
            dy2[0] = 1.0;
            x2[0] = 8388608.0; // 2^23
            dy2[v] = 1.0;
            x2[k] = 8388608.0; // 2^23 — seq-0 inner sum = 2^24 exactly
            for s in 1..(m / seq) {
                for t in 0..(seq - 1) {
                    dy2[(s * seq + t) * v] = 1.0;
                    x2[(s * seq + t) * k] = 1.0;
                }
            }
            let dw_grouped_ref = lm_dw_reference(m, v, k, seq, &dy2, &x2);
            // the flat t-ascending chain (the wrong grouping)
            let mut dw_flat = vec![0.0f32; v * k];
            for t in 0..m {
                if t % seq == seq - 1 {
                    continue;
                }
                for i in 0..v {
                    let dyi = dy2[t * v + i];
                    for l in 0..k {
                        dw_flat[i * k + l] += dyi * x2[t * k + l];
                    }
                }
            }
            let disc_b = dw_grouped_ref != dw_flat;

            let dy2_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(dy2.clone()))
                    .sync_on(&stream)
                    .expect("H2D l4b dy"),
            );
            let x2_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(x2.clone()))
                    .sync_on(&stream)
                    .expect("H2D l4b x"),
            );
            rung4
                .lm_head_dw_segmented_wide_into(&dw_dev, &dy2_dev, &x2_dev, m, v, k, seq, 32)
                .expect("l4b dw");
            let dw2_gpu = dw_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H l4b dw");
            let (mm_b, _) = bit_compare(&dw2_gpu, &dw_grouped_ref);

            let ok = disc_a && mm_a == 0 && disc_b && mm_b == 0;
            println!(
                "L4 lm dw adversarial: bound_discriminates={} bound_mismatches={mm_a} grouping_discriminates={} grouping_mismatches={mm_b} {}",
                if disc_a { "YES" } else { "NO" },
                if disc_b { "YES" } else { "NO" },
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                lm_ok = false;
                failures.push("L4 lm dw adversarial controls".into());
            }
            lm_outs.push(dw_gpu);
            lm_outs.push(dw2_gpu);
        }

        // L5: the FD gate (dashi law — the backward's obligation runs
        // regardless of the bit verdict): f64 central differences of
        // J = Σ_t ⟨linear_fwd(x_t, w), d_y_t⟩ validate the f64 analytic
        // adjoint (formula), and the GPU f32 outputs sit inside the f32
        // band (implementation) — the linear.rs proptest's own two-tier
        // form, over one arm shape. The d_y rows for the position-3
        // tokens are zeroed so the flat f64 analytic (all tokens)
        // equals the kernel's bounded form (position-3 contributes
        // exactly nothing) — the band then measures implementation
        // error, not the bound.
        {
            let (v, k, m, seq) = (98usize, 128usize, 8usize, 4usize);
            let mut rng = SplitMix64::new(0xFD1E_u64);
            let xf64: Vec<f64> = (0..m * k).map(|_| rng.uniform(-2.0, 4.0) as f64).collect();
            let wf64: Vec<f64> = (0..v * k).map(|_| rng.uniform(-2.0, 4.0) as f64).collect();
            let mut dyf64: Vec<f64> = (0..m * v).map(|_| rng.uniform(-2.0, 4.0) as f64).collect();
            for t in 0..m {
                if t % seq == seq - 1 {
                    for i in 0..v {
                        dyf64[t * v + i] = 0.0;
                    }
                }
            }

            let j = |x: &[f64], w: &[f64]| -> f64 {
                let mut total = 0.0f64;
                for t in 0..m {
                    for i in 0..v {
                        let mut acc = 0.0f64;
                        for l in 0..k {
                            acc += w[i * k + l] * x[t * k + l];
                        }
                        total += acc * dyf64[t * v + i];
                    }
                }
                total
            };
            // the f64 analytic adjoint (the batch objective's true gradient)
            let mut dx64 = vec![0.0f64; m * k];
            let mut dw64 = vec![0.0f64; v * k];
            for t in 0..m {
                for l in 0..k {
                    let mut acc = 0.0f64;
                    for i in 0..v {
                        acc += wf64[i * k + l] * dyf64[t * v + i];
                    }
                    dx64[t * k + l] = acc;
                }
            }
            for i in 0..v {
                for l in 0..k {
                    let mut acc = 0.0f64;
                    for t in 0..m {
                        acc += dyf64[t * v + i] * xf64[t * k + l];
                    }
                    dw64[i * k + l] = acc;
                }
            }
            let h = 1e-6f64;
            let mut fd_ok = true;
            for idx in 0..16usize {
                let mut xp = xf64.clone();
                let mut xm = xf64.clone();
                xp[idx] += h;
                xm[idx] -= h;
                let fd = (j(&xp, &wf64) - j(&xm, &wf64)) / (2.0 * h);
                if (fd - dx64[idx]).abs() > 1e-6 * (1.0 + dx64[idx].abs()) {
                    fd_ok = false;
                }
            }
            for idx in 0..16usize {
                let mut wp = wf64.clone();
                let mut wm = wf64.clone();
                wp[idx] += h;
                wm[idx] -= h;
                let fd = (j(&xf64, &wp) - j(&xf64, &wm)) / (2.0 * h);
                if (fd - dw64[idx]).abs() > 1e-6 * (1.0 + dw64[idx].abs()) {
                    fd_ok = false;
                }
            }

            // the f32 band: the GPU outputs vs the f64 analytic
            let x32: Vec<f32> = xf64.iter().map(|&v| v as f32).collect();
            let w32: Vec<f32> = wf64.iter().map(|&v| v as f32).collect();
            let dy32: Vec<f32> = dyf64.iter().map(|&v| v as f32).collect();
            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(x32))
                    .sync_on(&stream)
                    .expect("H2D l5 x"),
            );
            let w_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(w32))
                    .sync_on(&stream)
                    .expect("H2D l5 w"),
            );
            let dy_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(dy32))
                    .sync_on(&stream)
                    .expect("H2D l5 dy"),
            );
            let dx_dev = Arc::new(
                api::zeros::<f32>(&[m * k])
                    .sync_on(&stream)
                    .expect("alloc l5 dx"),
            );
            let dw_dev = Arc::new(
                api::zeros::<f32>(&[v * k])
                    .sync_on(&stream)
                    .expect("alloc l5 dw"),
            );
            rung4
                .lm_head_dx_wide_into(&dx_dev, &w_dev, &dy_dev, m, v, k, 32)
                .expect("l5 dx");
            rung4
                .lm_head_dw_segmented_wide_into(&dw_dev, &dy_dev, &x_dev, m, v, k, seq, 32)
                .expect("l5 dw");
            let dx32 = dx_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H l5 dx");
            let dw32 = dw_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H l5 dw");
            let mut band_ok = true;
            for i in 0..m * k {
                if (dx32[i] as f64 - dx64[i]).abs() > 1e-4 * (1.0 + dx64[i].abs()) {
                    band_ok = false;
                }
            }
            for i in 0..v * k {
                if (dw32[i] as f64 - dw64[i]).abs() > 1e-4 * (1.0 + dw64[i].abs()) {
                    band_ok = false;
                }
            }
            let ok = fd_ok && band_ok;
            println!(
                "L5 lm fd/band v={v} k={k} m={m}: fd_formula={} f32_band={} {}",
                if fd_ok { "PASS" } else { "FAIL" },
                if band_ok { "PASS" } else { "FAIL" },
                if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                lm_ok = false;
                failures.push("L5 lm fd/band".into());
            }
            lm_outs.push(dx32);
            lm_outs.push(dw32);
        }

        // L6: fault injection — perturbed operands must trip the compare
        // (anti-vacuity: the gates see real data)
        {
            let (v, k, m) = (98usize, 128usize, 16usize);
            let mut rng = SplitMix64::new(0xFA17_1E_u64);
            let x: Vec<f32> = (0..m * k).map(|_| rng.uniform(-3.0, 6.0)).collect();
            let mut w: Vec<f32> = (0..v * k).map(|_| rng.uniform(-0.5, 1.0)).collect();
            let mut logits_cpu = vec![0.0f32; m * v];
            for t in 0..m {
                linear_forward(
                    v,
                    k,
                    &x[t * k..(t + 1) * k],
                    &w,
                    &mut logits_cpu[t * v..(t + 1) * v],
                );
            }
            w[7] += 0.5; // the perturbation — AFTER the reference compute
            let x_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(x))
                    .sync_on(&stream)
                    .expect("H2D l6 x"),
            );
            let w_dev = Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(w))
                    .sync_on(&stream)
                    .expect("H2D l6 w"),
            );
            let logits_dev = Arc::new(
                api::zeros::<f32>(&[m * v])
                    .sync_on(&stream)
                    .expect("alloc l6"),
            );
            rung4
                .lm_head_forward_wide_into(&logits_dev, &x_dev, &w_dev, m, v, k, 32)
                .expect("l6 fwd");
            let lg = logits_dev
                .clone()
                .to_host_vec()
                .sync_on(&stream)
                .expect("D2H l6");
            let (mm, _) = bit_compare(&lg, &logits_cpu);
            let trips = mm > 0;
            println!(
                "L6 lm fault injection: perturbed_w mismatches={mm} {}",
                if trips { "TRIPPED" } else { "NOT TRIPPED" }
            );
            if !trips {
                lm_ok = false;
                failures.push("L6 lm fault injection".into());
            }
        }

        println!("L lm_head verdict: {}", if lm_ok { "PASS" } else { "FAIL" });
        if !lm_ok {
            failures.push("L lm_head class".into());
        }
        let g15 = hash_outs(&lm_outs);
        println!("G15 lm_head gpu-output fingerprint: 0x{g15:016x}");
    }

    println!("== verdict: {} failure(s) ==", failures.len());
    for f in &failures {
        println!("  FAIL: {f}");
    }
    if failures.is_empty() {
        println!("ALL GATES PASS");
    }
    std::process::exit(if failures.is_empty() { 0 } else { 1 });
}
