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
        ternary_accumulate(k, &x[t * k..(t + 1) * k], codes, scale, &mut out[t * n..(t + 1) * n]);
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
        ternary_weight_grad(n, k, &d_y[t * n..(t + 1) * n], &x[t * k..(t + 1) * k], &mut scratch);
        for e in 0..n * k {
            d_latent[e] += scratch[e];
        }
    }
    d_latent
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
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(c.as_ptr() as *const u8, c.len()) };
        buf.extend_from_slice(bytes);
    }
    fnv1a64(&buf)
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
        let arm = gpu_arm(&stream, m, n, &inp.x, &inp.codes);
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
        let arm = gpu_arm(&stream, m, n, &inp.x, &corrupted);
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
        let d_y: Vec<f32> = (0..m * n).map(|_| rng.uniform(-x_bound, 2.0 * x_bound)).collect();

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
        let d_x_dev = Arc::new(api::zeros::<f32>(&[m * k]).sync_on(&stream).expect("alloc d_x"));
        tern
            .transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, inp.scale, m, n, k)
            .expect("transpose launch 1");
        let gpu1 = d_x_dev.clone().to_host_vec().sync_on(&stream).expect("D2H dx 1");
        tern
            .transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, inp.scale, m, n, k)
            .expect("transpose launch 2");
        let gpu2 = d_x_dev.clone().to_host_vec().sync_on(&stream).expect("D2H dx 2");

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
        let dl_dev = Arc::new(api::zeros::<f32>(&[n * k]).sync_on(&stream).expect("alloc d_latent"));
        tern
            .ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, m, n, k)
            .expect("ste launch 1");
        let ste_gpu1 = dl_dev.clone().to_host_vec().sync_on(&stream).expect("D2H ste 1");
        tern
            .ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, m, n, k)
            .expect("ste launch 2");
        let ste_gpu2 = dl_dev.clone().to_host_vec().sync_on(&stream).expect("D2H ste 2");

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
        let d_x_dev = Arc::new(api::zeros::<f32>(&[m * k]).sync_on(&stream).expect("alloc dx"));
        tern
            .transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, scale as f32, m, n, k)
            .expect("transpose fd launch");
        let gpu = d_x_dev.clone().to_host_vec().sync_on(&stream).expect("D2H fd");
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
        let dl_dev = Arc::new(api::zeros::<f32>(&[n * k]).sync_on(&stream).expect("alloc dl"));
        tern
            .ste_grad_batched_into(&dl_dev, &dy_dev, &x_dev, m, n, k)
            .expect("ste fd launch");
        let gpu = dl_dev.clone().to_host_vec().sync_on(&stream).expect("D2H ste fd");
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
                let latent: Vec<f32> = (0..n * k).map(|_| rng.uniform(-0.3 * bound, 0.9 * bound)).collect();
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
            let scale_dev = Arc::new(api::zeros::<f32>(&[1]).sync_on(&stream).expect("alloc scale"));
            let codes_dev = Arc::new(api::zeros::<i8>(&[len]).sync_on(&stream).expect("alloc codes"));
            tern
                .ternarize_into(&scale_dev, &codes_dev, &latent_dev, len)
                .expect("ternarize launch 1");
            let scale_gpu = scale_dev.clone().to_host_vec().sync_on(&stream).expect("D2H scale");
            let codes_gpu = codes_dev.clone().to_host_vec().sync_on(&stream).expect("D2H codes");
            tern
                .ternarize_into(&scale_dev, &codes_dev, &latent_dev, len)
                .expect("ternarize launch 2");
            let scale_gpu2 = scale_dev.clone().to_host_vec().sync_on(&stream).expect("D2H scale 2");
            let codes_gpu2 = codes_dev.clone().to_host_vec().sync_on(&stream).expect("D2H codes 2");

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
        let d_x_dev = Arc::new(api::zeros::<f32>(&[m * k]).sync_on(&stream).expect("alloc dx"));
        tern
            .transpose_batched_into(&d_x_dev, &dy_dev, &codes_dev, inp.scale, m, n, k)
            .expect("transpose fi launch");
        let gpu = d_x_dev.clone().to_host_vec().sync_on(&stream).expect("D2H fi");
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
        let dl_dev = Arc::new(api::zeros::<f32>(&[n * k]).sync_on(&stream).expect("alloc dl"));
        tern
            .ste_grad_batched_into(&dl_dev, &dy_bad_dev, &x_dev, m, n, k)
            .expect("ste fi launch");
        let gpu_ste = dl_dev.clone().to_host_vec().sync_on(&stream).expect("D2H ste fi");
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
        tern
            .ternarize_into(&scale_b_dev, &codes_b_dev, &latent_b_dev, 2)
            .expect("ternarize fi launch");
        let codes_b = codes_b_dev.clone().to_host_vec().sync_on(&stream).expect("D2H cb");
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
            let inp = arm_inputs(n, k, TOKENS, 0x7E4B_E4Cu64 ^ ((n as u64) << 20) ^ k as u64, 3.0);
            let arm = gpu_arm(&stream, TOKENS, n, &inp.x, &inp.codes);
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
