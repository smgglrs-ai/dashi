//! The silu-glu GPU gate battery (dashi #4, the silu-glu rung): the
//! GL arms as their OWN PROCESS — the platform finding that split them
//! out of the main battery: after the full ternary/rmsnorm/attention/
//! CE/lm_head battery (~2k launches), the driver's context-level
//! livelock (the recorded family's a772 manifestation — RIP-sampled
//! inside libcuda's sync path, GPU idle) wedges deterministically at
//! this section's launch pattern; the SAME arms pass standalone
//! (single-arm AND the full W x draw sweep — see siluglu_wedge_probe,
//! the diagnostic that pinned it). The gates' substance is unchanged:
//! zero-delta vs the bitexact companions (4 shapes x 2 draws x
//! W in {8,16,32}), launch determinism, fault injection, the libm-seam
//! arm (the declared identity boundary, quantified + anti-vacuity),
//! the FD gate, and the G16 fingerprint. Fresh context, fresh stream.

use std::sync::Arc;

use cuda_core::Device;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use dashi_data::SplitMix64;
use dashi_kernels::cutile_rung4::{
    silu_glu_backward_bitexact, silu_glu_forward_bitexact, CutileRung4,
};
use dashi_kernels::glu::silu_glu_forward;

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
    for o in outs {
        for v in o {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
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

fn main() {
    let mut failures: Vec<String> = Vec::new();

    let device = Device::new(0).expect("no CUDA device");
    let ctx = device.primary_context().expect("primary ctx");
    let stream = ctx.new_stream().expect("stream");
    let _ = ctx;

    println!("== dashi #4 silu-glu rung: the GL gate battery ==");

    let rung4 = CutileRung4::from_stream(stream.clone());
    let mut glu_ok = true;
    let mut glu_outs: Vec<Vec<f32>> = Vec::new();

    // The arm set: n (the element count) — the arm-class FFN
    // workload (256 tokens × 512 = the per-layer batch), the
    // smoke-class, and two genericity shapes (n=8 pins W=8 alone;
    // n=48 divides 8/16 but not 32)
    let glu_arms: [usize; 4] = [256 * 512, 64 * 128, 8, 48];

    for &n in &glu_arms {
        for draw in ["realistic", "stress"] {
            for &w_lane in &[8usize, 16, 32] {
                if n % w_lane != 0 {
                    continue;
                }
                let seed =
                    0x61C_0000u64 ^ ((n as u64) << 20) ^ (w_lane as u64) ^ (draw.len() as u64);
                let bound = if draw == "stress" { 80.0 } else { 3.0 };
                let dbound = if draw == "stress" { 1e6 } else { 1.0 };
                let mut rng = SplitMix64::new(seed);
                // uniform(lo, SPAN) — the (lo, span) idiom of the L
                // arms, two-sided draws: g/u in [-bound, +bound),
                // d_out in [-dbound, +dbound)
                let g: Vec<f32> = (0..n).map(|_| rng.uniform(-bound, 2.0 * bound)).collect();
                let u: Vec<f32> = (0..n).map(|_| rng.uniform(-bound, 2.0 * bound)).collect();
                let d_out: Vec<f32> = (0..n).map(|_| rng.uniform(-dbound, 2.0 * dbound)).collect();
                let mut gu = vec![0.0f32; 2 * n];
                gu[..n].copy_from_slice(&g);
                gu[n..].copy_from_slice(&u);

                // GL1: the forward — bit-exact vs the bitexact
                // companion (the [W]-lane elementwise form's pin:
                // the construction + divf/negf emissions + the
                // generic products, gated per W), plus launch
                // determinism
                let mut h_cpu = vec![0.0f32; n];
                silu_glu_forward_bitexact(&g, &u, &mut h_cpu);
                let gu_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(gu))
                        .sync_on(&stream)
                        .expect("H2D glu gu"),
                );
                let h_dev = Arc::new(api::zeros::<f32>(&[n]).sync_on(&stream).expect("alloc h"));
                rung4
                    .silu_glu_forward_wide_into(&h_dev, &gu_dev, n, w_lane)
                    .expect("glu fwd 1");
                let h1 = h_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H h 1");
                rung4
                    .silu_glu_forward_wide_into(&h_dev, &gu_dev, n, w_lane)
                    .expect("glu fwd 2");
                let h2 = h_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H h 2");
                let (mm, maxd) = bit_compare(&h1, &h_cpu);
                let (mm2, _) = bit_compare(&h2, &h1);
                let ok = mm == 0 && mm2 == 0;
                println!(
                    "GL1 glu fwd n={n} W={w_lane} draw={draw}: mismatches_vs_companion={mm} mismatches_launch2={mm2} max_delta={maxd:.3e} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    glu_ok = false;
                    failures.push(format!("GL1 glu fwd n={n} W={w_lane} draw={draw}"));
                }
                glu_outs.push(h1);

                // GL2: the backward — bit-exact vs the companion,
                // ALL rows (elementwise: every element is visited
                // in both arms), plus launch determinism
                let mut dg_cpu = vec![0.0f32; n];
                let mut du_cpu = vec![0.0f32; n];
                silu_glu_backward_bitexact(&g, &u, &d_out, &mut dg_cpu, &mut du_cpu);
                let do_dev = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(d_out))
                        .sync_on(&stream)
                        .expect("H2D glu do"),
                );
                let dgu_dev = Arc::new(
                    api::zeros::<f32>(&[2 * n])
                        .sync_on(&stream)
                        .expect("alloc dgu"),
                );
                rung4
                    .silu_glu_backward_wide_into(&dgu_dev, &gu_dev, &do_dev, n, w_lane)
                    .expect("glu bwd 1");
                let dgu1 = dgu_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H dgu 1");
                rung4
                    .silu_glu_backward_wide_into(&dgu_dev, &gu_dev, &do_dev, n, w_lane)
                    .expect("glu bwd 2");
                let dgu2 = dgu_dev
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H dgu 2");
                let (mm, maxd) = bit_compare(&dgu1[..n], &dg_cpu);
                let (mm3, maxd3) = bit_compare(&dgu1[n..], &du_cpu);
                let (mm2, _) = bit_compare(&dgu2, &dgu1);
                let ok = mm == 0 && mm3 == 0 && mm2 == 0;
                println!(
                    "GL2 glu bwd n={n} W={w_lane} draw={draw}: mismatches_vs_companion={mm}+{mm3} mismatches_launch2={mm2} max_delta={maxd:.3e}/{maxd3:.3e} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                if !ok {
                    glu_ok = false;
                    failures.push(format!("GL2 glu bwd n={n} W={w_lane} draw={draw}"));
                }
                glu_outs.push(dgu1);
            }
        }
    }

    // GL3: fault injection — a perturbed operand must trip the
    // compare (anti-vacuity: the gates see real data)
    {
        let n = 512usize;
        let mut rng = SplitMix64::new(0xFA17_61u64);
        let mut g: Vec<f32> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let u: Vec<f32> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let mut gu = vec![0.0f32; 2 * n];
        gu[..n].copy_from_slice(&g);
        gu[n..].copy_from_slice(&u);
        let mut h_cpu = vec![0.0f32; n];
        silu_glu_forward_bitexact(&g, &u, &mut h_cpu);
        g[7] += 0.5; // the perturbation — AFTER the reference compute
        gu[..n].copy_from_slice(&g);
        let gu_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(gu))
                .sync_on(&stream)
                .expect("H2D gl3 gu"),
        );
        let h_dev = Arc::new(api::zeros::<f32>(&[n]).sync_on(&stream).expect("alloc gl3"));
        rung4
            .silu_glu_forward_wide_into(&h_dev, &gu_dev, n, 32)
            .expect("gl3 fwd");
        let h = h_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H gl3");
        let (mm, _) = bit_compare(&h, &h_cpu);
        let trips = mm > 0;
        println!(
            "GL3 glu fault injection: perturbed_g mismatches={mm} {}",
            if trips { "TRIPPED" } else { "NOT TRIPPED" }
        );
        if !trips {
            glu_ok = false;
            failures.push("GL3 glu fault injection".into());
        }
    }

    // GL4: the libm-seam arm — the GPU kernel vs the PRODUCTION
    // libm glu. The identity boundary the determination declared:
    // the delta is EXPECTED NONZERO (the bitexact construction's
    // ~1.4e-5-class seam vs libm — the whole reason the seam
    // extends the experiment identity). The gate proves the seam
    // is REAL (mismatches > 0 on the realistic draw — the
    // comparison is not vacuous) and records its magnitude.
    {
        let n = 256usize * 512;
        let mut rng = SplitMix64::new(0x5EA_0000u64);
        let g: Vec<f32> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let u: Vec<f32> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let mut gu = vec![0.0f32; 2 * n];
        gu[..n].copy_from_slice(&g);
        gu[n..].copy_from_slice(&u);
        let mut h_libm = vec![0.0f32; n];
        silu_glu_forward(&g, &u, &mut h_libm);
        let gu_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(gu))
                .sync_on(&stream)
                .expect("H2D gl4 gu"),
        );
        let h_dev = Arc::new(api::zeros::<f32>(&[n]).sync_on(&stream).expect("alloc gl4"));
        rung4
            .silu_glu_forward_wide_into(&h_dev, &gu_dev, n, 32)
            .expect("gl4 fwd");
        let h = h_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H gl4");
        let (mm, maxd) = bit_compare(&h, &h_libm);
        let seam_real = mm > 0;
        println!(
            "GL4 glu libm-seam: mismatches_vs_libm={mm}/{n} max_delta={maxd:.3e} — the identity seam is {} (the determination's declared boundary)",
            if seam_real { "REAL" } else { "ABSENT (VACUOUS — FAIL)" }
        );
        if !seam_real {
            glu_ok = false;
            failures.push("GL4 glu libm-seam (vacuous)".into());
        }
    }

    // GL5: the FD gate (dashi law — the new backward companion's
    // obligation): the f64 analytic adjoint of J = ⟨silu(g)⊙u, R⟩
    // == f64 central differences at 1e-6 (formula), and the f32
    // companion + the GPU kernel inside the f32 band (the glu
    // proptest's 1e-4 structure). n=16 divides W=8 (the kernel's
    // W-divisibility).
    {
        let n = 16usize;
        let mut rng = SplitMix64::new(0xFD61_u64);
        let draw64 = |rng: &mut SplitMix64| (rng.uniform(-2.0, 4.0)) as f64;
        let gf: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let uf: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let rf: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let sigmoid64 = |z: f64| 1.0 / (1.0 + (-z).exp());
        let silu64 = |z: f64| {
            let s = sigmoid64(z);
            z * s
        };
        let j = |g: &[f64], u: &[f64]| -> f64 {
            let mut acc = 0.0f64;
            for i in 0..n {
                acc += silu64(g[i]) * u[i] * rf[i];
            }
            acc
        };
        let mut dg64 = vec![0.0f64; n];
        let mut du64 = vec![0.0f64; n];
        let mut fd_ok = true;
        for i in 0..n {
            let s = sigmoid64(gf[i]);
            dg64[i] = rf[i] * uf[i] * (s * (1.0 + gf[i] * (1.0 - s)));
            du64[i] = rf[i] * silu64(gf[i]);
        }
        let h = 1e-6f64;
        for idx in 0..n {
            let mut gp = gf.clone();
            let mut gm = gf.clone();
            gp[idx] += h;
            gm[idx] -= h;
            let fd = (j(&gp, &uf) - j(&gm, &uf)) / (2.0 * h);
            if (fd - dg64[idx]).abs() > 1e-6 * (1.0 + dg64[idx].abs()) {
                fd_ok = false;
            }
        }
        for idx in 0..n {
            let mut up = uf.clone();
            let mut um = uf.clone();
            up[idx] += h;
            um[idx] -= h;
            let fd = (j(&gf, &up) - j(&gf, &um)) / (2.0 * h);
            if (fd - du64[idx]).abs() > 1e-6 * (1.0 + du64[idx].abs()) {
                fd_ok = false;
            }
        }

        // the f32 band: the companion AND the GPU kernel vs the
        // f64 analytic
        let g32: Vec<f32> = gf.iter().map(|&v| v as f32).collect();
        let u32: Vec<f32> = uf.iter().map(|&v| v as f32).collect();
        let r32: Vec<f32> = rf.iter().map(|&v| v as f32).collect();
        let mut dg_c = vec![0.0f32; n];
        let mut du_c = vec![0.0f32; n];
        silu_glu_backward_bitexact(&g32, &u32, &r32, &mut dg_c, &mut du_c);
        let mut gu = vec![0.0f32; 2 * n];
        gu[..n].copy_from_slice(&g32);
        gu[n..].copy_from_slice(&u32);
        let gu_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(gu))
                .sync_on(&stream)
                .expect("H2D gl5 gu"),
        );
        let do_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(r32))
                .sync_on(&stream)
                .expect("H2D gl5 do"),
        );
        let dgu_dev = Arc::new(
            api::zeros::<f32>(&[2 * n])
                .sync_on(&stream)
                .expect("alloc gl5"),
        );
        rung4
            .silu_glu_backward_wide_into(&dgu_dev, &gu_dev, &do_dev, n, 8)
            .expect("gl5 bwd");
        let dgu = dgu_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H gl5");
        let mut band_ok = true;
        for i in 0..n {
            if (dg_c[i] as f64 - dg64[i]).abs() > 1e-4 * (1.0 + dg64[i].abs()) {
                band_ok = false;
            }
            if (du_c[i] as f64 - du64[i]).abs() > 1e-4 * (1.0 + du64[i].abs()) {
                band_ok = false;
            }
        }
        let (mm, _) = bit_compare(&dgu[..n], &dg_c);
        let (mm2, _) = bit_compare(&dgu[n..], &du_c);
        let gpu_ok = mm == 0 && mm2 == 0;
        let ok = fd_ok && band_ok && gpu_ok;
        println!(
            "GL5 glu fd/band n={n}: fd_formula={} f32_band={} gpu_eq_companion={} {}",
            if fd_ok { "PASS" } else { "FAIL" },
            if band_ok { "PASS" } else { "FAIL" },
            if gpu_ok { "PASS" } else { "FAIL" },
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            glu_ok = false;
            failures.push("GL5 glu fd/band".into());
        }
        glu_outs.push(dgu);
    }

    println!(
        "GL silu-glu verdict: {}",
        if glu_ok { "PASS" } else { "FAIL" }
    );
    if !glu_ok {
        failures.push("GL silu-glu class".into());
    }
    let g16 = hash_outs(&glu_outs);
    println!("G16 silu-glu gpu-output fingerprint: 0x{g16:016x}");

    println!("== verdict: {} failure(s) ==", failures.len());
    for f in &failures {
        println!("  FAIL: {f}");
    }
    if failures.is_empty() {
        println!("ALL GL GATES PASS");
    }
    std::process::exit(if failures.is_empty() { 0 } else { 1 });
}
