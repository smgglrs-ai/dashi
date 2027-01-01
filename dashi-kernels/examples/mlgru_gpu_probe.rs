//! The MLGRU GPU gate battery (dashi #4, the TinyMLM bridge's M1a
//! spike): the MG arms as their OWN PROCESS (the silu-glu wedge
//! discipline — fresh context, fresh stream, ~1e2 launches). The gates:
//! zero-delta vs the bitexact companions (3 shapes × 2 draws ×
//! W ∈ {8,16,32} + genericity), launch determinism, fault injection,
//! the FD/band gate (dashi law — the BPTT formula vs f64 central
//! differences, the mlgru proptest's own J), the libm-seam arm (the
//! declared identity boundary, quantified + anti-vacuity), the
//! batched≡per-seq consistency gate (the M1a wiring's form), the G20
//! fingerprint, and the mixer-window A/B bench (the recovery verdict:
//! CPU companion window vs GPU batched vs GPU per-seq — the [1]-load
//! lesson applied, MEASURED before any recovery claim).

use std::sync::Arc;
use std::time::Instant;

use cuda_core::Device;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use dashi_data::SplitMix64;
use dashi_kernels::cutile_mlgru::{mlgru_backward_bitexact, mlgru_forward_bitexact, CutileMlgru};
use dashi_kernels::mlgru::mlgru_forward;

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

/// One pinned arm: draw the inputs for (t_len, d, seqs, draw), run the
/// CPU companions, run the GPU kernels (twice, for launch determinism),
/// bit-compare everything. Returns (all_ok, the GPU outputs for the
/// fingerprint).
fn run_arm(
    kern: &CutileMlgru,
    stream: &Arc<cuda_core::Stream>,
    t_len: usize,
    d: usize,
    seqs: usize,
    w_lane: usize,
    draw: &str,
    tag: &str,
) -> (bool, Vec<Vec<f32>>) {
    let n = seqs * t_len * d;
    let seed = 0x61C_0000u64
        ^ ((t_len as u64) << 36)
        ^ ((d as u64) << 24)
        ^ ((seqs as u64) << 12)
        ^ (w_lane as u64)
        ^ (draw.len() as u64);
    let bound = if draw == "stress" { 80.0 } else { 4.0 };
    let dbound = if draw == "stress" { 1e6 } else { 1.0 };
    let mut rng = SplitMix64::new(seed);
    let draw2 = |rng: &mut SplitMix64, b: f32| rng.uniform(-b, 2.0 * b);
    let a_f: Vec<f32> = (0..n).map(|_| draw2(&mut rng, bound)).collect();
    let a_c: Vec<f32> = (0..n).map(|_| draw2(&mut rng, bound)).collect();
    let a_g: Vec<f32> = (0..n).map(|_| draw2(&mut rng, bound)).collect();
    let d_op: Vec<f32> = (0..n).map(|_| draw2(&mut rng, dbound)).collect();

    // the CPU companions (the gate's reference — PER SEQUENCE, the
    // production call form; the batched GPU reference = seqs calls)
    let m = t_len * d;
    let mut h_cpu = vec![0.0f32; n];
    let mut op_cpu = vec![0.0f32; n];
    for s in 0..seqs {
        mlgru_forward_bitexact(
            t_len,
            d,
            &a_f[s * m..(s + 1) * m],
            &a_c[s * m..(s + 1) * m],
            &a_g[s * m..(s + 1) * m],
            &mut h_cpu[s * m..(s + 1) * m],
            &mut op_cpu[s * m..(s + 1) * m],
        );
    }
    let mut daf_cpu = vec![0.0f32; n];
    let mut dac_cpu = vec![0.0f32; n];
    let mut dag_cpu = vec![0.0f32; n];
    for s in 0..seqs {
        mlgru_backward_bitexact(
            t_len,
            d,
            &a_f[s * m..(s + 1) * m],
            &a_c[s * m..(s + 1) * m],
            &a_g[s * m..(s + 1) * m],
            &h_cpu[s * m..(s + 1) * m],
            &d_op[s * m..(s + 1) * m],
            &mut daf_cpu[s * m..(s + 1) * m],
            &mut dac_cpu[s * m..(s + 1) * m],
            &mut dag_cpu[s * m..(s + 1) * m],
        );
    }

    // H2D
    let mk_dev = |v: &Vec<f32>| -> Arc<cutile::tensor::Tensor<f32>> {
        Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                .sync_on(stream)
                .expect("H2D"),
        )
    };
    let af_dev = mk_dev(&a_f);
    let ac_dev = mk_dev(&a_c);
    let ag_dev = mk_dev(&a_g);
    let do_dev = mk_dev(&d_op);
    let mk_out = || -> Arc<cutile::tensor::Tensor<f32>> {
        Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(stream)
                .expect("alloc out"),
        )
    };
    let h_dev = mk_out();
    let op_dev = mk_out();
    let daf_dev = mk_out();
    let dac_dev = mk_out();
    let dag_dev = mk_out();

    // MG1: forward — bit-exact vs the companion + launch determinism
    kern.forward_into(
        &af_dev, &ac_dev, &ag_dev, &h_dev, &op_dev, t_len, d, seqs, w_lane,
    )
    .expect("mg fwd 1");
    let h1 = h_dev.clone().to_host_vec().sync_on(stream).expect("D2H h1");
    let op1 = op_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H op1");
    kern.forward_into(
        &af_dev, &ac_dev, &ag_dev, &h_dev, &op_dev, t_len, d, seqs, w_lane,
    )
    .expect("mg fwd 2");
    let h2 = h_dev.clone().to_host_vec().sync_on(stream).expect("D2H h2");
    let op2 = op_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H op2");
    let (mm_h, md_h) = bit_compare(&h1, &h_cpu);
    let (mm_op, md_op) = bit_compare(&op1, &op_cpu);
    let (mm_l1, _) = bit_compare(&h2, &h1);
    let (mm_l2, _) = bit_compare(&op2, &op1);
    let mg1 = mm_h == 0 && mm_op == 0 && mm_l1 == 0 && mm_l2 == 0;
    println!(
        "MG1 mlgru fwd T={t_len} d={d} seqs={seqs} W={w_lane} draw={draw}: mismatches_vs_companion={mm_h}+{mm_op} mismatches_launch2={mm_l1}+{mm_l2} max_delta={md_h:.3e}/{md_op:.3e} {}",
        if mg1 { "PASS" } else { "FAIL" }
    );
    if !mg1 {
        println!("  FAIL arm: {tag}");
    }

    // MG2: backward — bit-exact vs the companion + launch determinism
    kern.backward_into(
        &af_dev, &ac_dev, &ag_dev, &h_dev, &do_dev, &daf_dev, &dac_dev, &dag_dev, t_len, d, seqs,
        w_lane,
    )
    .expect("mg bwd 1");
    let daf1 = daf_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H daf1");
    let dac1 = dac_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H dac1");
    let dag1 = dag_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H dag1");
    kern.backward_into(
        &af_dev, &ac_dev, &ag_dev, &h_dev, &do_dev, &daf_dev, &dac_dev, &dag_dev, t_len, d, seqs,
        w_lane,
    )
    .expect("mg bwd 2");
    let daf2 = daf_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H daf2");
    let dac2 = dac_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H dac2");
    let dag2 = dag_dev
        .clone()
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H dag2");
    let (mm_f, md_f) = bit_compare(&daf1, &daf_cpu);
    let (mm_c, md_c) = bit_compare(&dac1, &dac_cpu);
    let (mm_g, md_g) = bit_compare(&dag1, &dag_cpu);
    let (mm_l3, _) = bit_compare(&daf2, &daf1);
    let (mm_l4, _) = bit_compare(&dac2, &dac1);
    let (mm_l5, _) = bit_compare(&dag2, &dag1);
    let mg2 = mm_f == 0 && mm_c == 0 && mm_g == 0 && mm_l3 == 0 && mm_l4 == 0 && mm_l5 == 0;
    println!(
        "MG2 mlgru bwd T={t_len} d={d} seqs={seqs} W={w_lane} draw={draw}: mismatches_vs_companion={mm_f}+{mm_c}+{mm_g} mismatches_launch2={mm_l3}+{mm_l4}+{mm_l5} max_delta={md_f:.3e}/{md_c:.3e}/{md_g:.3e} {}",
        if mg2 { "PASS" } else { "FAIL" }
    );
    if !mg2 {
        println!("  FAIL arm: {tag}");
    }

    (mg1 && mg2, vec![h1, op1, daf1, dac1, dag1])
}

fn main() {
    let mut failures: Vec<String> = Vec::new();

    let device = Device::new(0).expect("no CUDA device");
    let ctx = device.primary_context().expect("primary ctx");
    let stream = ctx.new_stream().expect("stream");
    let _ = ctx;

    println!("== dashi #4 M1a: the MLGRU t-scan gate battery ==");

    let kern = CutileMlgru::from_stream(stream.clone());
    let mut all_ok = true;
    let mut outs: Vec<Vec<f32>> = Vec::new();

    // The arm set: the STEP-CLASS shape (SEQ_LEN=4, B=64, d=128 — the
    // recorded tinymlm config), the WIRING shape (per-seq launches),
    // the SCAN shape (T=64 — the throughput-floor question), and two
    // genericity shapes.
    let arms: [(usize, usize, usize, &str); 5] = [
        (4, 128, 64, "class"),
        (4, 128, 1, "wiring"),
        (64, 128, 4, "scan"),
        (1, 8, 1, "generic-a"),
        (5, 48, 3, "generic-b"),
    ];
    for &(t_len, d, seqs, tag) in &arms {
        for draw in ["realistic", "stress"] {
            for &w_lane in &[8usize, 16, 32] {
                if d % w_lane != 0 {
                    continue;
                }
                let (ok, o) = run_arm(&kern, &stream, t_len, d, seqs, w_lane, draw, tag);
                if !ok {
                    all_ok = false;
                    failures.push(format!(
                        "MG1/MG2 T={t_len} d={d} seqs={seqs} W={w_lane} draw={draw} ({tag})"
                    ));
                }
                outs.extend(o);
            }
        }
    }

    // MG3: fault injection — a perturbed a_f element AFTER the reference
    // compute must trip the compare (anti-vacuity)
    {
        let (t_len, d, seqs, w_lane) = (4usize, 128, 64, 8);
        let n = seqs * t_len * d;
        let mut rng = SplitMix64::new(0xFA17_6D_u64);
        let mut a_f: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let a_c: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let a_g: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let mut h_cpu = vec![0.0f32; n];
        let mut op_cpu = vec![0.0f32; n];
        {
            let m = t_len * d;
            for s in 0..seqs {
                mlgru_forward_bitexact(
                    t_len,
                    d,
                    &a_f[s * m..(s + 1) * m],
                    &a_c[s * m..(s + 1) * m],
                    &a_g[s * m..(s + 1) * m],
                    &mut h_cpu[s * m..(s + 1) * m],
                    &mut op_cpu[s * m..(s + 1) * m],
                );
            }
        }
        a_f[7] += 0.5; // the perturbation — AFTER the reference compute
        let af_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(a_f))
                .sync_on(&stream)
                .expect("H2D mg3 af"),
        );
        let ac_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(a_c))
                .sync_on(&stream)
                .expect("H2D mg3 ac"),
        );
        let ag_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(a_g))
                .sync_on(&stream)
                .expect("H2D mg3 ag"),
        );
        let h_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg3 h"),
        );
        let op_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg3 op"),
        );
        kern.forward_into(
            &af_dev, &ac_dev, &ag_dev, &h_dev, &op_dev, t_len, d, seqs, w_lane,
        )
        .expect("mg3 fwd");
        let h = h_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg3");
        let (mm, _) = bit_compare(&h, &h_cpu);
        let trips = mm > 0;
        println!(
            "MG3 mlgru fault injection: perturbed_a_f mismatches={mm} {}",
            if trips { "TRIPPED" } else { "NOT TRIPPED" }
        );
        if !trips {
            all_ok = false;
            failures.push("MG3 mlgru fault injection".into());
        }
        outs.push(h);
    }

    // MG4: the FD/band gate (dashi law) — the f64 analytic BPTT adjoint
    // == f64 central differences of J = Σ_t ⟨op_t, r_t⟩ at 1e-6 (the
    // mlgru proptest's own J and tolerances), and the f32 companion +
    // the GPU kernel inside the f32 band (1e-4) + GPU ≡ companion.
    {
        let (t_len, d, seqs, w_lane) = (4usize, 8, 1, 8);
        let n = seqs * t_len * d;
        let mut rng = SplitMix64::new(0xFD6D_u64);
        let draw64 = |rng: &mut SplitMix64| (rng.uniform(-2.0, 4.0)) as f64;
        let af: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let ac: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let ag: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let r: Vec<f64> = (0..n).map(|_| draw64(&mut rng)).collect();
        let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
        let silu = |z: f64| {
            let s = sig(z);
            z * s
        };
        let j = |af: &[f64], ac: &[f64], ag: &[f64]| -> f64 {
            let mut h_prev = vec![0.0f64; d];
            let mut total = 0.0f64;
            for t in 0..t_len {
                for e in 0..d {
                    let f = sig(af[t * d + e]);
                    let c = silu(ac[t * d + e]);
                    let h = f * h_prev[e] + (1.0 - f) * c;
                    total += ag[t * d + e] * sig(h) * r[t * d + e];
                    h_prev[e] = h;
                }
            }
            total
        };
        // the f64 analytic adjoint (the BPTT formula, t-descending)
        let mut h64 = vec![0.0f64; n];
        {
            let mut h_prev = vec![0.0f64; d];
            for t in 0..t_len {
                for e in 0..d {
                    let f = sig(af[t * d + e]);
                    let c = silu(ac[t * d + e]);
                    let h = f * h_prev[e] + (1.0 - f) * c;
                    h64[t * d + e] = h;
                    h_prev[e] = h;
                }
            }
        }
        let mut dh = vec![0.0f64; d];
        let mut carry = vec![0.0f64; d];
        let mut daf64 = vec![0.0f64; n];
        let mut dac64 = vec![0.0f64; n];
        let mut dag64 = vec![0.0f64; n];
        for t in (0..t_len).rev() {
            for e in 0..d {
                let sh = sig(h64[t * d + e]);
                let shp = sh * (1.0 - sh);
                dh[e] = carry[e] + r[t * d + e] * ag[t * d + e] * shp;
            }
            for e in 0..d {
                let f = sig(af[t * d + e]);
                let fp = f * (1.0 - f);
                let s = sig(ac[t * d + e]);
                let c = ac[t * d + e] * s;
                let h_prev = if t == 0 { 0.0 } else { h64[(t - 1) * d + e] };
                daf64[t * d + e] = dh[e] * (h_prev - c) * fp;
                let silu_prime = s * (1.0 + ac[t * d + e] * (1.0 - s));
                dac64[t * d + e] = dh[e] * (1.0 - f) * silu_prime;
                carry[e] = dh[e] * f;
            }
            for e in 0..d {
                dag64[t * d + e] = r[t * d + e] * sig(h64[t * d + e]);
            }
        }
        let hstep = 1e-6f64;
        let mut fd_ok = true;
        let mut fd_fail_sample = String::new();
        for (which, src) in [(0usize, &af), (1, &ac), (2, &ag)] {
            for idx in 0..n {
                let mut p = src.clone();
                let mut m = src.clone();
                p[idx] += hstep;
                m[idx] -= hstep;
                let (jp, jm) = match which {
                    0 => (j(&p, &ac, &ag), j(&af, &ac, &ag)),
                    1 => (j(&af, &p, &ag), j(&af, &ac, &ag)),
                    _ => (j(&af, &ac, &p), j(&af, &ac, &ag)),
                };
                let fd = (jp - jm) / (2.0 * hstep);
                let an = match which {
                    0 => daf64[idx],
                    1 => dac64[idx],
                    _ => dag64[idx],
                };
                if (fd - an).abs() > 1e-6 * (1.0 + an.abs()) {
                    fd_ok = false;
                    if fd_fail_sample.len() < 400 {
                        let t = idx / d;
                        let e = idx % d;
                        fd_fail_sample.push_str(&format!(
                            "  which={which} idx={idx} (t={t},e={e}) fd={fd:.9e} an={an:.9e} diff={:.3e} Jp={jp:.6} Jm={jm:.6}\n",
                            (fd - an).abs(),
                        ));
                    }
                }
            }
        }
        if !fd_fail_sample.is_empty() {
            println!("MG4 fd failures (sample):\n{fd_fail_sample}");
        }
        // the f32 band: the companion AND the GPU kernel vs the f64
        let f32s = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let af32 = f32s(&af);
        let ac32 = f32s(&ac);
        let ag32 = f32s(&ag);
        let r32 = f32s(&r);
        let mut h32 = vec![0.0f32; n];
        let mut op32 = vec![0.0f32; n];
        mlgru_forward_bitexact(t_len, d, &af32, &ac32, &ag32, &mut h32, &mut op32);
        let mut daf_c = vec![0.0f32; n];
        let mut dac_c = vec![0.0f32; n];
        let mut dag_c = vec![0.0f32; n];
        mlgru_backward_bitexact(
            t_len, d, &af32, &ac32, &ag32, &h32, &r32, &mut daf_c, &mut dac_c, &mut dag_c,
        );
        let mut band_ok = true;
        for i in 0..n {
            if (daf_c[i] as f64 - daf64[i]).abs() > 1e-4 * (1.0 + daf64[i].abs()) {
                band_ok = false;
            }
            if (dac_c[i] as f64 - dac64[i]).abs() > 1e-4 * (1.0 + dac64[i].abs()) {
                band_ok = false;
            }
            if (dag_c[i] as f64 - dag64[i]).abs() > 1e-4 * (1.0 + dag64[i].abs()) {
                band_ok = false;
            }
        }
        let af_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(af32))
                .sync_on(&stream)
                .expect("H2D mg4 af"),
        );
        let ac_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(ac32))
                .sync_on(&stream)
                .expect("H2D mg4 ac"),
        );
        let ag_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(ag32))
                .sync_on(&stream)
                .expect("H2D mg4 ag"),
        );
        let do_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(r32))
                .sync_on(&stream)
                .expect("H2D mg4 do"),
        );
        let h_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg4 h"),
        );
        let op_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg4 op"),
        );
        let daf_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg4 daf"),
        );
        let dac_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg4 dac"),
        );
        let dag_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg4 dag"),
        );
        kern.forward_into(
            &af_dev, &ac_dev, &ag_dev, &h_dev, &op_dev, t_len, d, seqs, w_lane,
        )
        .expect("mg4 fwd");
        kern.backward_into(
            &af_dev, &ac_dev, &ag_dev, &h_dev, &do_dev, &daf_dev, &dac_dev, &dag_dev, t_len, d,
            seqs, w_lane,
        )
        .expect("mg4 bwd");
        let hg = h_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg4 h");
        let dafg = daf_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg4 daf");
        let dacg = dac_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg4 dac");
        let dagg = dag_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg4 dag");
        let (mm_f, _) = bit_compare(&dafg, &daf_c);
        let (mm_c, _) = bit_compare(&dacg, &dac_c);
        let (mm_g, _) = bit_compare(&dagg, &dag_c);
        let (mm_h, _) = bit_compare(&hg, &h32);
        let gpu_ok = mm_f == 0 && mm_c == 0 && mm_g == 0 && mm_h == 0;
        let ok = fd_ok && band_ok && gpu_ok;
        println!(
            "MG4 mlgru fd/band T={t_len} d={d}: fd_formula={} f32_band={} gpu_eq_companion={} {}",
            if fd_ok { "PASS" } else { "FAIL" },
            if band_ok { "PASS" } else { "FAIL" },
            if gpu_ok { "PASS" } else { "FAIL" },
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            all_ok = false;
            failures.push("MG4 mlgru fd/band".into());
        }
        outs.push(dafg);
        outs.push(dacg);
        outs.push(dagg);
    }

    // MG5: the libm-seam arm — the GPU kernel vs the PRODUCTION libm
    // MLGRU. The identity boundary (the bitexact construction's
    // ~1.4e-5-class seam vs libm — the whole reason a cutile tinymlm
    // run is a NEW identity). The gate proves the seam is REAL
    // (mismatches > 0 — the comparison is not vacuous) and records its
    // magnitude.
    {
        let (t_len, d, seqs, w_lane) = (4usize, 128, 64, 8);
        let n = seqs * t_len * d;
        let mut rng = SplitMix64::new(0x5EAD_0000u64);
        let a_f: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let a_c: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let a_g: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let mut h_libm = vec![0.0f32; n];
        let mut op_libm = vec![0.0f32; n];
        {
            let m = t_len * d;
            for s in 0..seqs {
                mlgru_forward(
                    t_len,
                    d,
                    &a_f[s * m..(s + 1) * m],
                    &a_c[s * m..(s + 1) * m],
                    &a_g[s * m..(s + 1) * m],
                    &mut h_libm[s * m..(s + 1) * m],
                    &mut op_libm[s * m..(s + 1) * m],
                );
            }
        }
        let af_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(a_f))
                .sync_on(&stream)
                .expect("H2D mg5 af"),
        );
        let ac_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(a_c))
                .sync_on(&stream)
                .expect("H2D mg5 ac"),
        );
        let ag_dev = Arc::new(
            api::copy_host_vec_to_device::<f32>(&Arc::new(a_g))
                .sync_on(&stream)
                .expect("H2D mg5 ag"),
        );
        let h_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg5 h"),
        );
        let op_dev = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg5 op"),
        );
        kern.forward_into(
            &af_dev, &ac_dev, &ag_dev, &h_dev, &op_dev, t_len, d, seqs, w_lane,
        )
        .expect("mg5 fwd");
        let h = h_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg5");
        let op = op_dev
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg5 op");
        let (mm, maxd) = bit_compare(&h, &h_libm);
        let (mm2, maxd2) = bit_compare(&op, &op_libm);
        let seam_real = mm > 0 && mm2 > 0;
        println!(
            "MG5 mlgru libm-seam: mismatches_vs_libm={mm}+{mm2}/{n} max_delta={maxd:.3e}/{maxd2:.3e} — the identity seam is {} (the declared boundary)",
            if seam_real { "REAL" } else { "ABSENT (VACUOUS — FAIL)" }
        );
        if !seam_real {
            all_ok = false;
            failures.push("MG5 mlgru libm-seam (vacuous)".into());
        }
    }

    // MG6: batched ≡ per-seq — the batched launch (seqs=64) vs 64
    // per-seq launches (seqs=1, the M1a wiring's form) must produce
    // bit-identical outputs (the grid decomposition never crosses
    // wires — the wiring's own tripwire).
    {
        let (t_len, d, w_lane) = (4usize, 128, 8);
        let seqs = 64usize;
        let n = seqs * t_len * d;
        let mut rng = SplitMix64::new(0xBA7C_6E5cu64);
        let a_f: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let a_c: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let a_g: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
        let d_op: Vec<f32> = (0..n).map(|_| rng.uniform(-1.0, 2.0)).collect();
        let mut h_cpu = vec![0.0f32; n];
        let mut op_cpu = vec![0.0f32; n];
        {
            let m = t_len * d;
            for s in 0..seqs {
                mlgru_forward_bitexact(
                    t_len,
                    d,
                    &a_f[s * m..(s + 1) * m],
                    &a_c[s * m..(s + 1) * m],
                    &a_g[s * m..(s + 1) * m],
                    &mut h_cpu[s * m..(s + 1) * m],
                    &mut op_cpu[s * m..(s + 1) * m],
                );
            }
        }
        // batched
        let mk_dev = |v: &Vec<f32>| -> Arc<cutile::tensor::Tensor<f32>> {
            Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                    .sync_on(&stream)
                    .expect("H2D mg6"),
            )
        };
        let af_dev = mk_dev(&a_f);
        let ac_dev = mk_dev(&a_c);
        let ag_dev = mk_dev(&a_g);
        let do_dev = mk_dev(&d_op);
        let h_b = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg6 hb"),
        );
        let op_b = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg6 opb"),
        );
        let daf_b = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg6 dafb"),
        );
        let dac_b = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg6 dacb"),
        );
        let dag_b = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("alloc mg6 dagb"),
        );
        kern.forward_into(
            &af_dev, &ac_dev, &ag_dev, &h_b, &op_b, t_len, d, seqs, w_lane,
        )
        .expect("mg6 fwd batched");
        kern.backward_into(
            &af_dev, &ac_dev, &ag_dev, &h_b, &do_dev, &daf_b, &dac_b, &dag_b, t_len, d, seqs,
            w_lane,
        )
        .expect("mg6 bwd batched");
        let h_batched = h_b
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg6 hb");
        let op_batched = op_b
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg6 opb");
        let daf_batched = daf_b
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg6 dafb");
        let dac_batched = dac_b
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg6 dacb");
        let dag_batched = dag_b
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("D2H mg6 dagb");
        // per-seq (the wiring's form)
        let m = t_len * d;
        let mut h_ps = vec![0.0f32; n];
        let mut op_ps = vec![0.0f32; n];
        let mut daf_ps = vec![0.0f32; n];
        let mut dac_ps = vec![0.0f32; n];
        let mut dag_ps = vec![0.0f32; n];
        for s in 0..seqs {
            let sl = |v: &Vec<f32>| v[s * m..(s + 1) * m].to_vec();
            let afs = sl(&a_f);
            let acs = sl(&a_c);
            let ags = sl(&a_g);
            let dos = sl(&d_op);
            let af_d = mk_dev(&afs);
            let ac_d = mk_dev(&acs);
            let ag_d = mk_dev(&ags);
            let do_d = mk_dev(&dos);
            let h_d = Arc::new(
                api::zeros::<f32>(&[m, 1])
                    .sync_on(&stream)
                    .expect("alloc mg6 h"),
            );
            let op_d = Arc::new(
                api::zeros::<f32>(&[m, 1])
                    .sync_on(&stream)
                    .expect("alloc mg6 op"),
            );
            let daf_d = Arc::new(
                api::zeros::<f32>(&[m, 1])
                    .sync_on(&stream)
                    .expect("a mg6 daf"),
            );
            let dac_d = Arc::new(
                api::zeros::<f32>(&[m, 1])
                    .sync_on(&stream)
                    .expect("a mg6 dac"),
            );
            let dag_d = Arc::new(
                api::zeros::<f32>(&[m, 1])
                    .sync_on(&stream)
                    .expect("a mg6 dag"),
            );
            kern.forward_into(&af_d, &ac_d, &ag_d, &h_d, &op_d, t_len, d, 1, w_lane)
                .expect("mg6 fwd ps");
            kern.backward_into(
                &af_d, &ac_d, &ag_d, &h_d, &do_d, &daf_d, &dac_d, &dag_d, t_len, d, 1, w_lane,
            )
            .expect("mg6 bwd ps");
            h_ps[s * m..(s + 1) * m].copy_from_slice(
                &h_d.clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H mg6 h"),
            );
            op_ps[s * m..(s + 1) * m].copy_from_slice(
                &op_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H mg6 op"),
            );
            daf_ps[s * m..(s + 1) * m].copy_from_slice(
                &daf_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H mg6 daf"),
            );
            dac_ps[s * m..(s + 1) * m].copy_from_slice(
                &dac_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H mg6 dac"),
            );
            dag_ps[s * m..(s + 1) * m].copy_from_slice(
                &dag_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H mg6 dag"),
            );
        }
        let (mm1, _) = bit_compare(&h_batched, &h_ps);
        let (mm2, _) = bit_compare(&op_batched, &op_ps);
        let (mm3, _) = bit_compare(&daf_batched, &daf_ps);
        let (mm4, _) = bit_compare(&dac_batched, &dac_ps);
        let (mm5, _) = bit_compare(&dag_batched, &dag_ps);
        let ok = mm1 == 0 && mm2 == 0 && mm3 == 0 && mm4 == 0 && mm5 == 0;
        println!(
            "MG6 mlgru batched_vs_perseq: mismatches={mm1}+{mm2}+{mm3}+{mm4}+{mm5} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            all_ok = false;
            failures.push("MG6 mlgru batched_vs_perseq".into());
        }
        outs.push(h_batched);
        outs.push(op_batched);
        outs.push(daf_batched);
        outs.push(dac_batched);
        outs.push(dag_batched);
    }

    println!("MG mlgru verdict: {}", if all_ok { "PASS" } else { "FAIL" });
    if !all_ok {
        failures.push("MG mlgru class".into());
    }
    let g20 = hash_outs(&outs);
    println!("G20 mlgru gpu-output fingerprint: 0x{g20:016x}");

    // ---- the mixer-window A/B bench (the recovery verdict) ----
    // (a) the CPU companion window: 64 per-seq fwd+bwd (the OFF arm's
    //     own mixer class); (b) the GPU BATCHED window: one launch each
    //     (the M1b bridge's ceiling); (c) the GPU PER-SEQ window (the
    //     M1a wiring's form: transfers + launches + syncs per seq);
    // (d) the scan profile: T=4 vs T=64 at matched element counts —
    //     the t-chain's marginal cost, the throughput-floor question.
    println!("== M1a mixer-window bench ==");
    let (t_len, d, seqs, w_lane) = (4usize, 128, 64, 8);
    let n = seqs * t_len * d;
    let m = t_len * d;
    let mut rng = SplitMix64::new(0xB3C0_4417u64);
    let a_f: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
    let a_c: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
    let a_g: Vec<f32> = (0..n).map(|_| rng.uniform(-4.0, 8.0)).collect();
    let d_op: Vec<f32> = (0..n).map(|_| rng.uniform(-1.0, 2.0)).collect();

    // warm (JIT compile outside the timing)
    {
        let mk_dev = |v: &Vec<f32>| -> Arc<cutile::tensor::Tensor<f32>> {
            Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                    .sync_on(&stream)
                    .expect("H2D warm"),
            )
        };
        let af_d = mk_dev(&a_f);
        let ac_d = mk_dev(&a_c);
        let ag_d = mk_dev(&a_g);
        let do_d = mk_dev(&d_op);
        let h_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a warm h"),
        );
        let op_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a warm op"),
        );
        let daf_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a warm daf"),
        );
        let dac_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a warm dac"),
        );
        let dag_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a warm dag"),
        );
        kern.forward_into(&af_d, &ac_d, &ag_d, &h_d, &op_d, t_len, d, seqs, w_lane)
            .expect("warm fwd");
        kern.backward_into(
            &af_d, &ac_d, &ag_d, &h_d, &do_d, &daf_d, &dac_d, &dag_d, t_len, d, seqs, w_lane,
        )
        .expect("warm bwd");
    }

    const REPS: usize = 50;
    // (a) CPU companion, per-seq (the OFF arm's mixer window)
    {
        let mut total = 0.0f64;
        let mut h = vec![0.0f32; m];
        let mut op = vec![0.0f32; m];
        let mut daf = vec![0.0f32; m];
        let mut dac = vec![0.0f32; m];
        let mut dag = vec![0.0f32; m];
        for _ in 0..REPS {
            let t0 = Instant::now();
            for s in 0..seqs {
                mlgru_forward_bitexact(
                    t_len,
                    d,
                    &a_f[s * m..(s + 1) * m],
                    &a_c[s * m..(s + 1) * m],
                    &a_g[s * m..(s + 1) * m],
                    &mut h,
                    &mut op,
                );
                mlgru_backward_bitexact(
                    t_len,
                    d,
                    &a_f[s * m..(s + 1) * m],
                    &a_c[s * m..(s + 1) * m],
                    &a_g[s * m..(s + 1) * m],
                    &h,
                    &d_op[s * m..(s + 1) * m],
                    &mut daf,
                    &mut dac,
                    &mut dag,
                );
            }
            total += t0.elapsed().as_secs_f64();
        }
        println!(
            "BENCH-a cpu companion window (per-seq, {seqs} seqs fwd+bwd): {:.3} ms/window",
            total / REPS as f64 * 1e3
        );
    }
    // (b) GPU batched (one launch each)
    {
        let mk_dev = |v: &Vec<f32>| -> Arc<cutile::tensor::Tensor<f32>> {
            Arc::new(
                api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                    .sync_on(&stream)
                    .expect("H2D bench"),
            )
        };
        let af_d = mk_dev(&a_f);
        let ac_d = mk_dev(&a_c);
        let ag_d = mk_dev(&a_g);
        let do_d = mk_dev(&d_op);
        let h_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a bench h"),
        );
        let op_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a bench op"),
        );
        let daf_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a bench daf"),
        );
        let dac_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a bench dac"),
        );
        let dag_d = Arc::new(
            api::zeros::<f32>(&[n, 1])
                .sync_on(&stream)
                .expect("a bench dag"),
        );
        let mut total = 0.0f64;
        for _ in 0..REPS {
            let t0 = Instant::now();
            kern.forward_into(&af_d, &ac_d, &ag_d, &h_d, &op_d, t_len, d, seqs, w_lane)
                .expect("bench fwd");
            kern.backward_into(
                &af_d, &ac_d, &ag_d, &h_d, &do_d, &daf_d, &dac_d, &dag_d, t_len, d, seqs, w_lane,
            )
            .expect("bench bwd");
            total += t0.elapsed().as_secs_f64();
        }
        println!(
            "BENCH-b gpu batched window (1+1 launches, launch+sync wall): {:.3} ms/window",
            total / REPS as f64 * 1e3
        );
    }
    // (c) GPU per-seq (the M1a wiring's form: transfers + syncs included)
    {
        let mut total = 0.0f64;
        for _ in 0..REPS {
            let t0 = Instant::now();
            for s in 0..seqs {
                let sl = |v: &Vec<f32>| v[s * m..(s + 1) * m].to_vec();
                let af_d = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(sl(&a_f)))
                        .sync_on(&stream)
                        .expect("H2D c af"),
                );
                let ac_d = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(sl(&a_c)))
                        .sync_on(&stream)
                        .expect("H2D c ac"),
                );
                let ag_d = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(sl(&a_g)))
                        .sync_on(&stream)
                        .expect("H2D c ag"),
                );
                let do_d = Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(sl(&d_op)))
                        .sync_on(&stream)
                        .expect("H2D c do"),
                );
                let h_d = Arc::new(api::zeros::<f32>(&[m, 1]).sync_on(&stream).expect("a c h"));
                let op_d = Arc::new(api::zeros::<f32>(&[m, 1]).sync_on(&stream).expect("a c op"));
                let daf_d = Arc::new(
                    api::zeros::<f32>(&[m, 1])
                        .sync_on(&stream)
                        .expect("a c daf"),
                );
                let dac_d = Arc::new(
                    api::zeros::<f32>(&[m, 1])
                        .sync_on(&stream)
                        .expect("a c dac"),
                );
                let dag_d = Arc::new(
                    api::zeros::<f32>(&[m, 1])
                        .sync_on(&stream)
                        .expect("a c dag"),
                );
                kern.forward_into(&af_d, &ac_d, &ag_d, &h_d, &op_d, t_len, d, 1, w_lane)
                    .expect("c fwd");
                let _ = op_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H c op");
                kern.backward_into(
                    &af_d, &ac_d, &ag_d, &h_d, &do_d, &daf_d, &dac_d, &dag_d, t_len, d, 1, w_lane,
                )
                .expect("c bwd");
                let _ = daf_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H c daf");
                let _ = dac_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H c dac");
                let _ = dag_d
                    .clone()
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("D2H c dag");
            }
            total += t0.elapsed().as_secs_f64();
        }
        println!(
            "BENCH-c gpu per-seq window (the M1a wiring form: xfers+launches+syncs): {:.3} ms/window",
            total / REPS as f64 * 1e3
        );
    }
    // (d) the scan profile: T=4 vs T=64 at matched element counts
    {
        for (t2, s2, tag) in [(4usize, 64usize, "T=4"), (64, 4, "T=64")] {
            let n2 = s2 * t2 * d;
            let mut rng2 = SplitMix64::new(0x5CA4_0000u64 ^ ((t2 as u64) << 8));
            let a_f2: Vec<f32> = (0..n2).map(|_| rng2.uniform(-4.0, 8.0)).collect();
            let a_c2: Vec<f32> = (0..n2).map(|_| rng2.uniform(-4.0, 8.0)).collect();
            let a_g2: Vec<f32> = (0..n2).map(|_| rng2.uniform(-4.0, 8.0)).collect();
            let mk_dev = |v: &Vec<f32>| -> Arc<cutile::tensor::Tensor<f32>> {
                Arc::new(
                    api::copy_host_vec_to_device::<f32>(&Arc::new(v.clone()))
                        .sync_on(&stream)
                        .expect("H2D d"),
                )
            };
            let af_d = mk_dev(&a_f2);
            let ac_d = mk_dev(&a_c2);
            let ag_d = mk_dev(&a_g2);
            let h_d = Arc::new(api::zeros::<f32>(&[n2, 1]).sync_on(&stream).expect("a d h"));
            let op_d = Arc::new(
                api::zeros::<f32>(&[n2, 1])
                    .sync_on(&stream)
                    .expect("a d op"),
            );
            kern.forward_into(&af_d, &ac_d, &ag_d, &h_d, &op_d, t2, d, s2, w_lane)
                .expect("d warm fwd");
            let mut total = 0.0f64;
            for _ in 0..REPS {
                let t0 = Instant::now();
                kern.forward_into(&af_d, &ac_d, &ag_d, &h_d, &op_d, t2, d, s2, w_lane)
                    .expect("d fwd");
                total += t0.elapsed().as_secs_f64();
            }
            println!(
                "BENCH-d scan profile {tag} (seqs={s2}, {n2} elems, batched fwd launch+sync): {:.3} ms",
                total / REPS as f64 * 1e3
            );
        }
    }

    println!("== verdict: {} failure(s) ==", failures.len());
    for f in &failures {
        println!("  FAIL: {f}");
    }
    if failures.is_empty() {
        println!("ALL MG GATES PASS");
    }
    std::process::exit(if failures.is_empty() { 0 } else { 1 });
}
