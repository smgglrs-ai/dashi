//! The silu-glu wedge reproducer (dashi #4, the silu-glu rung): isolates
//! the probe's GL arms from the full battery to bisect the deterministic
//! driver-side livelock first seen at (n=131072, W=16, draw=stress) — the
//! spin sits inside libcuda's sync path (RIP-sampled), the GPU idle: the
//! stream-completion class of the platform's recorded livelock family.
//! Stage markers on STDERR (unbuffered) make the wedge point exact.
//! NOT a gate — a diagnostic.

use std::sync::Arc;

use cuda_core::Device;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use dashi_data::SplitMix64;
use dashi_kernels::cutile_rung4::{
    silu_glu_backward_bitexact, silu_glu_forward_bitexact, CutileRung4,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(131072);
    let sweep = args.get(1).map(|s| s == "sweep").unwrap_or(false);
    let combos: Vec<(usize, String)> = if sweep {
        let mut v = Vec::new();
        for draw in ["realistic", "stress"] {
            for w in [8usize, 16, 32] {
                v.push((w, draw.to_string()));
            }
        }
        v
    } else {
        vec![(
            args.get(1).and_then(|a| a.parse().ok()).unwrap_or(16),
            args.get(2)
                .map(|s| s.as_str())
                .unwrap_or("stress")
                .to_string(),
        )]
    };
    for (w_lane, draw) in &combos {
        eprintln!("==== arm n={n} W={w_lane} draw={draw} ====");
        run_arm(n, *w_lane, draw);
    }
    eprintln!("wedge-probe sweep COMPLETE");
}

fn run_arm(n: usize, w_lane: usize, draw: &str) {
    eprintln!("wedge-probe: n={n} W={w_lane} draw={draw}");

    let seed = 0x61C_0000u64 ^ ((n as u64) << 20) ^ (w_lane as u64) ^ (draw.len() as u64);
    let bound = if draw == "stress" { 80.0 } else { 3.0 };
    let dbound = if draw == "stress" { 1e6 } else { 1.0 };
    let mut rng = SplitMix64::new(seed);
    eprintln!("drawing...");
    // the two-sided (lo, SPAN) idiom — matches the battery's fixed draws
    let g: Vec<f32> = (0..n).map(|_| rng.uniform(-bound, 2.0 * bound)).collect();
    let u: Vec<f32> = (0..n).map(|_| rng.uniform(-bound, 2.0 * bound)).collect();
    let d_out: Vec<f32> = (0..n).map(|_| rng.uniform(-dbound, 2.0 * dbound)).collect();
    let mut gu = vec![0.0f32; 2 * n];
    gu[..n].copy_from_slice(&g);
    gu[n..].copy_from_slice(&u);

    let device = Device::new(0).expect("no CUDA device");
    let ctx = device.primary_context().expect("primary ctx");
    let stream = ctx.new_stream().expect("stream");
    let rung4 = CutileRung4::from_stream(stream.clone());

    // GL1: the forward
    eprintln!("companion fwd...");
    let mut h_cpu = vec![0.0f32; n];
    silu_glu_forward_bitexact(&g, &u, &mut h_cpu);
    eprintln!("H2D gu...");
    let gu_dev = Arc::new(
        api::copy_host_vec_to_device::<f32>(&Arc::new(gu))
            .sync_on(&stream)
            .expect("H2D gu"),
    );
    eprintln!("alloc h...");
    let h_dev = Arc::new(api::zeros::<f32>(&[n]).sync_on(&stream).expect("alloc h"));
    eprintln!("fwd launch 1...");
    rung4
        .silu_glu_forward_wide_into(&h_dev, &gu_dev, n, w_lane)
        .expect("fwd 1");
    eprintln!("fwd D2H 1...");
    let h1 = h_dev
        .clone()
        .to_host_vec()
        .sync_on(&stream)
        .expect("D2H h 1");
    eprintln!("fwd launch 2...");
    rung4
        .silu_glu_forward_wide_into(&h_dev, &gu_dev, n, w_lane)
        .expect("fwd 2");
    eprintln!("fwd D2H 2...");
    let _h2 = h_dev
        .clone()
        .to_host_vec()
        .sync_on(&stream)
        .expect("D2H h 2");
    let mut mm = 0usize;
    for (a, b) in h1.iter().zip(h_cpu.iter()) {
        if a.to_bits() != b.to_bits() {
            mm += 1;
        }
    }
    eprintln!("GL1 result: mismatches={mm}");

    // GL2: the backward
    eprintln!("companion bwd...");
    let mut dg_cpu = vec![0.0f32; n];
    let mut du_cpu = vec![0.0f32; n];
    silu_glu_backward_bitexact(&g, &u, &d_out, &mut dg_cpu, &mut du_cpu);
    eprintln!("H2D d_out...");
    let do_dev = Arc::new(
        api::copy_host_vec_to_device::<f32>(&Arc::new(d_out))
            .sync_on(&stream)
            .expect("H2D do"),
    );
    eprintln!("alloc dgu...");
    let dgu_dev = Arc::new(
        api::zeros::<f32>(&[2 * n])
            .sync_on(&stream)
            .expect("alloc dgu"),
    );
    eprintln!("bwd launch 1...");
    rung4
        .silu_glu_backward_wide_into(&dgu_dev, &gu_dev, &do_dev, n, w_lane)
        .expect("bwd 1");
    eprintln!("bwd D2H 1...");
    let dgu1 = dgu_dev
        .clone()
        .to_host_vec()
        .sync_on(&stream)
        .expect("D2H dgu 1");
    eprintln!("bwd launch 2...");
    rung4
        .silu_glu_backward_wide_into(&dgu_dev, &gu_dev, &do_dev, n, w_lane)
        .expect("bwd 2");
    eprintln!("bwd D2H 2...");
    let _dgu2 = dgu_dev
        .clone()
        .to_host_vec()
        .sync_on(&stream)
        .expect("D2H dgu 2");
    let mut mmg = 0usize;
    let mut mmu = 0usize;
    for (a, b) in dgu1[..n].iter().zip(dg_cpu.iter()) {
        if a.to_bits() != b.to_bits() {
            mmg += 1;
        }
    }
    for (a, b) in dgu1[n..].iter().zip(du_cpu.iter()) {
        if a.to_bits() != b.to_bits() {
            mmu += 1;
        }
    }
    eprintln!("GL2 result: mismatches={mmg}+{mmu}");
}
