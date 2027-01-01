//! # dashi-train — the data-parallel training step
//!
//! The determinism contract, end to end: with a fixed seed, a fixed world
//! size and a fixed data sharding, every rank executes the same op sequence
//! and holds bit-identical parameters after every step. The collective is
//! the org's tp-ring crate (git dep, org #7) — the reduction order is the
//! schedule (bit-exact vs `ring_reference`), so cross-rank timing perturbs
//! WHEN bytes move, never WHAT the sum is.
//!
//! N is part of the experiment's identity: changing the world size changes
//! the reduction order (hence the rounding), so an experiment records its
//! world size and never compares bit-patterns across world sizes.

use dashi_kernel_api::{GradientCombine, KernelError, Optimizer};
use tp_ring::driver::{RingCtx, RingWire};
use tp_ring::schedule::RingConfig;

/// One data-parallel training step: combine local gradients across ranks
/// (after this, every rank holds the same bit-pattern), then apply the
/// optimizer locally.
pub fn dp_step(
    params: &mut [f32],
    local_grads: &mut [f32],
    combine: &mut dyn GradientCombine,
    opt: &mut dyn Optimizer,
) -> Result<(), KernelError> {
    if params.len() != local_grads.len() {
        return Err(KernelError::Shape {
            expected: params.len(),
            got: local_grads.len(),
        });
    }
    combine.combine(local_grads)?;
    opt.step(params, local_grads)
}

/// One rank's tp-ring allreduce as a [`GradientCombine`] — the same bridge
/// pattern as tempura's `RingAllReduce<S: RingWire>`, re-chunked per call
/// under the config's wire capacity.
pub struct RingCombine<W: RingWire> {
    wire: W,
    cfg: RingConfig,
    ctx: RingCtx,
}

impl<W: RingWire> RingCombine<W> {
    pub fn new(wire: W, cfg: RingConfig) -> Self {
        RingCombine {
            wire,
            cfg,
            ctx: RingCtx::default(),
        }
    }
}

impl<W: RingWire> GradientCombine for RingCombine<W> {
    fn combine(&mut self, grads: &mut [f32]) -> Result<(), KernelError> {
        let mut cfg = self.cfg.clone();
        cfg.elems = grads.len();
        cfg.validate();
        self.wire
            .copy_in(grads)
            .map_err(|e| KernelError::Transport(e.0))?;
        tp_ring::driver::run_allreduce(&mut self.wire, &cfg, &mut self.ctx)
            .map_err(|e| KernelError::Transport(e.0))?;
        self.wire
            .copy_out(grads)
            .map_err(|e| KernelError::Transport(e.0))?;
        Ok(())
    }
}

/// Single-node mode: no combination, the local gradients ARE the global
/// gradients. Kept explicit so the single-node rig runs the same `dp_step`
/// code path as the cluster.
pub struct LocalCombine;

impl GradientCombine for LocalCombine {
    fn combine(&mut self, _grads: &mut [f32]) -> Result<(), KernelError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashi_opt::AdamW;

    #[test]
    fn dp_step_single_rank_matches_direct_optimization() {
        let mut combined_opt = AdamW::new(2, 0.1, 0.9, 0.999, 1e-8, 0.0);
        let mut direct_opt = AdamW::new(2, 0.1, 0.9, 0.999, 1e-8, 0.0);
        let mut p_combined = vec![1.0f32, -1.0];
        let mut p_direct = p_combined.clone();
        let mut g = vec![0.5f32, -0.5];
        dp_step(
            &mut p_combined,
            &mut g,
            &mut LocalCombine,
            &mut combined_opt,
        )
        .unwrap();
        direct_opt.step(&mut p_direct, &g).unwrap();
        for (a, b) in p_combined.iter().zip(&p_direct) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// The cluster contract in miniature, in-process: N ranks run dp_step
    /// over the real ring driver (mem transport). Gates:
    /// (a) every rank's combined gradients are bit-equal to
    ///     `ring_reference` (the order-faithful spec),
    /// (b) all ranks' parameters are bit-identical after the step,
    /// (c) each rank's parameters are bit-equal to a local AdamW run on the
    ///     reference gradients (the optimizer consumed the ring-exact sums).
    #[test]
    fn dp_step_ring_bit_exact_vs_reference_and_across_ranks() {
        for world in [2u32, 3] {
            let elems = 33usize;
            let seg_elems = 7usize;
            let slots = 4usize;
            let mem = tp_ring::mem::MemWorld::new(world as usize, elems, seg_elems, slots);

            let inputs: Vec<Vec<f32>> = (0..world as usize)
                .map(|r| {
                    let mut rng = dashi_data::SplitMix64::new(0xBEEF ^ (r as u64));
                    (0..elems).map(|_| rng.uniform(-1.0, 2.0)).collect()
                })
                .collect();
            let expected = tp_ring::reference::ring_reference(&inputs);
            let start = vec![0.25f32; elems];

            let ranks: Vec<_> = (0..world as usize)
                .map(|r| {
                    (
                        mem.wire(r as u32),
                        start.clone(),
                        inputs[r].clone(),
                        AdamW::new(elems, 0.01, 0.9, 0.999, 1e-8, 0.01),
                    )
                })
                .collect();

            let results: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = ranks
                    .into_iter()
                    .enumerate()
                    .map(|(r, (wire, mut params, mut grads, mut opt))| {
                        let cfg = RingConfig {
                            rank: r as u32,
                            world,
                            elems,
                            seg_elems,
                            slots,
                        };
                        s.spawn(move || {
                            let mut combine = RingCombine::new(wire, cfg);
                            dp_step(&mut params, &mut grads, &mut combine, &mut opt).unwrap();
                            (params, grads)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            // (a) gradients bit-equal to the order-faithful reference.
            for (r, (_, grads)) in results.iter().enumerate() {
                assert_eq!(
                    grads, &expected[r],
                    "world {world} rank {r}: grads vs reference"
                );
            }
            // (b) parameters bit-identical across ranks.
            for (r, (params, _)) in results.iter().enumerate() {
                for (a, b) in params.iter().zip(&results[0].0) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "world {world} rank {r}: params diverged"
                    );
                }
            }
            // (c) the optimizer consumed exactly the reference gradients.
            let mut p_mirror = start.clone();
            let mut opt_mirror = AdamW::new(elems, 0.01, 0.9, 0.999, 1e-8, 0.01);
            opt_mirror.step(&mut p_mirror, &expected[0]).unwrap();
            for (a, b) in results[0].0.iter().zip(&p_mirror) {
                assert_eq!(a.to_bits(), b.to_bits(), "world {world}: params vs mirror");
            }
        }
    }
}
