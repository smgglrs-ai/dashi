//! The training loop: forward → backward → `dp_step`.
//!
//! The model's flat [`ParamStore`] is what makes this compose: the whole
//! parameter vector IS the `params` slice `dp_step` consumes, and the flat
//! gradient vector `backward` produces IS the `grads` slice — no repacking
//! between the model view and the optimizer view, and the single-node rig
//! runs the same `dp_step` code path the cluster will (with
//! [`LocalCombine`] standing in for the ring).

use dashi_kernel_api::{GradientCombine, KernelError, Optimizer};
use dashi_opt::AdamW;
use dashi_train::{dp_step, LocalCombine};

use crate::tiny::TinyModel;

/// AdamW hyperparameters for [`train`].
#[derive(Debug, Clone, Copy)]
pub struct TrainParams {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

/// One training step: forward + backward (one forward pass total), then
/// `dp_step` — combine the local gradients, apply the optimizer. Returns the
/// loss measured BEFORE the update.
pub fn train_step(
    model: &mut TinyModel,
    tokens: &[u32],
    combine: &mut dyn GradientCombine,
    opt: &mut dyn Optimizer,
) -> Result<f32, KernelError> {
    let (loss, mut grads) = model.loss_and_backward(tokens, 1.0);
    let mut params = model.params.data_mut();
    dp_step(&mut params, &mut grads, combine, opt)?;
    Ok(loss)
}

/// The training driver: builds the model from `config`, runs `steps` steps,
/// returns the per-step loss chronology (each entry is the loss measured
/// before that step's update — the record the fossil-record program reads).
///
/// Batch schedule (fixed, part of the experiment's identity): step `s` trains
/// on `corpus[s % corpus.len()]`.
pub fn train(config: crate::tiny::TinyConfig, corpus: &[Vec<u32>], steps: usize, tp: &TrainParams) -> Vec<f32> {
    assert!(!corpus.is_empty(), "train needs a non-empty corpus");
    let mut model = TinyModel::new(config);
    let mut opt = AdamW::new(
        model.params.param_count(),
        tp.lr,
        tp.beta1,
        tp.beta2,
        tp.eps,
        tp.weight_decay,
    );
    let mut combine = LocalCombine;
    let mut losses = Vec::with_capacity(steps);
    for step in 0..steps {
        let batch = &corpus[step % corpus.len()];
        losses.push(train_step(&mut model, batch, &mut combine, &mut opt).expect("dp_step failed"));
    }
    losses
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiny::{TinyConfig, TinyModel};
    use dashi_data::SplitMix64;
    use dashi_opt::AdamW;

    fn smoke_config() -> TinyConfig {
        TinyConfig {
            vocab: 16,
            d_model: 32,
            n_heads: 2,
            n_layers: 2,
            d_ff: 64,
            max_seq: 64,
            seed: 0xD5_5EED,
        }
    }

    /// A deterministic toy corpus: one repeating 16-token pattern drawn from
    /// SplitMix64 (all ids < vocab, positions disambiguated by attention).
    fn smoke_corpus() -> Vec<Vec<u32>> {
        let mut rng = SplitMix64::new(0x5EED_1);
        let pattern: Vec<u32> = (0..16).map(|_| (rng.next_u64() % 16) as u32).collect();
        vec![pattern]
    }

    fn smoke_params() -> TrainParams {
        TrainParams { lr: 1e-2, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0 }
    }

    #[test]
    fn training_smoke_loss_drops_below_sixty_percent() {
        // Measured (seed 0xD5_5EED / 0x5EED_1, lr 1e-2, 100 steps): initial
        // 2.7928822 → final 0.001611626 — the repeating pattern is memorized.
        let losses = train(smoke_config(), &smoke_corpus(), 100, &smoke_params());
        assert_eq!(losses.len(), 100);
        let (first, last) = (losses[0], *losses.last().unwrap());
        assert!(first.is_finite() && last.is_finite());
        assert!(last < 0.6 * first, "initial {first}, final {last}");
        println!("smoke: initial {first}, final {last}");
    }

    /// The determinism gate: the FULL training run twice from the same
    /// seed/config — every per-step loss bit-identical, every parameter
    /// bit-identical at every step.
    #[test]
    fn full_training_bit_deterministic_every_step() {
        let run = || {
            let mut model = TinyModel::new(smoke_config());
            let mut opt = AdamW::new(model.params.param_count(), 1e-2, 0.9, 0.999, 1e-8, 0.0);
            let mut combine = LocalCombine;
            let corpus = smoke_corpus();
            let mut losses = Vec::new();
            let mut param_bits = Vec::new();
            for step in 0..100 {
                losses.push(train_step(&mut model, &corpus[step % corpus.len()], &mut combine, &mut opt).unwrap());
                param_bits.push(model.params.data().iter().map(|x| x.to_bits()).collect::<Vec<u32>>());
            }
            (losses, param_bits)
        };
        let (losses_a, params_a) = run();
        let (losses_b, params_b) = run();
        for step in 0..100 {
            assert_eq!(
                losses_a[step].to_bits(),
                losses_b[step].to_bits(),
                "loss diverged at step {step}"
            );
            assert_eq!(params_a[step], params_b[step], "params diverged at step {step}");
        }
    }

    /// train_step must consume the dp_step path: with LocalCombine the
    /// result matches a direct AdamW step on the same gradients.
    #[test]
    fn train_step_matches_direct_adamw() {
        let tokens = smoke_corpus().into_iter().next().unwrap();
        let model_a = TinyModel::new(smoke_config());
        let (_, grads) = model_a.loss_and_backward(&tokens, 1.0);
        let mut params_mirror = model_a.params.data().to_vec();
        let mut opt_mirror = AdamW::new(params_mirror.len(), 1e-2, 0.9, 0.999, 1e-8, 0.01);
        let mut model_b = TinyModel::new(smoke_config());
        assert_eq!(model_a.params.data(), model_b.params.data());
        let mut opt = AdamW::new(model_b.params.param_count(), 1e-2, 0.9, 0.999, 1e-8, 0.01);
        let mut combine = LocalCombine;
        let loss = train_step(&mut model_b, &tokens, &mut combine, &mut opt).unwrap();
        opt_mirror.step(&mut params_mirror, &grads).unwrap();
        assert!(loss.is_finite());
        for (a, b) in model_b.params.data().iter().zip(&params_mirror) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
