//! The minimal model surface the experiment harness drives.
//!
//! Both end-to-end models implement this: a next-token LM over the flat
//! [`crate::param_store::ParamStore`] whose gradient vector lines up with
//! the manifest — exactly what `dp_step` + AdamW consume, with no
//! repacking. The trait keeps the experiment code (datasets, batching,
//! eval, chronology) model-agnostic; adding an architecture is a new
//! `impl`, not a new harness.

/// A next-token LM driven by the rig.
pub trait Lm {
    /// Logits for the full sequence, row-major `[T][vocab]`.
    fn forward(&self, tokens: &[u32]) -> Vec<f32>;

    /// One forward, both outputs: the mean next-token loss and the flat
    /// gradients w.r.t. `d_loss · loss`, aligned with the ParamStore
    /// manifest.
    fn loss_and_backward(&self, tokens: &[u32], d_loss: f32) -> (f32, Vec<f32>);

    fn param_count(&self) -> usize;

    /// The flat parameter vector (the checkpoint-stream path).
    fn params_data(&self) -> &[f32];

    /// The flat parameter vector, mutable for `dp_step`.
    fn params_data_mut(&mut self) -> &mut [f32];

    /// The production offload's routing seam (dashi #4 rung 3.5, behind
    /// `cutile`): the experiment harness recovers the concrete model from
    /// the boxed trait object to route the ternary batch step through
    /// the GPU — `batch_step` borrows the model shared; every other
    /// operation stays on the trait. Absent without the feature: the
    /// CPU-only build sees the trait exactly as before.
    #[cfg(feature = "cutile")]
    fn as_any(&self) -> &dyn std::any::Any;
}

use crate::tiny::TinyModel;
use crate::tinymlm::TinyMLM;

impl Lm for TinyModel {
    fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        TinyModel::forward(self, tokens)
    }

    fn loss_and_backward(&self, tokens: &[u32], d_loss: f32) -> (f32, Vec<f32>) {
        TinyModel::loss_and_backward(self, tokens, d_loss)
    }

    fn param_count(&self) -> usize {
        self.params.param_count()
    }

    fn params_data(&self) -> &[f32] {
        self.params.data()
    }

    fn params_data_mut(&mut self) -> &mut [f32] {
        self.params.data_mut()
    }

    #[cfg(feature = "cutile")]
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Lm for TinyMLM {
    fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        TinyMLM::forward(self, tokens)
    }

    fn loss_and_backward(&self, tokens: &[u32], d_loss: f32) -> (f32, Vec<f32>) {
        TinyMLM::loss_and_backward(self, tokens, d_loss)
    }

    fn param_count(&self) -> usize {
        self.params.param_count()
    }

    fn params_data(&self) -> &[f32] {
        self.params.data()
    }

    fn params_data_mut(&mut self) -> &mut [f32] {
        self.params.data_mut()
    }

    #[cfg(feature = "cutile")]
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
