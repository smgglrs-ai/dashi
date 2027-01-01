//! # dashi-exp — the science experiments
//!
//! [`grokking`] is the first experiment: the canonical phase transition
//! (Power et al. 2022) on `(a, b) → (a + b) mod p`, with the full
//! trajectory recorded as a deterministic chronology — every eval point a
//! pure function of the recorded seeds. Since the DSHK v2 port the run
//! also writes the resume-grade store (sidecar + dense + resume
//! checkpoints), and a run can be continued or BRANCHED from any
//! resume checkpoint ([`branch`]).

pub mod branch;
pub mod curv;
pub mod fourier;
pub mod gguf_export;
pub mod grokking;
pub mod inspect;
pub mod svd;
pub mod wnorm;

#[cfg(test)]
pub(crate) mod test_util {
    use std::path::{Path, PathBuf};

    use crate::grokking::GrokConfig;

    /// The house scratch convention: /tmp/opencode when present, the
    /// platform temp dir otherwise; removed best-effort by each test.
    pub(crate) fn scratch_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-exp-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The demo-class segment config: mod-13, B=8, d16/l1/ff32 — the
    /// smoke-scale shape the resume/branch gates run at. `wd` is the
    /// branch variable.
    pub(crate) fn demo_cfg(steps: usize, wd: f32) -> GrokConfig {
        GrokConfig {
            p: 13,
            train_frac: 0.4,
            split_seed: 0x5EED_5411,
            batch_seed: 0xBA7C_E5,
            model_seed: 0x900D,
            batch: 8,
            steps,
            eval_every: 10,
            checkpoint_every: 10,
            resume_every: 20,
            eval_train_pairs: 20,
            eval_val_pairs: 20,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            lr: 1e-2,
            lr_schedule: Default::default(),
            lr_min: 1e-8,
            warmup_steps: 0,
            halve_every: 10,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: wd,
            ..GrokConfig::default()
        }
    }

    /// `<stem>-store/run-<seed>` — where a run's v2 artifacts live.
    pub(crate) fn store_dir_of(stem: &Path, cfg: &GrokConfig) -> PathBuf {
        PathBuf::from(format!("{}-store", stem.to_string_lossy()))
            .join(format!("run-{}", cfg.model_seed))
    }
}
