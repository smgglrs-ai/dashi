//! The training loop: forward → backward → `dp_step`.
//!
//! The model's flat [`ParamStore`] is what makes this compose: the whole
//! parameter vector IS the `params` slice `dp_step` consumes, and the flat
//! gradient vector `backward` produces IS the `grads` slice — no repacking
//! between the model view and the optimizer view, and the single-node rig
//! runs the same `dp_step` code path the cluster will (with
//! [`LocalCombine`] standing in for the ring).

use std::fmt;
use std::path::{Path, PathBuf};

use dashi_data::fingerprint::fnv1a64;
use dashi_kernel_api::{GradientCombine, KernelError, Optimizer};
use dashi_opt::AdamW;
use dashi_train::{dp_step, LocalCombine};

use crate::checkpoint::{
    Checkpoint, CheckpointError, CheckpointSchedule, ChronologyError, ChronologyLog, ChronRef,
};
use crate::chronology::{LossChronology, StepRecord};
use crate::manifest::{corpus_hash, ManifestError, RunManifest};
use crate::tiny::{TinyConfig, TinyModel};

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

/// The captured outcome of an instrumented training run: the segment's loss
/// chronology (the fossil record) and every checkpoint written per the
/// schedule, in save order.
#[derive(Debug)]
pub struct TrainingRun {
    pub chronology: LossChronology,
    pub checkpoint_paths: Vec<PathBuf>,
}

/// Failures of the capture driver: corpus/batcher misconfiguration, a window
/// that cannot fit the model's context, or a checkpoint/log/manifest write
/// that failed.
#[derive(Debug)]
pub enum CaptureError {
    Corpus(dashi_data::corpus::CorpusError),
    SequenceLongerThanMaxSeq { seq_len: usize, max_seq: usize },
    Checkpoint(CheckpointError),
    Chronology(ChronologyError),
    Manifest(ManifestError),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CaptureError::Corpus(e) => write!(f, "corpus: {e}"),
            CaptureError::SequenceLongerThanMaxSeq { seq_len, max_seq } => write!(
                f,
                "window of seq_len+1 = {} tokens exceeds max_seq {max_seq}",
                seq_len + 1
            ),
            CaptureError::Checkpoint(e) => write!(f, "checkpoint: {e}"),
            CaptureError::Chronology(e) => write!(f, "chronology: {e}"),
            CaptureError::Manifest(e) => write!(f, "manifest: {e}"),
        }
    }
}

impl std::error::Error for CaptureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CaptureError::Corpus(e) => Some(e),
            CaptureError::SequenceLongerThanMaxSeq { .. } => None,
            CaptureError::Checkpoint(e) => Some(e),
            CaptureError::Chronology(e) => Some(e),
            CaptureError::Manifest(e) => Some(e),
        }
    }
}

impl From<ChronologyError> for CaptureError {
    fn from(e: ChronologyError) -> Self {
        CaptureError::Chronology(e)
    }
}

impl From<ManifestError> for CaptureError {
    fn from(e: ManifestError) -> Self {
        CaptureError::Manifest(e)
    }
}

fn config_line(config: &TinyConfig) -> String {
    format!(
        "vocab={} d_model={} n_heads={} n_layers={} d_ff={} max_seq={} seed={}",
        config.vocab, config.d_model, config.n_heads, config.n_layers, config.d_ff, config.max_seq, config.seed
    )
}

fn train_line(tp: &TrainParams) -> String {
    format!("lr={} beta1={} beta2={} eps={} wd={}", tp.lr, tp.beta1, tp.beta2, tp.eps, tp.weight_decay)
}

fn capture_manifest(
    config: &TinyConfig,
    seq_len: usize,
    tp: &TrainParams,
    corpus: &dashi_data::corpus::TokenCorpus,
    resume_from: Option<u64>,
) -> RunManifest {
    let cfg_line = config_line(config);
    let tag = format!("run-{}", config.seed);
    let mut m = RunManifest::new(tag, resume_from)
        .payload("kind", if resume_from.is_some() { "capture-resume" } else { "capture" })
        .payload("config", cfg_line.clone())
        .payload("train", train_line(tp))
        .payload("seq_len", seq_len.to_string())
        .payload("dataset_hash", format!("{:#018x}", corpus_hash(corpus)))
        .payload("config_hash", format!("{:#018x}", fnv1a64(cfg_line.as_bytes())));
    if let Some(from) = resume_from {
        m = m
            .payload("parent_manifest", "manifest.txt")
            .payload("resume_from_step", from.to_string());
    }
    m
}

/// The shared per-step body of the capture drivers: forward → backward →
/// `dp_step` (loss measured before the update — IDENTICAL op sequence to
/// [`train`]; the format changes where state is stored, never how it is
/// computed), the record appended to the sidecar log, and the dense
/// (model-only) + resume-grade (moments) checkpoints per `schedule`.
fn capture_loop(
    model: &mut TinyModel,
    opt: &mut AdamW,
    batcher: &mut dashi_data::corpus::CorpusBatcher,
    chronology: &mut LossChronology,
    log: &mut ChronologyLog,
    start_step: u64,
    steps: usize,
    config: &TinyConfig,
    schedule: &CheckpointSchedule,
    checkpoint_paths: &mut Vec<PathBuf>,
) -> Result<(), CaptureError> {
    let mut combine = LocalCombine;
    for i in 0..steps {
        let global_step = start_step + i as u64;
        let batch_index = batcher.index() as u64;
        let tokens = batcher.next().expect("a valid batcher always yields").tokens();
        let (per_position, loss, mut grads) = model.loss_per_position_and_backward(&tokens, 1.0);
        {
            let mut params = model.params.data_mut();
            dp_step(&mut params, &mut grads, &mut combine, opt).expect("dp_step failed");
        }
        let rec = StepRecord { step: global_step, batch_index, loss, per_position };
        chronology.record(rec.clone());
        log.append(&rec)?;
        let completed = global_step + 1;
        if schedule.should_save(completed) {
            let ckpt = Checkpoint {
                step: completed,
                config: config.clone(),
                params: model.params.data().to_vec(),
                chron: ChronRef { first_step: 0, count: completed },
                opt: None,
            };
            let path = schedule.checkpoint_path(config.seed, completed);
            ckpt.save(&path).map_err(CaptureError::Checkpoint)?;
            checkpoint_paths.push(path);
        }
        if schedule.should_save_resume(completed) {
            let ckpt = Checkpoint {
                step: completed,
                config: config.clone(),
                params: model.params.data().to_vec(),
                chron: ChronRef { first_step: 0, count: completed },
                opt: Some(opt.state()),
            };
            let path = schedule.resume_path(config.seed, completed);
            ckpt.save(&path).map_err(CaptureError::Checkpoint)?;
        }
    }
    Ok(())
}

/// The instrumented training driver: the same per-step semantics as
/// [`train`] (forward → backward → `dp_step`, loss measured before the
/// update, identical op sequence), plus the fossil record (per-step,
/// per-position losses appended to the run's `chronology.dshl` sidecar)
/// and DSHK v2 checkpoints per `schedule` written under its run root:
/// dense model-only `run-<seed>/step-<n>.dshk` plus sparse resume-grade
/// `run-<seed>/resume-<n>.dshk` when the schedule carries a resume
/// interval. The BOM manifest is written AT LAUNCH, atomically, before
/// step 1.
///
/// Batch schedule: batch `s` is [`dashi_data::corpus::CorpusBatcher`]'s
/// window `s` over `corpus` (stride 1, epoch wrap) — a pure function of
/// `(corpus, seq_len, s)`, recorded in each [`StepRecord::batch_index`].
pub fn train_with_capture(
    config: TinyConfig,
    corpus: &dashi_data::corpus::TokenCorpus,
    seq_len: usize,
    steps: usize,
    tp: &TrainParams,
    schedule: &CheckpointSchedule,
) -> Result<TrainingRun, CaptureError> {
    // seq_len + 1 <= max_seq <=> seq_len < max_seq (overflow-free form)
    if seq_len >= config.max_seq {
        return Err(CaptureError::SequenceLongerThanMaxSeq { seq_len, max_seq: config.max_seq });
    }
    let mut batcher = dashi_data::corpus::CorpusBatcher::new(corpus, seq_len)
        .map_err(CaptureError::Corpus)?;
    let mut model = TinyModel::new(config.clone());
    let mut opt = AdamW::new(
        model.params.param_count(),
        tp.lr,
        tp.beta1,
        tp.beta2,
        tp.eps,
        tp.weight_decay,
    );

    let log_path = schedule.chronology_log_path(config.seed);
    let mut log = ChronologyLog::create(&log_path)?;
    let manifest = capture_manifest(&config, seq_len, tp, corpus, None);
    manifest.save_atomic(&schedule.run_dir(config.seed).join("manifest.txt"))?;

    let mut chronology = LossChronology::new();
    let mut checkpoint_paths = Vec::new();
    capture_loop(
        &mut model,
        &mut opt,
        &mut batcher,
        &mut chronology,
        &mut log,
        0,
        steps,
        &config,
        schedule,
        &mut checkpoint_paths,
    )?;
    Ok(TrainingRun { chronology, checkpoint_paths })
}

/// Resume a run from a resume-grade checkpoint (see
/// [`Checkpoint::load_resume`]) and continue for `steps` more updates —
/// BIT-IDENTICAL to an uninterrupted run when the same `TrainParams` and
/// corpus are supplied (the headline gate; the fresh-process arm lives in
/// `tests/resume_gate.rs`).
///
/// Recovery stance: the run's sidecar log must carry at least the resume
/// point's `step` records. A tail beyond it (a crash between the record
/// append and the checkpoint save) is TRUNCATED and recomputed
/// bit-identically — determinism makes the tail regenerable. A log
/// SHORTER than the resume point cannot back the checkpoint and is an
/// error. The resume segment writes its own manifest
/// (`manifest-resume-<from>.txt`): a class seam is legal but recorded.
pub fn resume_with_capture(
    resume_path: &Path,
    corpus: &dashi_data::corpus::TokenCorpus,
    seq_len: usize,
    steps: usize,
    tp: &TrainParams,
    schedule: &CheckpointSchedule,
) -> Result<TrainingRun, CaptureError> {
    let rp = Checkpoint::load_resume(resume_path).map_err(CaptureError::Checkpoint)?;
    // seq_len + 1 <= max_seq <=> seq_len < max_seq (overflow-free form)
    if seq_len >= rp.config.max_seq {
        return Err(CaptureError::SequenceLongerThanMaxSeq { seq_len, max_seq: rp.config.max_seq });
    }
    let mut batcher = dashi_data::corpus::CorpusBatcher::new(corpus, seq_len)
        .map_err(CaptureError::Corpus)?;
    batcher.seek(rp.step as usize);
    let mut model = rp.model;
    let mut opt = AdamW::from_state(rp.opt_state, tp.lr, tp.beta1, tp.beta2, tp.eps, tp.weight_decay);

    let log_path = schedule.chronology_log_path(rp.config.seed);
    let existing = crate::checkpoint::log_record_count(&log_path)?;
    if existing < rp.step {
        return Err(CaptureError::Chronology(ChronologyError::Corrupt(
            "sidecar holds fewer records than the resume point claims",
        )));
    }
    if existing > rp.step {
        crate::checkpoint::truncate_to(&log_path, rp.step)?;
    }
    let mut log = ChronologyLog::open_append(&log_path)?;

    let manifest = capture_manifest(&rp.config, seq_len, tp, corpus, Some(rp.step));
    manifest.save_atomic(&schedule.run_dir(rp.config.seed).join(format!("manifest-resume-{}.txt", rp.step)))?;

    let mut chronology = LossChronology::new();
    let mut checkpoint_paths = Vec::new();
    capture_loop(
        &mut model,
        &mut opt,
        &mut batcher,
        &mut chronology,
        &mut log,
        rp.step,
        steps,
        &rp.config,
        schedule,
        &mut checkpoint_paths,
    )?;
    Ok(TrainingRun { chronology, checkpoint_paths })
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

    /// The house scratch convention: /tmp/opencode when present, the platform
    /// temp dir otherwise; kilobyte-scale files, removed best-effort.
    fn scratch_dir(tag: &str) -> PathBuf {
        let base = if PathBuf::from("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-capture-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// On a corpus that is exactly ONE window, the batcher serves the same
    /// tokens every step — the exact schedule `train` uses on a one-doc
    /// corpus. The capture driver must then reproduce `train`'s losses
    /// bit-for-bit: same forward, same backward, same dp_step.
    #[test]
    fn train_with_capture_matches_plain_train_bit_for_bit() {
        let pattern = smoke_corpus().into_iter().next().unwrap();
        let corpus = dashi_data::corpus::TokenCorpus::from_docs(vec![pattern.clone()]);
        let dir = scratch_dir("equiv");
        let schedule = CheckpointSchedule::every(10).with_run_root(&dir);
        let run =
            train_with_capture(smoke_config(), &corpus, 15, 100, &smoke_params(), &schedule)
                .unwrap();

        let losses = train(smoke_config(), &[pattern], 100, &smoke_params());
        assert_eq!(run.chronology.records().len(), 100);
        for (rec, &l) in run.chronology.records().iter().zip(&losses) {
            assert_eq!(rec.step, rec.batch_index, "one batch per step");
            assert_eq!(rec.loss.to_bits(), l.to_bits(), "step {}", rec.step);
            assert_eq!(rec.per_position.len(), 15);
            assert!(rec.per_position.iter().all(|x| x.is_finite()));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The determinism gate: two capture runs from the same seed/config agree
    /// bit-for-bit in the chronology AND write byte-identical checkpoint
    /// files, sidecar logs, and launch manifests at every schedule point.
    #[test]
    fn train_with_capture_two_runs_bit_identical_chronology_and_files() {
        let corpus = dashi_data::corpus::TokenCorpus::from_docs_with_sep(
            vec![
                (0..20).map(|i| ((i * 7 + 3) % 16) as u32).collect::<Vec<u32>>(),
                (0..12).map(|i| ((i * 5 + 1) % 16) as u32).collect::<Vec<u32>>(),
            ],
            3,
        );
        let dir = scratch_dir("determinism");
        let run = |tag: &str| {
            let schedule = CheckpointSchedule::every(10).with_run_root(dir.join(tag));
            train_with_capture(smoke_config(), &corpus, 11, 30, &smoke_params(), &schedule)
                .unwrap()
        };
        let a = run("a");
        let b = run("b");

        assert_eq!(a.chronology.records().len(), 30);
        assert_eq!(b.chronology.records().len(), 30);
        for (ra, rb) in a.chronology.records().iter().zip(b.chronology.records()) {
            assert_eq!(ra.step, rb.step);
            assert_eq!(ra.batch_index, rb.batch_index);
            assert_eq!(ra.loss.to_bits(), rb.loss.to_bits(), "step {}", ra.step);
            assert_eq!(ra.per_position.len(), rb.per_position.len());
            for (x, y) in ra.per_position.iter().zip(&rb.per_position) {
                assert_eq!(x.to_bits(), y.to_bits(), "step {} per-position", ra.step);
            }
        }

        // 30 steps at every(10) -> saves at 10, 20, 30
        assert_eq!(a.checkpoint_paths.len(), 3);
        assert_eq!(a.checkpoint_paths.len(), b.checkpoint_paths.len());
        for (pa, pb) in a.checkpoint_paths.iter().zip(&b.checkpoint_paths) {
            assert_eq!(std::fs::read(pa).unwrap(), std::fs::read(pb).unwrap(), "{pa:?}");
        }

        // run-<seed>/step-<n>.dshk layout
        let seed = smoke_config().seed;
        assert_eq!(
            a.checkpoint_paths[1],
            dir.join("a").join(format!("run-{seed}")).join("step-20.dshk")
        );

        // the sidecar logs are byte-identical too
        let sched = CheckpointSchedule::every(10).with_run_root(dir.join("a"));
        let log_a = sched.chronology_log_path(seed);
        let log_b = CheckpointSchedule::every(10).with_run_root(dir.join("b")).chronology_log_path(seed);
        assert_eq!(std::fs::read(&log_a).unwrap(), std::fs::read(&log_b).unwrap());
        assert_eq!(crate::checkpoint::log_record_count(&log_a).unwrap(), 30);

        // and the launch manifests
        let manifest_a = sched.run_dir(seed).join("manifest.txt");
        let manifest_b = CheckpointSchedule::every(10).with_run_root(dir.join("b")).run_dir(seed).join("manifest.txt");
        assert_eq!(std::fs::read(&manifest_a).unwrap(), std::fs::read(&manifest_b).unwrap());
        let m = crate::manifest::RunManifest::load(&manifest_a).unwrap();
        assert_eq!(m.tag, format!("run-{seed}"));
        assert_eq!(m.fingerprint, dashi_data::fingerprint::host_class_fingerprint());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The schedule's save points reference the fossil record by range: a
    /// reloaded v2 checkpoint carries the post-`n`-update parameters and a
    /// (first_step, count) reference, and reading that range from the run's
    /// sidecar yields exactly the run's first `n` records (bit-exact).
    #[test]
    fn captured_checkpoints_reference_the_sidecar_range() {
        let docs: Vec<Vec<u32>> = (0..3)
            .map(|d| {
                let mut rng = SplitMix64::new(0x0FF + d);
                (0..14).map(|_| (rng.next_u64() % 16) as u32).collect()
            })
            .collect();
        let corpus = dashi_data::corpus::TokenCorpus::from_docs(docs);
        let dir = scratch_dir("reload");
        let schedule = CheckpointSchedule::every(5).with_run_root(&dir);
        let run = train_with_capture(smoke_config(), &corpus, 9, 12, &smoke_params(), &schedule)
            .unwrap();
        assert_eq!(run.checkpoint_paths.len(), 2);

        let loaded = match crate::checkpoint::Checkpoint::load(&run.checkpoint_paths[1]).unwrap() {
            crate::checkpoint::LoadedCheckpoint::V2(ck) => ck,
            other => panic!("expected v2, got {other:?}"),
        };
        assert_eq!(loaded.step, 10);
        assert_eq!(loaded.config.seed, smoke_config().seed);
        assert!(loaded.params.iter().all(|x| x.is_finite()));
        assert!(loaded.opt.is_none());
        assert_eq!(loaded.chron, crate::checkpoint::ChronRef { first_step: 0, count: 10 });

        let log_path = schedule.chronology_log_path(smoke_config().seed);
        let prefix = crate::checkpoint::read_range(&log_path, 0, 10).unwrap();
        assert_eq!(prefix.records().len(), 10);
        for (rec, expected) in prefix.records().iter().zip(run.chronology.records()) {
            assert_eq!(rec.step, expected.step);
            assert_eq!(rec.batch_index, expected.batch_index);
            assert_eq!(rec.loss.to_bits(), expected.loss.to_bits());
            assert_eq!(rec.per_position, expected.per_position);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The headline gate, in-process arm: an uninterrupted 0→2N run vs a
    /// 0→N run that reloads model+optimizer from `resume-N.dshk` and
    /// continues — per-step losses, the sidecar bytes, AND the next
    /// checkpoint bytes must be bit-identical. The fresh-process arm lives
    /// in tests/resume_gate.rs.
    #[test]
    fn in_process_resume_is_bit_identical_to_uninterrupted() {
        let corpus = dashi_data::corpus::TokenCorpus::from_docs_with_sep(
            vec![
                (0..20).map(|i| ((i * 7 + 3) % 16) as u32).collect::<Vec<u32>>(),
                (0..12).map(|i| ((i * 5 + 1) % 16) as u32).collect::<Vec<u32>>(),
            ],
            3,
        );
        let dir = scratch_dir("resume-inproc");
        let mk = |tag: &str| {
            CheckpointSchedule::every(10)
                .with_resume_every(20)
                .with_run_root(dir.join(tag))
        };

        let sched_a = mk("a");
        let run_a = train_with_capture(smoke_config(), &corpus, 11, 40, &smoke_params(), &sched_a)
            .unwrap();

        let sched_b = mk("b");
        train_with_capture(smoke_config(), &corpus, 11, 20, &smoke_params(), &sched_b)
            .unwrap();
        let resume_path = sched_b.resume_path(smoke_config().seed, 20);
        assert!(resume_path.exists(), "resume-grade checkpoint missing at {resume_path:?}");
        let run_b2 = resume_with_capture(&resume_path, &corpus, 11, 20, &smoke_params(), &sched_b)
            .unwrap();

        // per-step losses of the resumed segment == the uninterrupted tail
        assert_eq!(run_b2.chronology.records().len(), 20);
        for (a, b) in run_a.chronology.records()[20..].iter().zip(run_b2.chronology.records()) {
            assert_eq!(a.step, b.step, "step numbering must continue from the resume point");
            assert_eq!(a.batch_index, b.batch_index);
            assert_eq!(a.loss.to_bits(), b.loss.to_bits(), "step {}", a.step);
            assert_eq!(a.per_position.len(), b.per_position.len());
            for (x, y) in a.per_position.iter().zip(&b.per_position) {
                assert_eq!(x.to_bits(), y.to_bits(), "step {} per-position", a.step);
            }
        }

        // the sidecar is byte-identical end to end
        let seed = smoke_config().seed;
        assert_eq!(
            std::fs::read(sched_a.chronology_log_path(seed)).unwrap(),
            std::fs::read(sched_b.chronology_log_path(seed)).unwrap()
        );
        // and the next checkpoints: dense + resume-grade
        assert_eq!(
            std::fs::read(sched_a.checkpoint_path(seed, 40)).unwrap(),
            std::fs::read(sched_b.checkpoint_path(seed, 40)).unwrap()
        );
        assert_eq!(
            std::fs::read(sched_a.resume_path(seed, 40)).unwrap(),
            std::fs::read(sched_b.resume_path(seed, 40)).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The crash-recovery stance: a sidecar tail beyond the resume point
    /// (the process died between appending records and saving the next
    /// checkpoint) is truncated and recomputed — the final sidecar is
    /// byte-identical to the uninterrupted run's.
    #[test]
    fn resume_truncates_a_crashed_tail_bit_identically() {
        let corpus = dashi_data::corpus::TokenCorpus::from_docs_with_sep(
            vec![
                (0..20).map(|i| ((i * 7 + 3) % 16) as u32).collect::<Vec<u32>>(),
                (0..12).map(|i| ((i * 5 + 1) % 16) as u32).collect::<Vec<u32>>(),
            ],
            3,
        );
        let dir = scratch_dir("resume-crash");
        let mk = |tag: &str| {
            CheckpointSchedule::every(10)
                .with_resume_every(20)
                .with_run_root(dir.join(tag))
        };

        let sched_a = mk("a");
        train_with_capture(smoke_config(), &corpus, 11, 40, &smoke_params(), &sched_a).unwrap();

        let sched_b = mk("b");
        train_with_capture(smoke_config(), &corpus, 11, 20, &smoke_params(), &sched_b).unwrap();

        // simulate the crash: two more records landed in the log after the
        // resume point's last checkpoint
        let log_path = sched_b.chronology_log_path(smoke_config().seed);
        {
            let mut log = crate::checkpoint::ChronologyLog::open_append(&log_path).unwrap();
            for extra in 20..22u64 {
                log.append(&crate::chronology::StepRecord {
                    step: extra,
                    batch_index: extra,
                    loss: 1.0,
                    per_position: vec![0.5; 10],
                })
                .unwrap();
            }
        }
        assert_eq!(crate::checkpoint::log_record_count(&log_path).unwrap(), 22);

        let resume_path = sched_b.resume_path(smoke_config().seed, 20);
        resume_with_capture(&resume_path, &corpus, 11, 20, &smoke_params(), &sched_b).unwrap();

        assert_eq!(
            std::fs::read(sched_a.chronology_log_path(smoke_config().seed)).unwrap(),
            std::fs::read(&log_path).unwrap(),
            "resumed-after-crash sidecar differs from the uninterrupted run"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sidecar SHORTER than the resume point cannot back the checkpoint:
    /// an error, never a silent renumbering.
    #[test]
    fn resume_rejects_a_log_shorter_than_the_resume_point() {
        let corpus = dashi_data::corpus::TokenCorpus::from_docs_with_sep(
            vec![
                (0..20).map(|i| ((i * 7 + 3) % 16) as u32).collect::<Vec<u32>>(),
                (0..12).map(|i| ((i * 5 + 1) % 16) as u32).collect::<Vec<u32>>(),
            ],
            3,
        );
        let dir = scratch_dir("resume-short");
        let sched = CheckpointSchedule::every(10).with_resume_every(20).with_run_root(&dir);
        train_with_capture(smoke_config(), &corpus, 11, 20, &smoke_params(), &sched).unwrap();

        // a schedule pointing at an empty run root: no sidecar at all
        let wrong = CheckpointSchedule::every(10).with_resume_every(20).with_run_root(dir.join("elsewhere"));
        let resume_path = sched.resume_path(smoke_config().seed, 20);
        let err = resume_with_capture(&resume_path, &corpus, 11, 20, &smoke_params(), &wrong)
            .unwrap_err();
        assert!(matches!(err, CaptureError::Chronology(_)), "{err:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capture_rejects_bad_configuration_with_errors_not_panics() {
        let corpus = dashi_data::corpus::TokenCorpus::from_docs(vec![vec![1, 2, 3]]);
        let schedule = CheckpointSchedule::every(5).with_run_root(scratch_dir("reject"));

        let zero_seq = train_with_capture(smoke_config(), &corpus, 0, 1, &smoke_params(), &schedule);
        assert!(matches!(
            zero_seq,
            Err(CaptureError::Corpus(dashi_data::corpus::CorpusError::ZeroSeqLen))
        ));

        let short = train_with_capture(smoke_config(), &corpus, 3, 1, &smoke_params(), &schedule);
        assert!(matches!(
            short,
            Err(CaptureError::Corpus(dashi_data::corpus::CorpusError::SequenceTooLong { .. }))
        ));

        // a window longer than the model's context is a model/data mismatch,
        // reported before the batcher is even built
        let big_corpus = dashi_data::corpus::TokenCorpus::from_docs(vec![
            (0..80).map(|i| (i % 16) as u32).collect::<Vec<u32>>(),
        ]);
        let too_long =
            train_with_capture(smoke_config(), &big_corpus, 64, 1, &smoke_params(), &schedule);
        assert!(matches!(
            too_long,
            Err(CaptureError::SequenceLongerThanMaxSeq { seq_len: 64, max_seq: 64 })
        ));

        let empty = dashi_data::corpus::TokenCorpus::from_docs(vec![]);
        let empty_run = train_with_capture(smoke_config(), &empty, 4, 1, &smoke_params(), &schedule);
        assert!(matches!(
            empty_run,
            Err(CaptureError::Corpus(dashi_data::corpus::CorpusError::EmptyCorpus))
        ));
    }
}
