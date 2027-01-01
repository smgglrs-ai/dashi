//! The resume-correctness gate, fresh-process arm — DSHK v2's headline
//! test.
//!
//! Train 2N steps uninterrupted; ALSO train N steps, stop, then reload
//! model + AdamW moments from `resume-N.dshk` in a FRESH PROCESS
//! (`resume-child`, via `CARGO_BIN_EXE_`) and continue to 2N. The two
//! trajectories must agree bit-for-bit: per-step losses (from the shared
//! sidecar format), the full sidecar bytes, the next dense checkpoint
//! bytes, and the next resume-grade checkpoint bytes. Resume that is not
//! bit-identical silently forks the trajectory — this gate exists so that
//! cannot happen quietly.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use dashi_data::corpus::TokenCorpus;
use dashi_data::SplitMix64;
use dashi_model::checkpoint::{read_range, CheckpointSchedule};
use dashi_model::tiny::TinyConfig;
use dashi_model::train::{train_with_capture, TrainParams};

fn scratch_dir(tag: &str) -> PathBuf {
    let base = if PathBuf::from("/tmp/opencode").is_dir() {
        PathBuf::from("/tmp/opencode")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("dashi-resume-gate-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gate_config() -> TinyConfig {
    TinyConfig {
        vocab: 16,
        d_model: 32,
        n_heads: 2,
        n_layers: 2,
        d_ff: 64,
        max_seq: 64,
        seed: 0xD5_5EED,
        ternary: false,
    }
}

fn gate_params() -> TrainParams {
    TrainParams {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        schedule: None,
    }
}

fn gate_corpus(dir: &PathBuf) -> TokenCorpus {
    let mut rng = SplitMix64::new(0x5EED_99);
    let docs: Vec<Vec<u32>> = vec![
        (0..24).map(|_| (rng.next_u64() % 16) as u32).collect(),
        (0..14).map(|_| (rng.next_u64() % 16) as u32).collect(),
    ];
    let text = docs
        .iter()
        .map(|d| {
            d.iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(dir.join("corpus.txt"), text).unwrap();
    TokenCorpus::from_docs(docs)
}

const SEQ_LEN: usize = 11;
const N: u64 = 20;
const TOTAL: u64 = 40;
const DENSE_EVERY: u64 = 10;
const RESUME_EVERY: u64 = 20;

#[test]
fn fresh_process_resume_is_bit_identical_to_uninterrupted() {
    fresh_process_resume_gate(gate_config(), "main");
}

/// The ternary weight path's resume gate: the SAME fresh-process
/// discipline, run with `ternary: true` (the #2 rung-1 requirement —
/// the ternary linears land behind the same determinism gates as every
/// other layer). The quantized codes are a pure function of the latents
/// and the latents are checkpointed as exact bits, so a resumed segment
/// must land on the uninterrupted trajectory bit-for-bit; the v3 config
/// slot is what lets the child process rebuild the ternary model at all
/// (the manifest is longer than the f32 one at the same dims).
#[test]
fn fresh_process_ternary_resume_is_bit_identical_to_uninterrupted() {
    fresh_process_resume_gate(
        TinyConfig {
            ternary: true,
            ..gate_config()
        },
        "tern",
    );
}

fn fresh_process_resume_gate(config: TinyConfig, tag: &str) {
    let dir = scratch_dir(tag);
    let corpus = gate_corpus(&dir);
    let tp = gate_params();
    let seed = config.seed;

    // arm A: one uninterrupted 0 -> 40 run
    let sched_a = CheckpointSchedule::every(DENSE_EVERY)
        .with_resume_every(RESUME_EVERY)
        .with_run_root(dir.join("a"));
    let run_a = train_with_capture(
        config.clone(),
        &corpus,
        SEQ_LEN,
        TOTAL as usize,
        &tp,
        &sched_a,
    )
    .unwrap();

    // arm B: 0 -> 20, then a fresh process resumes 20 -> 40
    let sched_b = CheckpointSchedule::every(DENSE_EVERY)
        .with_resume_every(RESUME_EVERY)
        .with_run_root(dir.join("b"));
    train_with_capture(config.clone(), &corpus, SEQ_LEN, N as usize, &tp, &sched_b).unwrap();
    let resume_path = sched_b.resume_path(seed, N);
    assert!(
        resume_path.exists(),
        "resume-grade checkpoint missing: {resume_path:?}"
    );

    let out = Command::new(env!("CARGO_BIN_EXE_resume-child"))
        .arg(&resume_path)
        .arg(dir.join("b"))
        .arg(dir.join("corpus.txt"))
        .arg(SEQ_LEN.to_string())
        .arg((TOTAL - N).to_string())
        .arg(DENSE_EVERY.to_string())
        .arg(RESUME_EVERY.to_string())
        .arg(tp.lr.to_string())
        .arg(tp.beta1.to_string())
        .arg(tp.beta2.to_string())
        .arg(tp.eps.to_string())
        .arg(tp.weight_decay.to_string())
        .output()
        .expect("spawn resume-child");
    assert!(
        out.status.success(),
        "resume-child failed: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );

    // (1) per-step losses: the resumed segment's records (read from the
    // sidecar through the shared format) equal the uninterrupted tail,
    // bit-for-bit, including the batch-index continuity
    let tail = read_range(&sched_b.chronology_log_path(seed), N, TOTAL - N).unwrap();
    assert_eq!(tail.records().len() as u64, TOTAL - N);
    for (a, b) in run_a.chronology.records()[N as usize..]
        .iter()
        .zip(tail.records())
    {
        assert_eq!(a.step, b.step);
        assert_eq!(a.batch_index, b.batch_index);
        assert_eq!(a.loss.to_bits(), b.loss.to_bits(), "step {}", a.step);
        assert_eq!(a.per_position.len(), b.per_position.len());
        for (x, y) in a.per_position.iter().zip(&b.per_position) {
            assert_eq!(x.to_bits(), y.to_bits(), "step {} per-position", a.step);
        }
    }

    // (2) the full sidecar is byte-identical
    assert_eq!(
        fs::read(sched_a.chronology_log_path(seed)).unwrap(),
        fs::read(sched_b.chronology_log_path(seed)).unwrap(),
        "resumed sidecar differs from the uninterrupted run's"
    );

    // (3) the next checkpoints, dense and resume-grade, are byte-identical
    assert_eq!(
        fs::read(sched_a.checkpoint_path(seed, TOTAL)).unwrap(),
        fs::read(sched_b.checkpoint_path(seed, TOTAL)).unwrap(),
        "dense step-{} checkpoint bytes differ",
        TOTAL
    );
    assert_eq!(
        fs::read(sched_a.resume_path(seed, TOTAL)).unwrap(),
        fs::read(sched_b.resume_path(seed, TOTAL)).unwrap(),
        "resume-grade step-{} checkpoint bytes differ",
        TOTAL
    );

    // (4) the launch manifests are identical on the same host, and the
    // resume segment recorded its seam manifest
    assert_eq!(
        fs::read(sched_a.run_dir(seed).join("manifest.txt")).unwrap(),
        fs::read(sched_b.run_dir(seed).join("manifest.txt")).unwrap(),
    );
    let seam = sched_b
        .run_dir(seed)
        .join(format!("manifest-resume-{N}.txt"));
    let seam_manifest = dashi_model::manifest::RunManifest::load(&seam).unwrap();
    assert_eq!(seam_manifest.resume_from, Some(N));
    assert_eq!(
        seam_manifest.fingerprint,
        dashi_data::fingerprint::host_class_fingerprint()
    );

    // (5) the model at 2N is identical: reload both and compare forward
    // outputs on a fixed probe
    let probe: Vec<u32> = corpus.flat()[..SEQ_LEN + 1].to_vec();
    let model_a =
        dashi_model::checkpoint::Checkpoint::load_resume(&sched_a.resume_path(seed, TOTAL))
            .unwrap()
            .model;
    let model_b =
        dashi_model::checkpoint::Checkpoint::load_resume(&sched_b.resume_path(seed, TOTAL))
            .unwrap()
            .model;
    let la = model_a.forward(&probe);
    let lb = model_b.forward(&probe);
    for (x, y) in la.iter().zip(&lb) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    let _ = fs::remove_dir_all(&dir);
}

/// The scheduled headline gate, fresh-process arm: identical shape to the
/// constant-lr gate above, but the `TrainParams` carry a cosine schedule
/// actively decaying across the resume point (step 20 of a 40-step curve).
/// The child process must rebuild the optimizer under the SAME schedule —
/// its `step_count` restores the schedule point — for the segment to land
/// bit-identically. This is where a schedule-as-state mistake (storing the
/// CURRENT lr instead of the step count) would silently fork.
#[test]
fn fresh_process_scheduled_resume_is_bit_identical_to_uninterrupted() {
    let dir = scratch_dir("sched");
    let corpus = gate_corpus(&dir);
    let config = gate_config();
    let tp = TrainParams {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        schedule: Some(dashi_opt::LrSchedule::Cosine {
            lr0: 1e-2,
            lr_min: 1e-4,
            warmup_steps: 5,
            total_steps: TOTAL,
        }),
    };
    let seed = config.seed;

    let sched_a = CheckpointSchedule::every(DENSE_EVERY)
        .with_resume_every(RESUME_EVERY)
        .with_run_root(dir.join("a"));
    let run_a = train_with_capture(
        config.clone(),
        &corpus,
        SEQ_LEN,
        TOTAL as usize,
        &tp,
        &sched_a,
    )
    .unwrap();

    let sched_b = CheckpointSchedule::every(DENSE_EVERY)
        .with_resume_every(RESUME_EVERY)
        .with_run_root(dir.join("b"));
    train_with_capture(config.clone(), &corpus, SEQ_LEN, N as usize, &tp, &sched_b).unwrap();
    let resume_path = sched_b.resume_path(seed, N);
    assert!(
        resume_path.exists(),
        "resume-grade checkpoint missing: {resume_path:?}"
    );

    let schedule_arg = dashi_model::train::schedule_line(tp.schedule.as_ref().unwrap());
    let out = Command::new(env!("CARGO_BIN_EXE_resume-child"))
        .arg(&resume_path)
        .arg(dir.join("b"))
        .arg(dir.join("corpus.txt"))
        .arg(SEQ_LEN.to_string())
        .arg((TOTAL - N).to_string())
        .arg(DENSE_EVERY.to_string())
        .arg(RESUME_EVERY.to_string())
        .arg(tp.lr.to_string())
        .arg(tp.beta1.to_string())
        .arg(tp.beta2.to_string())
        .arg(tp.eps.to_string())
        .arg(tp.weight_decay.to_string())
        .arg(&schedule_arg)
        .output()
        .expect("spawn resume-child");
    assert!(
        out.status.success(),
        "scheduled resume-child failed: {}",
        String::from_utf8_lossy(&out.stderr),
    );

    // the scheduled segment matches the uninterrupted scheduled tail, bits included
    let tail = read_range(&sched_b.chronology_log_path(seed), N, TOTAL - N).unwrap();
    for (a, b) in run_a.chronology.records()[N as usize..]
        .iter()
        .zip(tail.records())
    {
        assert_eq!(a.step, b.step);
        assert_eq!(
            a.loss.to_bits(),
            b.loss.to_bits(),
            "scheduled step {}",
            a.step
        );
        for (x, y) in a.per_position.iter().zip(&b.per_position) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "scheduled step {} per-position",
                a.step
            );
        }
    }
    assert_eq!(
        fs::read(sched_a.chronology_log_path(seed)).unwrap(),
        fs::read(sched_b.chronology_log_path(seed)).unwrap(),
        "scheduled resumed sidecar differs from the uninterrupted run's"
    );
    assert_eq!(
        fs::read(sched_a.checkpoint_path(seed, TOTAL)).unwrap(),
        fs::read(sched_b.checkpoint_path(seed, TOTAL)).unwrap(),
        "scheduled dense step-{TOTAL} checkpoint bytes differ"
    );
    assert_eq!(
        fs::read(sched_a.resume_path(seed, TOTAL)).unwrap(),
        fs::read(sched_b.resume_path(seed, TOTAL)).unwrap(),
        "scheduled resume-grade step-{TOTAL} checkpoint bytes differ"
    );
    // the resumed segment's seam manifest carries the same schedule line
    let seam = sched_b
        .run_dir(seed)
        .join(format!("manifest-resume-{N}.txt"));
    let seam_text = fs::read_to_string(&seam).unwrap();
    assert!(
        seam_text.contains(&format!("lr_schedule={schedule_arg}")),
        "seam manifest lacks the schedule: {seam_text}"
    );
    // and the model at 2N is identical
    let probe: Vec<u32> = corpus.flat()[..SEQ_LEN + 1].to_vec();
    let model_a =
        dashi_model::checkpoint::Checkpoint::load_resume(&sched_a.resume_path(seed, TOTAL))
            .unwrap()
            .model;
    let model_b =
        dashi_model::checkpoint::Checkpoint::load_resume(&sched_b.resume_path(seed, TOTAL))
            .unwrap()
            .model;
    for (x, y) in model_a.forward(&probe).iter().zip(model_b.forward(&probe)) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    let _ = fs::remove_dir_all(&dir);
}

/// The fresh-process arm also recovers from the crashed-tail class: extra
/// sidecar records beyond the resume point are truncated away and the
/// recomputed trajectory still lands bit-identical to the uninterrupted
/// run's.
#[test]
fn fresh_process_resume_after_a_crashed_tail_is_bit_identical() {
    let dir = scratch_dir("crash");
    let corpus = gate_corpus(&dir);
    let config = gate_config();
    let tp = gate_params();
    let seed = config.seed;

    let sched_a = CheckpointSchedule::every(DENSE_EVERY)
        .with_resume_every(RESUME_EVERY)
        .with_run_root(dir.join("a"));
    train_with_capture(
        config.clone(),
        &corpus,
        SEQ_LEN,
        TOTAL as usize,
        &tp,
        &sched_a,
    )
    .unwrap();

    let sched_b = CheckpointSchedule::every(DENSE_EVERY)
        .with_resume_every(RESUME_EVERY)
        .with_run_root(dir.join("b"));
    train_with_capture(config.clone(), &corpus, SEQ_LEN, N as usize, &tp, &sched_b).unwrap();

    // the crash: two records landed past the last resume checkpoint
    let log_path = sched_b.chronology_log_path(seed);
    {
        let mut log = dashi_model::checkpoint::ChronologyLog::open_append(&log_path).unwrap();
        for extra in N..N + 2 {
            log.append(&dashi_model::chronology::StepRecord {
                step: extra,
                batch_index: extra,
                loss: 1.0,
                per_position: vec![0.5; SEQ_LEN],
            })
            .unwrap();
        }
    }
    assert_eq!(
        dashi_model::checkpoint::log_record_count(&log_path).unwrap(),
        N + 2
    );

    let resume_path = sched_b.resume_path(seed, N);
    let out = Command::new(env!("CARGO_BIN_EXE_resume-child"))
        .arg(&resume_path)
        .arg(dir.join("b"))
        .arg(dir.join("corpus.txt"))
        .arg(SEQ_LEN.to_string())
        .arg((TOTAL - N).to_string())
        .arg(DENSE_EVERY.to_string())
        .arg(RESUME_EVERY.to_string())
        .arg(tp.lr.to_string())
        .arg(tp.beta1.to_string())
        .arg(tp.beta2.to_string())
        .arg(tp.eps.to_string())
        .arg(tp.weight_decay.to_string())
        .output()
        .expect("spawn resume-child");
    assert!(
        out.status.success(),
        "resume-child failed after crash-tail: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert_eq!(
        fs::read(sched_a.chronology_log_path(seed)).unwrap(),
        fs::read(&log_path).unwrap(),
        "crash-recovered sidecar differs from the uninterrupted run's"
    );
    let _ = fs::remove_dir_all(&dir);
}
