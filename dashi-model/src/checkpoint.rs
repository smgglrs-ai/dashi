//! Dense checkpoint schedule + hand-rolled binary serialization.
//!
//! A checkpoint is a complete, self-describing fossil: the step it was taken
//! at, the config that defines the model, the raw parameter bits, and the
//! full loss chronology up to that step. The format is fixed-layout little-
//! endian with a versioned header (`DSHK`, version 1) — no dependencies, no
//! schema machinery, and byte-identical for identical content, which is what
//! the run-reproducibility gate consumes. Corrupt or truncated files are
//! rejected with an error, never a panic: a half-written checkpoint is a
//! filesystem fact the rig must report, not crash on.
//!
//! On-disk layout: `run-<seed>/step-<n>.dshk` under the schedule's run root,
//! where `n` counts COMPLETED steps (the checkpoint holds the parameters
//! after `n` updates and the chronology of steps `0..n`).

use std::fmt;
use std::path::{Path, PathBuf};

use crate::chronology::{LossChronology, StepRecord};
use crate::tiny::TinyConfig;

const MAGIC: [u8; 4] = *b"DSHK";
const VERSION: u32 = 1;

/// One serialized training state.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// Completed steps at save time (params are post-`step`-update).
    pub step: u64,
    pub config: TinyConfig,
    /// Raw parameter bits, flat ParamStore order (manifest order is a pure
    /// function of `config`, so the file is self-describing).
    pub params: Vec<f32>,
    /// Steps `0..=step` — every record so far.
    pub chronology: LossChronology,
}

#[derive(Debug)]
pub enum CheckpointError {
    Io(std::io::Error),
    /// Header/structure mismatch — the file is not a loadable checkpoint.
    Corrupt(&'static str),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckpointError::Io(e) => write!(f, "checkpoint io: {e}"),
            CheckpointError::Corrupt(why) => write!(f, "corrupt checkpoint: {why}"),
        }
    }
}

impl std::error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CheckpointError::Io(e) => Some(e),
            CheckpointError::Corrupt(_) => None,
        }
    }
}

impl From<std::io::Error> for CheckpointError {
    fn from(e: std::io::Error) -> Self {
        CheckpointError::Io(e)
    }
}

impl Checkpoint {
    /// The exact file bytes — a pure function of the checkpoint content, so
    /// identical runs write identical files.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        put_u64(&mut b, self.step);
        put_u64(&mut b, self.config.vocab as u64);
        put_u64(&mut b, self.config.d_model as u64);
        put_u64(&mut b, self.config.n_heads as u64);
        put_u64(&mut b, self.config.n_layers as u64);
        put_u64(&mut b, self.config.d_ff as u64);
        put_u64(&mut b, self.config.max_seq as u64);
        put_u64(&mut b, self.config.seed);
        put_u64(&mut b, self.params.len() as u64);
        for &p in &self.params {
            b.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        put_u64(&mut b, self.chronology.per_step.len() as u64);
        for r in &self.chronology.per_step {
            put_u64(&mut b, r.step);
            put_u64(&mut b, r.batch_index);
            b.extend_from_slice(&r.loss.to_bits().to_le_bytes());
            put_u64(&mut b, r.per_position.len() as u64);
            for &l in &r.per_position {
                b.extend_from_slice(&l.to_bits().to_le_bytes());
            }
        }
        b
    }

    /// Parse file bytes. Rejects bad magic, unknown versions, truncation and
    /// trailing garbage with [`CheckpointError::Corrupt`] — never panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CheckpointError> {
        let mut r = Reader { buf: bytes, pos: 0 };
        if r.take(4)? != MAGIC {
            return Err(CheckpointError::Corrupt("bad magic"));
        }
        let version = r.u32le()?;
        if version != VERSION {
            return Err(CheckpointError::Corrupt("unsupported version"));
        }
        let step = r.u64le()?;
        let config = TinyConfig {
            vocab: r.usize64()?,
            d_model: r.usize64()?,
            n_heads: r.usize64()?,
            n_layers: r.usize64()?,
            d_ff: r.usize64()?,
            max_seq: r.usize64()?,
            seed: r.u64le()?,
        };
        let n_params = r.usize64()?;
        let params_bytes = r.take(checked_len(n_params, 4)?)?;
        let params = params_bytes
            .chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect::<Vec<f32>>();
        let n_records = r.usize64()?;
        let mut per_step = Vec::with_capacity(n_records.min(4096));
        for _ in 0..n_records {
            let rstep = r.u64le()?;
            let batch_index = r.u64le()?;
            let loss = f32::from_bits(r.u32le()?);
            let n_pos = r.usize64()?;
            let pos_bytes = r.take(checked_len(n_pos, 4)?)?;
            let per_position = pos_bytes
                .chunks_exact(4)
                .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect::<Vec<f32>>();
            per_step.push(StepRecord { step: rstep, batch_index, loss, per_position });
        }
        if r.pos != bytes.len() {
            return Err(CheckpointError::Corrupt("trailing bytes"));
        }
        Ok(Checkpoint { step, config, params, chronology: LossChronology { per_step } })
    }

    /// Serialize to `path`, creating parent directories as needed (the
    /// `run-<seed>/` layout implies them).
    pub fn save(&self, path: &Path) -> Result<(), CheckpointError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, self.to_bytes())?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, CheckpointError> {
        let bytes = std::fs::read(path)?;
        Checkpoint::from_bytes(&bytes)
    }
}

/// Which steps get a checkpoint, and where the files live.
#[derive(Debug, Clone)]
pub struct CheckpointSchedule {
    every: u64,
    run_root: PathBuf,
}

impl CheckpointSchedule {
    /// Save every `n_steps` completed steps. Panics on `n_steps == 0` (a
    /// schedule that never fires is a configuration bug, and "every 0 steps"
    /// has no meaning).
    pub fn every(n_steps: u64) -> Self {
        assert!(n_steps >= 1, "checkpoint interval must be >= 1");
        CheckpointSchedule { every: n_steps, run_root: PathBuf::from(".") }
    }

    /// The directory `run-<seed>/step-<n>.dshk` files live under.
    pub fn with_run_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.run_root = root.into();
        self
    }

    pub fn interval(&self) -> u64 {
        self.every
    }

    /// Whether a save fires after `completed_steps` updates. Step 0 (the
    /// un-trained init) is never a save point — a checkpoint always records
    /// at least one update.
    pub fn should_save(&self, completed_steps: u64) -> bool {
        completed_steps > 0 && completed_steps % self.every == 0
    }

    /// `run-<seed>/step-<n>.dshk` under the run root.
    pub fn checkpoint_path(&self, seed: u64, completed_steps: u64) -> PathBuf {
        self.run_dir(seed).join(format!("step-{completed_steps}.dshk"))
    }

    pub fn run_dir(&self, seed: u64) -> PathBuf {
        self.run_root.join(format!("run-{seed}"))
    }
}

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn checked_len(n: usize, elem: usize) -> Result<usize, CheckpointError> {
    n.checked_mul(elem).ok_or(CheckpointError::Corrupt("element count overflows usize"))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CheckpointError> {
        let end = self.pos.checked_add(n).ok_or(CheckpointError::Corrupt("length field overflows"))?;
        if end > self.buf.len() {
            return Err(CheckpointError::Corrupt("truncated"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32le(&mut self) -> Result<u32, CheckpointError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64le(&mut self) -> Result<u64, CheckpointError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }

    /// A `usize` serialized as u64 — rejected if it does not round-trip.
    fn usize64(&mut self) -> Result<usize, CheckpointError> {
        let v = self.u64le()?;
        let n = v as usize;
        if n as u64 != v {
            return Err(CheckpointError::Corrupt("length field exceeds usize"));
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiny::{TinyConfig, TinyModel};
    use dashi_data::SplitMix64;

    fn tiny_config() -> TinyConfig {
        TinyConfig {
            vocab: 16,
            d_model: 32,
            n_heads: 2,
            n_layers: 2,
            d_ff: 64,
            max_seq: 64,
            seed: 0xA11CE,
        }
    }

    fn demo_checkpoint() -> (TinyModel, Checkpoint) {
        let model = TinyModel::new(tiny_config());
        let mut ch = LossChronology::new();
        let mut rng = SplitMix64::new(0xF05511);
        for s in 0..3u64 {
            let per_position: Vec<f32> = (0..5).map(|_| rng.uniform(0.0, 4.0)).collect();
            let loss = per_position.iter().sum::<f32>() / per_position.len() as f32;
            ch.record(StepRecord { step: s, batch_index: s * 7 + 1, loss, per_position });
        }
        let ckpt = Checkpoint {
            step: 3,
            config: tiny_config(),
            params: model.params.data().to_vec(),
            chronology: ch,
        };
        (model, ckpt)
    }

    /// The house scratch convention: /tmp/opencode when present, the platform
    /// temp dir otherwise; kilobyte-scale files, removed best-effort.
    fn scratch_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-checkpoint-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn save_load_roundtrip_is_bit_exact() {
        let dir = scratch_dir("roundtrip");
        let path = dir.join("step-3.dshk");
        let (model, ckpt) = demo_checkpoint();
        ckpt.save(&path).unwrap();
        let loaded = Checkpoint::load(&path).unwrap();

        assert_eq!(loaded.step, ckpt.step);
        assert_eq!(loaded.config.vocab, ckpt.config.vocab);
        assert_eq!(loaded.config.seed, ckpt.config.seed);
        assert_eq!(loaded.params.len(), model.params.param_count());
        for (a, b) in loaded.params.iter().zip(&ckpt.params) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(loaded.chronology.records().len(), 3);
        for (a, b) in loaded.chronology.records().iter().zip(ckpt.chronology.records()) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.batch_index, b.batch_index);
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
            assert_eq!(a.per_position.len(), b.per_position.len());
            for (x, y) in a.per_position.iter().zip(&b.per_position) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        // and a re-save reproduces the same bytes (serialization is pure)
        assert_eq!(loaded.to_bytes(), ckpt.to_bytes());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn identical_checkpoints_write_identical_bytes() {
        let (_, a) = demo_checkpoint();
        let b = a.clone();
        assert_eq!(a.to_bytes(), b.to_bytes());
    }

    #[test]
    fn truncated_and_corrupt_files_error_not_panic() {
        let dir = scratch_dir("corrupt");
        let path = dir.join("step-3.dshk");
        let (_, ckpt) = demo_checkpoint();
        ckpt.save(&path).unwrap();
        let full = std::fs::read(&path).unwrap();

        // truncated at several points
        for cut in [0usize, 3, 4, 13, 40, full.len() / 2, full.len() - 1] {
            let truncated = &full[..cut];
            let err = Checkpoint::from_bytes(truncated).unwrap_err();
            assert!(
                matches!(err, CheckpointError::Corrupt(_)),
                "cut {cut}: expected Corrupt, got {err:?}"
            );
        }

        // bad magic
        let mut bad = full.clone();
        bad[0] = b'X';
        assert!(matches!(
            Checkpoint::from_bytes(&bad),
            Err(CheckpointError::Corrupt("bad magic"))
        ));

        // bad version
        let mut bad = full.clone();
        bad[4] = 9;
        assert!(matches!(
            Checkpoint::from_bytes(&bad),
            Err(CheckpointError::Corrupt("unsupported version"))
        ));

        // trailing garbage
        let mut bad = full.clone();
        bad.push(0);
        assert!(matches!(
            Checkpoint::from_bytes(&bad),
            Err(CheckpointError::Corrupt("trailing bytes"))
        ));

        // lying param count (claims more than the buffer holds)
        let mut bad = full.clone();
        let huge = u64::MAX.to_le_bytes();
        let param_count_off = 4 + 4 + 8 + 7 * 8;
        bad[param_count_off..param_count_off + 8].copy_from_slice(&huge);
        assert!(matches!(
            Checkpoint::from_bytes(&bad),
            Err(CheckpointError::Corrupt(_))
        ));

        // missing file
        assert!(matches!(
            Checkpoint::load(&dir.join("nope.dshk")),
            Err(CheckpointError::Io(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn schedule_decides_save_points_and_layout() {
        let sched = CheckpointSchedule::every(10).with_run_root("/nonexistent-root");
        assert!(!sched.should_save(0));
        assert!(sched.should_save(10));
        assert!(!sched.should_save(15));
        assert!(sched.should_save(100));
        assert_eq!(sched.interval(), 10);
        assert_eq!(
            sched.checkpoint_path(0xD5_5EED, 20),
            PathBuf::from(format!("/nonexistent-root/run-{}/step-20.dshk", 0xD5_5EED))
        );
    }
}
