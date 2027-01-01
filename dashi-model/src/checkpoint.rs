//! Checkpoint formats (DSHK v1 + v2) + the append-only chronology sidecar.
//!
//! v2 is the resume-capable checkpoint; v1 files still decode unchanged
//! (version dispatch on the header). What changed and why:
//!
//! - **v1** stored the chronology as a growing prefix INSIDE every
//!   checkpoint — O(K²) duplication across a run (the grok-long stream
//!   carried ~144 MB of repeated prefixes). **v2** moves the chronology to
//!   ONE append-only sidecar log per run (`run-<seed>/chronology.dshl`,
//!   format `DSHL`) and stores a RANGE REFERENCE
//!   ([`ChronRef`]: first step + record count) in each checkpoint. The
//!   per-checkpoint cost becomes O(params), the run's chronology is stored
//!   exactly once.
//! - **v2 adds resume-grade checkpoints**: the dense `step-<n>.dshk` files
//!   stay MODEL-ONLY (v1 content minus the chronology); the sparse
//!   `resume-<n>.dshk` schedule additionally stores the AdamW moments
//!   (m, v) as RAW f32 BITS plus the step count — exact bits, never f16 or
//!   lossy, or resume silently becomes a new trajectory.
//!   [`Checkpoint::load_resume`] rebuilds (model, optimizer state);
//!   bit-identical continuation is gated end-to-end (fresh process,
//!   per-step losses, params, and the next checkpoint bytes).
//!
//! Corruption is always an error, never a panic: a half-written file is a
//! filesystem fact the rig reports. The sidecar's recovery stance: a
//! resume point at step N requires exactly N records — a tail beyond N
//! (a crash between the record append and the checkpoint save) is
//! TRUNCATED and recomputed bit-identically, because determinism makes the
//! tail regenerable; a log SHORTER than N cannot back the checkpoint and
//! is an error.
//!
//! Byte layouts, all little-endian:
//!
//! ```text
//! DSHK v1 (unchanged, read-only today):
//!   "DSHK" | u32 version=1 | u64 step | 7×u64 config | u64 param_count
//!   | param_count×f32 bits | u64 n_records | n_records× record
//! DSHK v2 (recorded streams decode unchanged):
//!   "DSHK" | u32 version=2 | u64 step | 7×u64 config | u64 param_count
//!   | param_count×f32 bits
//!   | u64 chron_first_step | u64 chron_count      (the sidecar range)
//!   | u64 has_opt
//!   [has_opt=1] | u64 opt_step_count | param_count×f32 bits (m) | param_count×f32 bits (v)
//! DSHK v3 (the writer since the ternary round; identical to v2 except
//! the config carries an 8th u64 — `ternary`, 0/1 — so a checkpoint
//! rebuilds the exact weight path it recorded; v1/v2 decode to
//! ternary=false, which is every file ever recorded before the flag):
//!   "DSHK" | u32 version=3 | u64 step | 8×u64 config | ... (v2 body)
//! DSHL v1 (the sidecar log):
//!   "DSHL" | u32 version=1 | records to EOF
//! record (shared by v1-embedded and the sidecar):
//!   u64 step | u64 batch_index | f32 bits loss | u64 n_pos | n_pos×f32 bits
//! ```

use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};

use dashi_opt::AdamWState;

use crate::chronology::{LossChronology, StepRecord};
use crate::tiny::{TinyConfig, TinyModel};

const MAGIC: [u8; 4] = *b"DSHK";
const VERSION_V1: u32 = 1;
const VERSION_V2: u32 = 2;
const VERSION_V3: u32 = 3;

const LOG_MAGIC: [u8; 4] = *b"DSHL";
const LOG_VERSION: u32 = 1;

/// Which config decoder a v2-family body uses (v2 = the 7-field legacy
/// config, v3 = the 8-field ternary config).
enum ConfigDecoder {
    Legacy,
    V3,
}

/// Which sidecar records a v2 checkpoint covers: steps
/// `first_step .. first_step + count` of the run's `chronology.dshl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChronRef {
    pub first_step: u64,
    pub count: u64,
}

/// One serialized training state (DSHK v2). Model-only when `opt` is
/// `None` (the dense inspection stream); resume-grade when `Some` (the
/// sparse `resume-<n>.dshk` stream).
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// Completed steps at save time (params are post-`step`-update).
    pub step: u64,
    pub config: TinyConfig,
    /// Raw parameter bits, flat ParamStore order (manifest order is a pure
    /// function of `config`, so the file is self-describing).
    pub params: Vec<f32>,
    /// The sidecar range this checkpoint's chronology lives in.
    pub chron: ChronRef,
    /// AdamW moments + step count (resume-grade files only).
    pub opt: Option<AdamWState>,
}

/// The v1 on-disk content, decoded verbatim — legacy files stay loadable.
#[derive(Debug, Clone)]
pub struct V1Checkpoint {
    pub step: u64,
    pub config: TinyConfig,
    pub params: Vec<f32>,
    pub chronology: LossChronology,
}

/// A checkpoint file's decoded content, dispatched on the format version.
#[derive(Debug, Clone)]
pub enum LoadedCheckpoint {
    V1(V1Checkpoint),
    V2(Checkpoint),
}

/// Everything a driver needs to resume a run from a resume-grade file.
#[derive(Debug)]
pub struct ResumePoint {
    pub step: u64,
    pub config: TinyConfig,
    pub chron: ChronRef,
    pub model: TinyModel,
    pub opt_state: AdamWState,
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

#[derive(Debug)]
pub enum ChronologyError {
    Io(std::io::Error),
    Corrupt(&'static str),
}

impl fmt::Display for ChronologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChronologyError::Io(e) => write!(f, "chronology log io: {e}"),
            ChronologyError::Corrupt(why) => write!(f, "corrupt chronology log: {why}"),
        }
    }
}

impl std::error::Error for ChronologyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ChronologyError::Io(e) => Some(e),
            ChronologyError::Corrupt(_) => None,
        }
    }
}

impl From<std::io::Error> for ChronologyError {
    fn from(e: std::io::Error) -> Self {
        ChronologyError::Io(e)
    }
}

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn checked_len(n: usize, elem: usize) -> Result<usize, &'static str> {
    n.checked_mul(elem).ok_or("element count overflows usize")
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Cursor { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("length field overflows")?;
        if end > self.buf.len() {
            return Err("truncated");
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32le(&mut self) -> Result<u32, &'static str> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64le(&mut self) -> Result<u64, &'static str> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    /// A `usize` serialized as u64 — rejected if it does not round-trip.
    fn usize64(&mut self) -> Result<usize, &'static str> {
        let v = self.u64le()?;
        let n = v as usize;
        if n as u64 != v {
            return Err("length field exceeds usize");
        }
        Ok(n)
    }

    fn f32_bits_vec(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        let bytes = self.take(checked_len(n, 4)?)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect())
    }
}

fn encode_record(b: &mut Vec<u8>, r: &StepRecord) {
    put_u64(b, r.step);
    put_u64(b, r.batch_index);
    b.extend_from_slice(&r.loss.to_bits().to_le_bytes());
    put_u64(b, r.per_position.len() as u64);
    for &l in &r.per_position {
        b.extend_from_slice(&l.to_bits().to_le_bytes());
    }
}

fn decode_record(c: &mut Cursor) -> Result<StepRecord, &'static str> {
    let step = c.u64le()?;
    let batch_index = c.u64le()?;
    let loss = f32::from_bits(c.u32le()?);
    let n_pos = c.usize64()?;
    let per_position = c.f32_bits_vec(n_pos)?;
    Ok(StepRecord {
        step,
        batch_index,
        loss,
        per_position,
    })
}

fn encode_config(b: &mut Vec<u8>, config: &TinyConfig) {
    put_u64(b, config.vocab as u64);
    put_u64(b, config.d_model as u64);
    put_u64(b, config.n_heads as u64);
    put_u64(b, config.n_layers as u64);
    put_u64(b, config.d_ff as u64);
    put_u64(b, config.max_seq as u64);
    put_u64(b, config.seed);
    put_u64(b, config.ternary as u64);
}

/// The v1/v2 config decoder (7 fields). Files recorded before the
/// ternary flag exist only in the f32 weight path, so `ternary: false`
/// is not a default — it is the value every v1/v2 byte on disk asserts.
fn decode_config_legacy(c: &mut Cursor) -> Result<TinyConfig, &'static str> {
    Ok(TinyConfig {
        vocab: c.usize64()?,
        d_model: c.usize64()?,
        n_heads: c.usize64()?,
        n_layers: c.usize64()?,
        d_ff: c.usize64()?,
        max_seq: c.usize64()?,
        seed: c.u64le()?,
        ternary: false,
    })
}

/// The v3 config decoder (8 fields — the ternary flag in config slot 8).
fn decode_config_v3(c: &mut Cursor) -> Result<TinyConfig, &'static str> {
    let mut config = decode_config_legacy(c)?;
    let ternary = c.u64le()?;
    if ternary > 1 {
        return Err("ternary flag must be 0 or 1");
    }
    config.ternary = ternary == 1;
    Ok(config)
}

impl Checkpoint {
    /// The exact v3 file bytes — a pure function of the checkpoint content,
    /// so identical runs write identical files.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&MAGIC);
        b.extend_from_slice(&VERSION_V3.to_le_bytes());
        put_u64(&mut b, self.step);
        encode_config(&mut b, &self.config);
        put_u64(&mut b, self.params.len() as u64);
        for &p in &self.params {
            b.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        put_u64(&mut b, self.chron.first_step);
        put_u64(&mut b, self.chron.count);
        match &self.opt {
            None => put_u64(&mut b, 0),
            Some(st) => {
                put_u64(&mut b, 1);
                put_u64(&mut b, st.step_count);
                for &m in &st.m {
                    b.extend_from_slice(&m.to_bits().to_le_bytes());
                }
                for &v in &st.v {
                    b.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
        }
        b
    }

    /// Parse file bytes, dispatching on the version: v1 decodes to the
    /// self-contained [`V1Checkpoint`], v2/v3 to [`Checkpoint`] (v3
    /// carries the ternary flag; v1/v2 decode to the f32 path every
    /// pre-flag file records). Rejects bad magic, unknown versions,
    /// truncation and trailing garbage — never panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<LoadedCheckpoint, CheckpointError> {
        let bad = |why| CheckpointError::Corrupt(why);
        let mut c = Cursor::new(bytes);
        if c.take(4).map_err(bad)? != MAGIC {
            return Err(bad("bad magic"));
        }
        let version = c.u32le().map_err(bad)?;
        match version {
            VERSION_V1 => Self::decode_v1(&mut c)
                .map_err(bad)
                .map(LoadedCheckpoint::V1),
            VERSION_V2 => Self::decode_v2(&mut c, ConfigDecoder::Legacy)
                .map_err(bad)
                .map(LoadedCheckpoint::V2),
            VERSION_V3 => Self::decode_v2(&mut c, ConfigDecoder::V3)
                .map_err(bad)
                .map(LoadedCheckpoint::V2),
            _ => Err(bad("unsupported version")),
        }
    }

    fn decode_v1(c: &mut Cursor) -> Result<V1Checkpoint, &'static str> {
        let step = c.u64le()?;
        let config = decode_config_legacy(c)?;
        let n_params = c.usize64()?;
        let params = c.f32_bits_vec(n_params)?;
        let n_records = c.usize64()?;
        let mut per_step = Vec::with_capacity(n_records.min(4096));
        for _ in 0..n_records {
            per_step.push(decode_record(c)?);
        }
        if c.pos != c.buf.len() {
            return Err("trailing bytes");
        }
        Ok(V1Checkpoint {
            step,
            config,
            params,
            chronology: LossChronology { per_step },
        })
    }

    fn decode_v2(c: &mut Cursor, cfg: ConfigDecoder) -> Result<Checkpoint, &'static str> {
        let step = c.u64le()?;
        let config = match cfg {
            ConfigDecoder::Legacy => decode_config_legacy(c)?,
            ConfigDecoder::V3 => decode_config_v3(c)?,
        };
        let n_params = c.usize64()?;
        let params = c.f32_bits_vec(n_params)?;
        let first_step = c.u64le()?;
        let count = c.u64le()?;
        let has_opt = c.u64le()?;
        let opt = match has_opt {
            0 => None,
            1 => {
                let step_count = c.u64le()?;
                let m = c.f32_bits_vec(n_params)?;
                let v = c.f32_bits_vec(n_params)?;
                if step_count != step {
                    return Err("optimizer step_count disagrees with checkpoint step");
                }
                Some(AdamWState { step_count, m, v })
            }
            _ => return Err("bad has_opt flag"),
        };
        if c.pos != c.buf.len() {
            return Err("trailing bytes");
        }
        Ok(Checkpoint {
            step,
            config,
            params,
            chron: ChronRef { first_step, count },
            opt,
        })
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

    /// Load a file, dispatching on the version (see [`from_bytes`]).
    pub fn load(path: &Path) -> Result<LoadedCheckpoint, CheckpointError> {
        let bytes = std::fs::read(path)?;
        Checkpoint::from_bytes(&bytes)
    }

    /// Load a resume-grade checkpoint and rebuild the model + optimizer
    /// state. Errors — never panics — on v1 files (no moments), model-only
    /// files, and state that disagrees with the file's own step/param
    /// count (the manifest-length mismatch `from_params` would panic on is
    /// caught here first).
    pub fn load_resume(path: &Path) -> Result<ResumePoint, CheckpointError> {
        let bytes = std::fs::read(path)?;
        match Checkpoint::from_bytes(&bytes)? {
            LoadedCheckpoint::V1 { .. } => Err(CheckpointError::Corrupt(
                "v1 checkpoints carry no optimizer state — cannot resume",
            )),
            LoadedCheckpoint::V2(ck) => {
                let opt = ck.opt.ok_or(CheckpointError::Corrupt(
                    "model-only checkpoint — resume needs a resume-grade file with moments",
                ))?;
                let manifest_len = TinyModel::new(ck.config.clone()).params.param_count();
                if ck.params.len() != manifest_len {
                    return Err(CheckpointError::Corrupt(
                        "parameter count disagrees with the config's manifest",
                    ));
                }
                let model = TinyModel::from_params(ck.config.clone(), ck.params);
                Ok(ResumePoint {
                    step: ck.step,
                    config: ck.config,
                    chron: ck.chron,
                    model,
                    opt_state: opt,
                })
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The chronology sidecar log (DSHL)
// ---------------------------------------------------------------------------

/// The run's append-only chronology log. One writer per run; every record
/// is flushed on append so a crash never leaves a torn record that looks
/// complete.
pub struct ChronologyLog {
    file: std::fs::File,
}

impl ChronologyLog {
    /// Start a FRESH log: the path must not exist or be empty (a non-empty
    /// log means a run already lives here — restart is a driver error, not
    /// an overwrite).
    pub fn create(path: &Path) -> Result<Self, ChronologyError> {
        let bad = |why| ChronologyError::Corrupt(why);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        if let Ok(meta) = std::fs::metadata(path) {
            if meta.len() > 0 {
                return Err(bad(
                    "log already exists and is non-empty — resume instead of restarting",
                ));
            }
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        let mut hdr = Vec::with_capacity(8);
        hdr.extend_from_slice(&LOG_MAGIC);
        hdr.extend_from_slice(&LOG_VERSION.to_le_bytes());
        file.write_all(&hdr)?;
        file.flush()?;
        Ok(ChronologyLog { file })
    }

    /// Validate the header and open an EXISTING log for append (the resume
    /// path — the record count is the driver's business, checked against
    /// the resume point before any append).
    pub fn open_append(path: &Path) -> Result<Self, ChronologyError> {
        let bad = |why| ChronologyError::Corrupt(why);
        let mut head = [0u8; 8];
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .read(true)
            .open(path)?;
        use std::io::Read;
        file.read_exact(&mut head).map_err(ChronologyError::Io)?;
        if head[..4] != LOG_MAGIC {
            return Err(bad("bad magic"));
        }
        if u32::from_le_bytes([head[4], head[5], head[6], head[7]]) != LOG_VERSION {
            return Err(bad("unsupported version"));
        }
        Ok(ChronologyLog { file })
    }

    pub fn append(&mut self, rec: &StepRecord) -> Result<(), ChronologyError> {
        let mut buf = Vec::with_capacity(24 + rec.per_position.len() * 4);
        encode_record(&mut buf, rec);
        self.file.write_all(&buf)?;
        self.file.flush()?;
        Ok(())
    }
}

fn skip_log_header(c: &mut Cursor) -> Result<(), &'static str> {
    if c.take(4)? != LOG_MAGIC {
        return Err("bad magic");
    }
    if c.u32le()? != LOG_VERSION {
        return Err("unsupported version");
    }
    Ok(())
}

/// Count the complete records, validating that record `i` carries step `i`
/// (the log's contiguity invariant). A torn tail is an error — the log is
/// meant to be recovered from a resume checkpoint, not edited.
pub fn log_record_count(path: &Path) -> Result<u64, ChronologyError> {
    let bad = |why: &'static str| ChronologyError::Corrupt(why);
    let bytes = std::fs::read(path)?;
    let mut c = Cursor::new(&bytes);
    skip_log_header(&mut c).map_err(bad)?;
    let mut count = 0u64;
    while c.pos < bytes.len() {
        let rec = decode_record(&mut c).map_err(bad)?;
        if rec.step != count {
            return Err(bad("record steps not contiguous from 0"));
        }
        count += 1;
    }
    Ok(count)
}

/// Read records `first_step .. first_step + count` — the range a v2
/// checkpoint references. Errors when the log is short, discontinuous, or
/// the range is out of bounds.
pub fn read_range(path: &Path, first: u64, count: u64) -> Result<LossChronology, ChronologyError> {
    let bad = |why: &'static str| ChronologyError::Corrupt(why);
    let bytes = std::fs::read(path)?;
    let mut c = Cursor::new(&bytes);
    skip_log_header(&mut c).map_err(bad)?;
    let mut per_step = Vec::new();
    let mut idx = 0u64;
    while c.pos < bytes.len() {
        if per_step.len() as u64 == count {
            break;
        }
        let rec = decode_record(&mut c).map_err(bad)?;
        if rec.step != idx {
            return Err(bad("record steps not contiguous from 0"));
        }
        if idx >= first {
            per_step.push(rec);
        }
        idx += 1;
    }
    if per_step.len() as u64 != count {
        return Err(bad("log is shorter than the referenced range"));
    }
    Ok(LossChronology { per_step })
}

/// Truncate the log to its first `keep` records — the crash-recovery
/// stance: records past the resume point are dropped and recomputed
/// bit-identically (determinism makes the tail regenerable). Errors when
/// the log holds fewer than `keep` records (the log cannot back the
/// checkpoint).
pub fn truncate_to(path: &Path, keep: u64) -> Result<(), ChronologyError> {
    let bad = |why: &'static str| ChronologyError::Corrupt(why);
    let bytes = std::fs::read(path)?;
    let mut c = Cursor::new(&bytes);
    skip_log_header(&mut c).map_err(bad)?;
    let mut offset = c.pos as u64;
    for i in 0..keep {
        if c.pos >= bytes.len() {
            return Err(bad("log holds fewer records than the resume point claims"));
        }
        let rec = decode_record(&mut c).map_err(bad)?;
        if rec.step != i {
            return Err(bad("record steps not contiguous from 0"));
        }
        offset = c.pos as u64;
    }
    let file = std::fs::OpenOptions::new().write(true).open(path)?;
    file.set_len(offset)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Schedules
// ---------------------------------------------------------------------------

/// Which steps get a checkpoint, and where the files live.
#[derive(Debug, Clone)]
pub struct CheckpointSchedule {
    every: u64,
    resume_every: Option<u64>,
    run_root: PathBuf,
}

impl CheckpointSchedule {
    /// Dense model-only checkpoints every `n_steps` completed steps.
    /// Panics on `n_steps == 0` (a schedule that never fires is a
    /// configuration bug, and "every 0 steps" has no meaning).
    pub fn every(n_steps: u64) -> Self {
        assert!(n_steps >= 1, "checkpoint interval must be >= 1");
        CheckpointSchedule {
            every: n_steps,
            resume_every: None,
            run_root: PathBuf::from("."),
        }
    }

    /// Additionally write resume-grade checkpoints (with AdamW moments)
    /// every `m` completed steps as `run-<seed>/resume-<n>.dshk`.
    pub fn with_resume_every(mut self, m_steps: u64) -> Self {
        assert!(m_steps >= 1, "resume interval must be >= 1");
        self.resume_every = Some(m_steps);
        self
    }

    /// The directory `run-<seed>/step-<n>.dshk` files live under.
    pub fn with_run_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.run_root = root.into();
        self
    }

    pub fn interval(&self) -> u64 {
        self.every
    }

    pub fn resume_interval(&self) -> Option<u64> {
        self.resume_every
    }

    /// Whether a dense save fires after `completed_steps` updates. Step 0
    /// (the un-trained init) is never a save point — a checkpoint always
    /// records at least one update.
    pub fn should_save(&self, completed_steps: u64) -> bool {
        completed_steps > 0 && completed_steps % self.every == 0
    }

    /// Whether a resume-grade save fires after `completed_steps` updates.
    pub fn should_save_resume(&self, completed_steps: u64) -> bool {
        match self.resume_every {
            Some(m) => completed_steps > 0 && completed_steps % m == 0,
            None => false,
        }
    }

    /// `run-<seed>/step-<n>.dshk` under the run root.
    pub fn checkpoint_path(&self, seed: u64, completed_steps: u64) -> PathBuf {
        self.run_dir(seed)
            .join(format!("step-{completed_steps}.dshk"))
    }

    /// `run-<seed>/resume-<n>.dshk` under the run root.
    pub fn resume_path(&self, seed: u64, completed_steps: u64) -> PathBuf {
        self.run_dir(seed)
            .join(format!("resume-{completed_steps}.dshk"))
    }

    /// `run-<seed>/chronology.dshl` — the run's sidecar log.
    pub fn chronology_log_path(&self, seed: u64) -> PathBuf {
        self.run_dir(seed).join("chronology.dshl")
    }

    pub fn run_dir(&self, seed: u64) -> PathBuf {
        self.run_root.join(format!("run-{seed}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiny::TinyConfig;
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
            ternary: false,
        }
    }

    fn tern_config() -> TinyConfig {
        TinyConfig {
            ternary: true,
            ..tiny_config()
        }
    }

    fn demo_records() -> Vec<StepRecord> {
        let mut rng = SplitMix64::new(0xF05511);
        (0..3u64)
            .map(|s| {
                let per_position: Vec<f32> = (0..5).map(|_| rng.uniform(0.0, 4.0)).collect();
                let loss = per_position.iter().sum::<f32>() / per_position.len() as f32;
                StepRecord {
                    step: s,
                    batch_index: s * 7 + 1,
                    loss,
                    per_position,
                }
            })
            .collect()
    }

    fn demo_params() -> Vec<f32> {
        TinyModel::new(tiny_config()).params.data().to_vec()
    }

    /// The v1 wire format, preserved verbatim from the v1 encoder so legacy
    /// files decode unchanged (the fixture writer the compat gate consumes).
    /// The v1 config is the 7-field legacy layout — the ternary flag does
    /// not exist in v1/v2 bytes (they decode to the f32 path).
    fn encode_v1(
        step: u64,
        config: &TinyConfig,
        params: &[f32],
        chronology: &LossChronology,
    ) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"DSHK");
        b.extend_from_slice(&1u32.to_le_bytes());
        put_u64(&mut b, step);
        put_u64(&mut b, config.vocab as u64);
        put_u64(&mut b, config.d_model as u64);
        put_u64(&mut b, config.n_heads as u64);
        put_u64(&mut b, config.n_layers as u64);
        put_u64(&mut b, config.d_ff as u64);
        put_u64(&mut b, config.max_seq as u64);
        put_u64(&mut b, config.seed);
        put_u64(&mut b, params.len() as u64);
        for &p in params {
            b.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        put_u64(&mut b, chronology.per_step.len() as u64);
        for r in &chronology.per_step {
            encode_record(&mut b, r);
        }
        b
    }

    /// The house scratch convention: /tmp/opencode when present, the platform
    /// temp dir otherwise; kilobyte-scale files, removed best-effort.
    fn scratch_dir(tag: &str) -> PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!(
            "dashi-checkpoint-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn v2_roundtrip_is_bit_exact_model_only_and_resume_grade() {
        let params = demo_params();
        let mut rng = SplitMix64::new(0x0F7_5EED);
        let m: Vec<f32> = (0..params.len()).map(|_| rng.uniform(-0.1, 0.1)).collect();
        let v: Vec<f32> = (0..params.len()).map(|_| rng.uniform(0.0, 0.01)).collect();

        let model_only = Checkpoint {
            step: 10,
            config: tiny_config(),
            params: params.clone(),
            chron: ChronRef {
                first_step: 0,
                count: 10,
            },
            opt: None,
        };
        let loaded = match Checkpoint::from_bytes(&model_only.to_bytes()).unwrap() {
            LoadedCheckpoint::V2(ck) => ck,
            other => panic!("expected v2, got {other:?}"),
        };
        assert_eq!(loaded.step, 10);
        assert_eq!(
            loaded.chron,
            ChronRef {
                first_step: 0,
                count: 10
            }
        );
        assert!(loaded.opt.is_none());
        for (a, b) in loaded.params.iter().zip(&params) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(loaded.to_bytes(), model_only.to_bytes());

        let resume_grade = Checkpoint {
            step: 10,
            config: tiny_config(),
            params: params.clone(),
            chron: ChronRef {
                first_step: 0,
                count: 10,
            },
            opt: Some(AdamWState {
                step_count: 10,
                m: m.clone(),
                v: v.clone(),
            }),
        };
        let loaded = match Checkpoint::from_bytes(&resume_grade.to_bytes()).unwrap() {
            LoadedCheckpoint::V2(ck) => ck,
            other => panic!("expected v2, got {other:?}"),
        };
        let st = loaded.opt.unwrap();
        assert_eq!(st.step_count, 10);
        assert_eq!(st.m.len(), params.len());
        for (a, b) in st.m.iter().zip(&m) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in st.v.iter().zip(&v) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // the model-only and resume-grade files share their prefix: only the
        // has_opt tail differs, and by exactly the moments' bytes
        assert_eq!(
            model_only.to_bytes().len() + 8 + params.len() * 8,
            resume_grade.to_bytes().len()
        );
    }

    #[test]
    fn v1_fixture_decodes_unchanged() {
        let params = demo_params();
        let chronology = LossChronology {
            per_step: demo_records(),
        };
        let v1_bytes = encode_v1(3, &tiny_config(), &params, &chronology);

        let loaded = match Checkpoint::from_bytes(&v1_bytes).unwrap() {
            LoadedCheckpoint::V1(v1) => v1,
            other => panic!("expected v1, got {other:?}"),
        };
        assert_eq!(loaded.step, 3);
        assert_eq!(loaded.config.seed, tiny_config().seed);
        assert_eq!(loaded.params.len(), params.len());
        for (a, b) in loaded.params.iter().zip(&params) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(loaded.chronology.records().len(), 3);
        for (a, b) in loaded.chronology.records().iter().zip(demo_records()) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.batch_index, b.batch_index);
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
            assert_eq!(a.per_position, b.per_position);
        }

        // and it round-trips through save/load like any file
        let dir = scratch_dir("v1-compat");
        let path = dir.join("step-3.dshk");
        std::fs::write(&path, &v1_bytes).unwrap();
        match Checkpoint::load(&path).unwrap() {
            LoadedCheckpoint::V1(v1) => assert_eq!(v1.step, 3),
            other => panic!("expected v1, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The v3 writer carries the ternary flag in config slot 8, so a
    /// checkpoint rebuilds the exact weight path it recorded — the
    /// manifest-addressed parameter vector is meaningless without it
    /// (the ternary manifest is longer than the f32 one at the same
    /// dims, and load_resume's count check would otherwise fire on the
    /// run's OWN checkpoints).
    #[test]
    fn v3_ternary_config_roundtrips() {
        let mut rng = SplitMix64::new(0x7E2_7E2);
        let params: Vec<f32> = (0..TinyModel::new(tern_config()).params.param_count())
            .map(|_| rng.uniform(-0.05, 0.05))
            .collect();
        let ck = Checkpoint {
            step: 4,
            config: tern_config(),
            params,
            chron: ChronRef {
                first_step: 0,
                count: 4,
            },
            opt: None,
        };
        let loaded = match Checkpoint::from_bytes(&ck.to_bytes()).unwrap() {
            LoadedCheckpoint::V2(c) => c,
            other => panic!("expected the v2-family, got {other:?}"),
        };
        assert!(loaded.config.ternary);
        assert_eq!(loaded.to_bytes(), ck.to_bytes());
        // and the f32 flag round-trips through the same v3 writer
        let ck = Checkpoint {
            step: 4,
            config: tiny_config(),
            params: demo_params(),
            chron: ChronRef {
                first_step: 0,
                count: 4,
            },
            opt: None,
        };
        let loaded = match Checkpoint::from_bytes(&ck.to_bytes()).unwrap() {
            LoadedCheckpoint::V2(c) => c,
            other => panic!("expected the v2-family, got {other:?}"),
        };
        assert!(!loaded.config.ternary);

        // a corrupted ternary flag fails closed, never a silent default
        let mut bad = ck.to_bytes();
        let flag_off = 4 + 4 + 8 + 7 * 8;
        bad[flag_off..flag_off + 8].copy_from_slice(&7u64.to_le_bytes());
        assert!(Checkpoint::from_bytes(&bad).is_err());
    }

    /// A v2 body (the 7-field legacy config) decodes onto the f32 path:
    /// every file recorded before the ternary flag asserts ternary=false
    /// by construction, so old streams keep loading unchanged.
    #[test]
    fn v2_body_decodes_to_the_f32_path() {
        let params = demo_params();
        let mut b = Vec::new();
        b.extend_from_slice(b"DSHK");
        b.extend_from_slice(&2u32.to_le_bytes());
        put_u64(&mut b, 7);
        // the legacy 7-field config (tiny_config with ternary stripped)
        let c = tiny_config();
        put_u64(&mut b, c.vocab as u64);
        put_u64(&mut b, c.d_model as u64);
        put_u64(&mut b, c.n_heads as u64);
        put_u64(&mut b, c.n_layers as u64);
        put_u64(&mut b, c.d_ff as u64);
        put_u64(&mut b, c.max_seq as u64);
        put_u64(&mut b, c.seed);
        put_u64(&mut b, params.len() as u64);
        for &p in &params {
            b.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        put_u64(&mut b, 0);
        put_u64(&mut b, 7);
        put_u64(&mut b, 0);
        let loaded = match Checkpoint::from_bytes(&b).unwrap() {
            LoadedCheckpoint::V2(c) => c,
            other => panic!("expected the v2-family, got {other:?}"),
        };
        assert!(!loaded.config.ternary);
        assert_eq!(loaded.params.len(), params.len());
    }

    #[test]
    fn truncated_and_corrupt_files_error_not_panic() {
        let dir = scratch_dir("corrupt");
        let path = dir.join("step-3.dshk");
        let ckpt = Checkpoint {
            step: 3,
            config: tiny_config(),
            params: demo_params(),
            chron: ChronRef {
                first_step: 0,
                count: 3,
            },
            opt: None,
        };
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
        // v3 layout: magic(4) + version(4) + step(8) + 8×u64 config
        let param_count_off = 4 + 4 + 8 + 8 * 8;
        bad[param_count_off..param_count_off + 8].copy_from_slice(&huge);
        assert!(matches!(
            Checkpoint::from_bytes(&bad),
            Err(CheckpointError::Corrupt(_))
        ));

        // bad has_opt flag
        let mut bad = full.clone();
        let has_opt_off = full.len() - 8;
        bad[has_opt_off..has_opt_off + 8].copy_from_slice(&7u64.to_le_bytes());
        assert!(matches!(
            Checkpoint::from_bytes(&bad),
            Err(CheckpointError::Corrupt("bad has_opt flag"))
        ));

        // resume-grade file whose moments' step_count disagrees with step
        let params = demo_params();
        let lying = Checkpoint {
            step: 5,
            config: tiny_config(),
            params: params.clone(),
            chron: ChronRef {
                first_step: 0,
                count: 5,
            },
            opt: Some(AdamWState {
                step_count: 4,
                m: vec![0.0; params.len()],
                v: vec![0.0; params.len()],
            }),
        };
        assert!(matches!(
            Checkpoint::from_bytes(&lying.to_bytes()),
            Err(CheckpointError::Corrupt(
                "optimizer step_count disagrees with checkpoint step"
            ))
        ));

        // missing file
        assert!(matches!(
            Checkpoint::load(&dir.join("nope.dshk")),
            Err(CheckpointError::Io(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_resume_rebuilds_model_and_state_and_rejects_bad_files() {
        let dir = scratch_dir("load-resume");
        let params = demo_params();
        let ck = Checkpoint {
            step: 7,
            config: tiny_config(),
            params: params.clone(),
            chron: ChronRef {
                first_step: 0,
                count: 7,
            },
            opt: Some(AdamWState {
                step_count: 7,
                m: vec![0.25; params.len()],
                v: vec![0.5; params.len()],
            }),
        };
        let path = dir.join("resume-7.dshk");
        ck.save(&path).unwrap();

        let rp = Checkpoint::load_resume(&path).unwrap();
        assert_eq!(rp.step, 7);
        assert_eq!(rp.opt_state.step_count, 7);
        assert_eq!(rp.model.params.data(), params.as_slice());
        assert_eq!(rp.opt_state.m, vec![0.25; params.len()]);

        // model-only files cannot resume
        let model_only = Checkpoint {
            step: 7,
            config: tiny_config(),
            params: params.clone(),
            chron: ChronRef {
                first_step: 0,
                count: 7,
            },
            opt: None,
        };
        let mo_path = dir.join("step-7.dshk");
        model_only.save(&mo_path).unwrap();
        assert!(matches!(
            Checkpoint::load_resume(&mo_path),
            Err(CheckpointError::Corrupt(
                "model-only checkpoint — resume needs a resume-grade file with moments"
            ))
        ));

        // v1 files cannot resume (no moments)
        let v1_bytes = encode_v1(7, &tiny_config(), &params, &LossChronology::new());
        let v1_path = dir.join("v1.dshk");
        std::fs::write(&v1_path, &v1_bytes).unwrap();
        assert!(matches!(
            Checkpoint::load_resume(&v1_path),
            Err(CheckpointError::Corrupt(_))
        ));

        // params that disagree with the config's manifest
        let mut short = ck.clone();
        short.params.pop();
        short.opt = None;
        let short_path = dir.join("short.dshk");
        short.save(&short_path).unwrap();
        // model-only load reports it; a resume-grade one is caught in load_resume
        let mut short_resume = ck.clone();
        short_resume.params.pop();
        // keep moment lengths consistent with the (short) param count
        let n = short_resume.params.len();
        short_resume.opt = Some(AdamWState {
            step_count: 7,
            m: vec![0.0; n],
            v: vec![0.0; n],
        });
        short_resume.save(&dir.join("short-resume.dshk")).unwrap();
        assert!(matches!(
            Checkpoint::load_resume(&dir.join("short-resume.dshk")),
            Err(CheckpointError::Corrupt(
                "parameter count disagrees with the config's manifest"
            ))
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
        assert_eq!(sched.resume_interval(), None);
        assert!(!sched.should_save_resume(100));
        assert_eq!(
            sched.checkpoint_path(0xD5_5EED, 20),
            PathBuf::from(format!("/nonexistent-root/run-{}/step-20.dshk", 0xD5_5EED))
        );

        let resched = CheckpointSchedule::every(10)
            .with_resume_every(5)
            .with_run_root("/r");
        assert_eq!(resched.resume_interval(), Some(5));
        assert!(resched.should_save_resume(10));
        assert!(!resched.should_save_resume(12));
        assert_eq!(
            resched.resume_path(7, 15),
            PathBuf::from("/r/run-7/resume-15.dshk")
        );
        assert_eq!(
            resched.chronology_log_path(7),
            PathBuf::from("/r/run-7/chronology.dshl")
        );
    }

    #[test]
    fn sidecar_log_append_read_count_and_truncate() {
        let dir = scratch_dir("sidecar");
        let log_path = dir.join("chronology.dshl");

        let mut log = ChronologyLog::create(&log_path).unwrap();
        for r in demo_records() {
            log.append(&r).unwrap();
        }
        drop(log);

        assert_eq!(log_record_count(&log_path).unwrap(), 3);

        let range = read_range(&log_path, 1, 2).unwrap();
        assert_eq!(range.records().len(), 2);
        assert_eq!(range.records()[0].step, 1);
        assert_eq!(range.records()[1].step, 2);
        for (a, b) in range.records().iter().zip(&demo_records()[1..]) {
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
            assert_eq!(a.per_position, b.per_position);
        }

        // out-of-range reads fail closed
        assert!(read_range(&log_path, 1, 5).is_err());
        assert!(read_range(&log_path, 5, 1).is_err());

        // truncation keeps the prefix and drops the tail
        truncate_to(&log_path, 2).unwrap();
        assert_eq!(log_record_count(&log_path).unwrap(), 2);
        let kept = read_range(&log_path, 0, 2).unwrap();
        for (a, b) in kept.records().iter().zip(&demo_records()) {
            assert_eq!(a.loss.to_bits(), b.loss.to_bits());
        }
        assert!(truncate_to(&log_path, 5).is_err());

        // a fresh log refuses to start over a non-empty one
        assert!(matches!(
            ChronologyLog::create(&log_path),
            Err(ChronologyError::Corrupt(_))
        ));

        // determinism: the same records appended to a fresh log reproduce
        // the same bytes — rebuild and compare, including against the
        // truncated one (prefix preservation)
        let mut log2 = ChronologyLog::create(&dir.join("chronology-2.dshl")).unwrap();
        for r in demo_records() {
            log2.append(&r).unwrap();
        }
        drop(log2);
        let mut full_bytes = Vec::new();
        full_bytes.extend_from_slice(b"DSHL");
        full_bytes.extend_from_slice(&1u32.to_le_bytes());
        for r in &demo_records() {
            encode_record(&mut full_bytes, r);
        }
        assert_eq!(
            std::fs::read(dir.join("chronology-2.dshl")).unwrap(),
            full_bytes
        );
        // the truncated log is exactly the first two records
        let mut two_record_bytes = Vec::new();
        two_record_bytes.extend_from_slice(b"DSHL");
        two_record_bytes.extend_from_slice(&1u32.to_le_bytes());
        for r in &demo_records()[..2] {
            encode_record(&mut two_record_bytes, r);
        }
        assert_eq!(std::fs::read(&log_path).unwrap(), two_record_bytes);

        // corrupt classes: bad magic, torn tail
        let mut bad = full_bytes.clone();
        bad[0] = b'X';
        std::fs::write(dir.join("bad-magic.dshl"), &bad).unwrap();
        assert!(matches!(
            log_record_count(dir.join("bad-magic.dshl").as_path()),
            Err(ChronologyError::Corrupt("bad magic"))
        ));

        let torn = &full_bytes[..full_bytes.len() - 3];
        std::fs::write(dir.join("torn.dshl"), torn).unwrap();
        assert!(matches!(
            log_record_count(dir.join("torn.dshl").as_path()),
            Err(ChronologyError::Corrupt("truncated"))
        ));

        // a non-contiguous record sequence (step fields out of order)
        let mut skip = Vec::new();
        skip.extend_from_slice(b"DSHL");
        skip.extend_from_slice(&1u32.to_le_bytes());
        let mut recs = demo_records();
        recs[1].step = 5;
        for r in &recs {
            encode_record(&mut skip, r);
        }
        std::fs::write(dir.join("skip.dshl"), &skip).unwrap();
        assert!(matches!(
            log_record_count(dir.join("skip.dshl").as_path()),
            Err(ChronologyError::Corrupt(
                "record steps not contiguous from 0"
            ))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
