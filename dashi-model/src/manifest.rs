//! Driver-emitted BOM run manifests.
//!
//! The manifest is the run's bill of materials, written BY THE DRIVER AT
//! LAUNCH (atomically, before step 1) — never reconstructed afterward,
//! because a BOM rebuilt from memory is a claim about an intent, not a
//! record of a fact. It carries the experiment's identity (config, seeds,
//! dataset hash), the host facts (arch, `uname -m`, glibc, rustc), and the
//! host-class fingerprint. The fingerprint is the empirical TEST of the
//! host claim; the manifest is the debuggable claim itself.
//!
//! The BOM is FUNCTIONAL, not documentary: the replay gate refuses to
//! bit-compare a replay against a recorded run whose manifest fingerprint
//! mismatches the current host (with an explicit override for band-class
//! comparisons — the class-seam rule: a seam is legal but downgrades the
//! claim from bit-class to band-class).
//!
//! Format: hand-rolled line-based text ("key: value" per line, no
//! dependencies). Parsing is strict — a truncated or corrupt manifest
//! fails the load (fail-closed provenance: an incomplete manifest must
//! fail the replay gate, so completeness self-enforces).

use std::fmt;
use std::path::Path;

use dashi_data::fingerprint::{fnv1a64, host_class_fingerprint};

pub const MANIFEST_VERSION: u32 = 1;

const HEADER: &str = "dashi-manifest: 1";

/// Host facts gathered via `std::process::Command` — each soft-fails to
/// "unavailable" (the manifest records absence, it never blocks a launch;
/// blocking is the REPLAY gate's job, which sees the gap as a mismatch
/// class).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostFacts {
    /// The compile-time target arch (`std::env::consts::ARCH`).
    pub arch: String,
    /// `uname -m` — the runtime machine (differs from `arch` under
    /// emulation/translation).
    pub uname_m: String,
    /// First line of `ldd --version` — the glibc build (libm identity).
    pub glibc: String,
    /// First line of `rustc --version` (the PATH rustc; the best available
    /// proxy for the building compiler).
    pub rustc: String,
}

fn first_line(cmd: &str, args: &[&str]) -> String {
    std::process::Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            text.lines()
                .next()
                .unwrap_or("unavailable")
                .trim()
                .to_string()
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unavailable".to_string())
}

impl HostFacts {
    /// Gather once per process — the subprocess probes are not free, and
    /// the facts cannot change under a live run (a run may change host
    /// class only via interruption + resume, recorded as a seam manifest).
    pub fn gather() -> &'static HostFacts {
        static FACTS: std::sync::OnceLock<HostFacts> = std::sync::OnceLock::new();
        FACTS.get_or_init(|| HostFacts {
            arch: std::env::consts::ARCH.to_string(),
            uname_m: first_line("uname", &["-m"]),
            glibc: first_line("ldd", &["--version"]),
            rustc: first_line("rustc", &["--version"]),
        })
    }
}

/// One run's bill of materials.
#[derive(Debug, Clone, PartialEq)]
pub struct RunManifest {
    pub tag: String,
    /// `None` for a fresh launch; `Some(n)` marks a resume segment
    /// branching from step `n` (a recorded class seam).
    pub resume_from: Option<u64>,
    pub fingerprint: u64,
    pub host: HostFacts,
    /// Ordered driver payload lines (config, train params, dataset hashes —
    /// whatever the driver records about the experiment's identity).
    pub payload: Vec<(String, String)>,
}

#[derive(Debug)]
pub enum ManifestError {
    Io(std::io::Error),
    Corrupt(&'static str),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ManifestError::Io(e) => write!(f, "manifest io: {e}"),
            ManifestError::Corrupt(why) => write!(f, "corrupt manifest: {why}"),
        }
    }
}

impl std::error::Error for ManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ManifestError::Io(e) => Some(e),
            ManifestError::Corrupt(_) => None,
        }
    }
}

impl From<std::io::Error> for ManifestError {
    fn from(e: std::io::Error) -> Self {
        ManifestError::Io(e)
    }
}

impl RunManifest {
    pub fn new(tag: impl Into<String>, resume_from: Option<u64>) -> Self {
        RunManifest {
            tag: tag.into(),
            resume_from,
            fingerprint: host_class_fingerprint(),
            host: HostFacts::gather().clone(),
            payload: Vec::new(),
        }
    }

    /// Append a payload line (ordered; duplicate keys are rejected at
    /// serialization time by construction — `to_text` would emit them, and
    /// `from_text` rejects duplicates on reload).
    pub fn payload(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.payload.push((key.into(), value.into()));
        self
    }

    /// The first payload value recorded under `key` (segments read the
    /// parent's citation lines through this — one writer, one reader).
    pub fn payload_get(&self, key: &str) -> Option<&str> {
        self.payload
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str(HEADER);
        s.push('\n');
        s.push_str(&format!("tag: {}\n", self.tag));
        match self.resume_from {
            None => s.push_str("resume_from: -\n"),
            Some(n) => s.push_str(&format!("resume_from: {n}\n")),
        }
        s.push_str(&format!("fingerprint: {:#018x}\n", self.fingerprint));
        s.push_str(&format!("host_arch: {}\n", self.host.arch));
        s.push_str(&format!("host_uname_m: {}\n", self.host.uname_m));
        s.push_str(&format!("host_glibc: {}\n", self.host.glibc));
        s.push_str(&format!("host_rustc: {}\n", self.host.rustc));
        for (k, v) in &self.payload {
            s.push_str(&format!("{k}: {v}\n"));
        }
        s
    }

    /// Strict parse: exact header line, every required core key exactly
    /// once, no duplicate keys, values well-formed. Unknown keys are kept
    /// as payload (drivers record their own identity lines) but must not
    /// collide with core keys.
    pub fn from_text(text: &str) -> Result<Self, ManifestError> {
        let bad = |why| ManifestError::Corrupt(why);
        let mut lines = text.lines();
        if lines.next() != Some(HEADER) {
            return Err(bad("bad header line"));
        }
        let mut tag: Option<String> = None;
        let mut resume_from: Option<Option<u64>> = None;
        let mut fingerprint: Option<u64> = None;
        let mut host_arch: Option<String> = None;
        let mut host_uname_m: Option<String> = None;
        let mut host_glibc: Option<String> = None;
        let mut host_rustc: Option<String> = None;
        let mut payload: Vec<(String, String)> = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let (key, value) = line
                .split_once(": ")
                .ok_or_else(|| bad("line without 'key: value' form"))?;
            if key.is_empty() {
                return Err(bad("empty key"));
            }
            if seen.iter().any(|k| k == key) {
                return Err(bad("duplicate key"));
            }
            seen.push(key.to_string());
            match key {
                "tag" => tag = Some(value.to_string()),
                "resume_from" => {
                    let v = if value == "-" {
                        None
                    } else {
                        Some(value.parse::<u64>().map_err(|_| bad("bad resume_from"))?)
                    };
                    resume_from = Some(v);
                }
                "fingerprint" => {
                    let hex = value
                        .strip_prefix("0x")
                        .ok_or_else(|| bad("bad fingerprint"))?;
                    let v = u64::from_str_radix(hex, 16).map_err(|_| bad("bad fingerprint"))?;
                    fingerprint = Some(v);
                }
                "host_arch" => host_arch = Some(value.to_string()),
                "host_uname_m" => host_uname_m = Some(value.to_string()),
                "host_glibc" => host_glibc = Some(value.to_string()),
                "host_rustc" => host_rustc = Some(value.to_string()),
                _ => payload.push((key.to_string(), value.to_string())),
            }
        }
        // truncation classes land here: a manifest cut short is missing
        // required keys and fails closed
        let tag = tag.ok_or_else(|| bad("missing tag"))?;
        let resume_from = resume_from.ok_or_else(|| bad("missing resume_from"))?;
        let fingerprint = fingerprint.ok_or_else(|| bad("missing fingerprint"))?;
        let host_arch = host_arch.ok_or_else(|| bad("missing host_arch"))?;
        let host_uname_m = host_uname_m.ok_or_else(|| bad("missing host_uname_m"))?;
        let host_glibc = host_glibc.ok_or_else(|| bad("missing host_glibc"))?;
        let host_rustc = host_rustc.ok_or_else(|| bad("missing host_rustc"))?;
        Ok(RunManifest {
            tag,
            resume_from,
            fingerprint,
            host: HostFacts {
                arch: host_arch,
                uname_m: host_uname_m,
                glibc: host_glibc,
                rustc: host_rustc,
            },
            payload,
        })
    }

    /// Write ATOMICALLY: `path.tmp` then rename over `path` — a reader
    /// either sees the previous complete file or the new complete file,
    /// never a half-written manifest. Callers invoke this BEFORE step 1.
    pub fn save_atomic(&self, path: &Path) -> Result<(), ManifestError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, self.to_text())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, ManifestError> {
        let text = std::fs::read_to_string(path)?;
        RunManifest::from_text(&text)
    }

    /// The replay-gate check: does this manifest license a bit-class
    /// replay on the CURRENT host? `Ok(())` when the recorded fingerprint
    /// matches; `Err` explains the refusal (mismatch, or the manifest
    /// could not be read at all — missing/corrupt provenance fails
    /// closed). `allow_mismatch` is the band-class override: the caller
    /// records the seam and downgrades the claim.
    pub fn check_host_class(recorded: &RunManifest, allow_mismatch: bool) -> Result<(), String> {
        let current = host_class_fingerprint();
        if recorded.fingerprint == current {
            return Ok(());
        }
        if allow_mismatch {
            return Ok(());
        }
        Err(format!(
            "HOST-CLASS MISMATCH: the recorded run's fingerprint is {:#018x}, this host computes \
             {:#018x} (recorded host: {} / glibc {} / rustc {}; this host: {} / glibc {} / rustc \
             {}). Bit-replay holds per host class; re-run with the band-class override if this \
             comparison is intentional.",
            recorded.fingerprint,
            current,
            recorded.host.uname_m,
            recorded.host.glibc,
            recorded.host.rustc,
            HostFacts::gather().uname_m,
            HostFacts::gather().glibc,
            HostFacts::gather().rustc,
        ))
    }
}

/// Hash a corpus for the manifest — the cheap content hash of the flat
/// token stream (the dataset is an INPUT of the deterministic function; a
/// hash pins it in the BOM).
pub fn corpus_hash(corpus: &dashi_data::corpus::TokenCorpus) -> u64 {
    let mut bytes = Vec::with_capacity(corpus.len() * 4);
    for t in corpus.flat() {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fnv1a64(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            std::path::PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-manifest-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn demo_manifest() -> RunManifest {
        RunManifest::new("run-0x00d55eed", None)
            .payload("kind", "capture")
            .payload("config", "vocab=16 d_model=32 seed=0xd55eed")
            .payload("train", "lr=0.01 wd=0")
            .payload("dataset_hash", "0x1234abcd")
    }

    #[test]
    fn text_roundtrip_is_exact() {
        let m = demo_manifest();
        let text = m.to_text();
        let back = RunManifest::from_text(&text).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.to_text(), text);
        assert_eq!(back.fingerprint, host_class_fingerprint());
        assert!(text.starts_with("dashi-manifest: 1\n"));
        assert!(text.contains("resume_from: -\n"));
        // the payload order is preserved
        assert_eq!(back.payload[0].0, "kind");
        assert_eq!(back.payload[3].0, "dataset_hash");
    }

    #[test]
    fn resume_segment_manifest_roundtrips() {
        let m = RunManifest::new("run-0x00d55eed", Some(20)).payload("kind", "resume");
        let back = RunManifest::from_text(&m.to_text()).unwrap();
        assert_eq!(back.resume_from, Some(20));
        assert!(m.to_text().contains("resume_from: 20\n"));
    }

    #[test]
    fn corrupt_manifests_fail_closed() {
        let text = demo_manifest().to_text();

        // bad header
        assert!(
            RunManifest::from_text(&text.replace("dashi-manifest: 1", "dashi-manifest: 9"))
                .is_err()
        );
        // empty file
        assert!(RunManifest::from_text("").is_err());
        // truncation classes: dropping trailing lines either shortens the
        // payload (a legal, shorter manifest) or cuts into the required
        // core block (must fail closed). The core block is the first 8
        // lines here (header + 7 keys); the demo payload is 4 lines.
        let lines: Vec<&str> = text.lines().collect();
        let payload_lines = demo_manifest().payload.len();
        assert_eq!(lines.len(), 8 + payload_lines);
        for cut in 1..lines.len() {
            let truncated = lines[..lines.len() - cut].join("\n");
            let parsed = RunManifest::from_text(&truncated);
            if cut <= payload_lines {
                assert!(parsed.is_ok(), "cut {cut}: payload truncation should parse");
            } else {
                assert!(parsed.is_err(), "cut {cut}: core truncation still parsed");
            }
        }
        // a line without "key: value" form
        assert!(RunManifest::from_text(&format!("{text}\ngarbage line\n")).is_err());
        // duplicate key
        assert!(RunManifest::from_text(&format!("{text}tag: again\n")).is_err());
        // bad fingerprint value
        assert!(
            RunManifest::from_text(&text.replace("fingerprint: 0x", "fingerprint: 0z")).is_err()
        );
        // bad resume_from value
        let resumed = RunManifest::new("t", Some(3)).to_text();
        assert!(
            RunManifest::from_text(&resumed.replace("resume_from: 3", "resume_from: x")).is_err()
        );
    }

    #[test]
    fn save_atomic_writes_loadable_files_and_leaves_no_tmp() {
        let dir = scratch_dir("atomic");
        let path = dir.join("manifest.txt");

        // overwrite an existing manifest: rename replaces it whole
        std::fs::write(&path, "old content").unwrap();
        demo_manifest().save_atomic(&path).unwrap();
        let loaded = RunManifest::load(&path).unwrap();
        assert_eq!(loaded, demo_manifest());
        // no tmp residue
        assert!(!path.with_extension("tmp").exists());
        // and a second save replaces cleanly
        RunManifest::new("second", None).save_atomic(&path).unwrap();
        assert_eq!(RunManifest::load(&path).unwrap().tag, "second");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        // load of a missing file is an error, not a panic
        assert!(matches!(
            RunManifest::load(&dir.join("nope.txt")),
            Err(ManifestError::Io(_))
        ));
        // load of a corrupt file is an error, not a panic
        std::fs::write(dir.join("bad.txt"), "not a manifest").unwrap();
        assert!(matches!(
            RunManifest::load(&dir.join("bad.txt")),
            Err(ManifestError::Corrupt(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn host_class_check_gates_on_fingerprint() {
        let m = demo_manifest();
        // same host: pass
        RunManifest::check_host_class(&m, false).unwrap();
        // a foreign fingerprint: refused without the override, passes with it
        let mut foreign = m.clone();
        foreign.fingerprint ^= 1;
        assert!(RunManifest::check_host_class(&foreign, false).is_err());
        RunManifest::check_host_class(&foreign, true).unwrap();
        // the refusal must name the class-seam override
        let err = RunManifest::check_host_class(&foreign, false).unwrap_err();
        assert!(err.contains("HOST-CLASS MISMATCH"), "{err}");
        assert!(err.contains("band-class"), "{err}");
    }

    #[test]
    fn host_facts_are_gathered_once_and_stable() {
        let a = HostFacts::gather();
        let b = HostFacts::gather();
        assert_eq!(a, b);
        assert!(!a.arch.is_empty());
        assert!(!a.glibc.is_empty());
        assert!(!a.rustc.is_empty());
    }
}
