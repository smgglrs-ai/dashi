//! The branch primitive: step-N experiment branching off a recorded run.
//!
//! A branch is `(parent resume checkpoint, config delta, branch step)`:
//! load a run's resume-grade checkpoint, continue training under a
//! MODIFIED config (e.g. a different weight decay), and record where the
//! segment came from. The branch is a NEW experiment identity — a new
//! family root in the trajectory DAG — and its manifest carries the
//! parent citation (`parent_run`, `parent_step`, `parent_fingerprint`,
//! the parent's config line, and the delta) so the DAG is reconstructible
//! from the artifacts alone.
//!
//! Within one run determinism makes the trajectory a LINE (no branch can
//! exist); across runs a DAG emerges. Step-1 branches are today's
//! config-sweep arms (each a fresh family root by construction); the
//! step-N branch is the scientific instrument: "branch from checkpoint X,
//! change one variable" — e.g. from the grok-long step-37.5k
//! pre-transition fossil.
//!
//! The delta convention: every `one_line()` field that differs between
//! the parent's recorded config and the segment's config is reported as
//! `key: old -> new`, EXCEPT `steps` — the segment's horizon is the
//! continuation target, not a trajectory-shaping difference. An empty
//! delta is a pure RESUME (bit-identical continuation, gated); any
//! non-empty delta makes the segment a BRANCH, and the gates require the
//! branch's trajectory to actually diverge (a delta that changes nothing
//! is a bug, not a finding).
//!
//! HONEST LIMIT (recorded): under a SCHEDULED lr the horizon is
//! trajectory-shaping (`LrSchedule::Cosine`'s `total_steps` is the run's
//! own `steps`), so resuming a cosine arm to a longer horizon silently
//! changes the decay curve past the branch point. Constant-lr arms (every
//! recorded grok arm so far) are exact. The science-scale branch round
//! must either pin the schedule's horizon to the parent's or record the
//! horizon change as part of the delta.

use std::path::{Path, PathBuf};

use dashi_model::checkpoint::{Checkpoint, LoadedCheckpoint};
use dashi_model::manifest::RunManifest;

use crate::grokking::GrokConfig;

/// The parent citation a segment's manifest records — the DAG edge.
#[derive(Debug, Clone)]
pub struct ParentProvenance {
    /// The parent run's tag (its manifest `tag`).
    pub run: String,
    /// The branch step: completed steps in the parent at the resume point
    /// (read from the resume checkpoint — the file is the authority).
    pub step: u64,
    /// The parent run's host-class fingerprint (its manifest).
    pub fingerprint: u64,
    /// The parent's recorded config line (`one_line()`).
    pub config_line: String,
    /// The trajectory-shaping difference (empty = a pure resume).
    pub delta: String,
    /// The parent's `chronology.dshl` — the segment's sidecar copies the
    /// parent's records `0..step` so the branch artifact is the branch's
    /// FULL trajectory (the prefix is bit-identical by determinism).
    pub parent_log: PathBuf,
    /// Where the citation came from (diagnostics).
    pub manifest_path: PathBuf,
}

impl ParentProvenance {
    /// Load the citation from the parent's manifest, cross-check it
    /// against the resume checkpoint, and compute the delta against the
    /// segment's config. Failures are errors, never silent guesses: a
    /// segment without parent provenance is a broken record (the BOM
    /// discipline — completeness self-enforces).
    pub fn load(
        cfg: &GrokConfig,
        resume_path: &Path,
        parent_manifest: &Path,
    ) -> Result<Self, String> {
        let m = RunManifest::load(parent_manifest)
            .map_err(|e| format!("read parent manifest {}: {e}", parent_manifest.display()))?;
        let config_line = m
            .payload_get("config")
            .ok_or_else(|| {
                format!(
                    "{} carries no config line — incomplete provenance",
                    parent_manifest.display()
                )
            })?
            .to_string();

        // A branch may not reinterpret the parent's parameters under a
        // different architecture: the param vector is manifest-addressed,
        // so a model swap would silently scramble every weight.
        let parent_model = config_model_kind(&config_line);
        if parent_model != cfg.model.as_str() {
            return Err(format!(
                "parent run drove model {parent_model:?}, the segment config drives {:?} — \
                 branch to a different architecture from step 0 instead",
                cfg.model.as_str()
            ));
        }

        // The branch step comes from the checkpoint file (the authority);
        // the parent manifest only proves the run's identity.
        let bytes = std::fs::read(resume_path)
            .map_err(|e| format!("read {}: {e}", resume_path.display()))?;
        let ck = match Checkpoint::from_bytes(&bytes)
            .map_err(|e| format!("parse {}: {e}", resume_path.display()))?
        {
            LoadedCheckpoint::V2(ck) => ck,
            LoadedCheckpoint::V1(_) => {
                return Err(format!(
                    "{} is a v1 checkpoint — resume needs a v2 resume-<n>.dshk with the moments",
                    resume_path.display()
                ))
            }
        };
        if ck.opt.is_none() {
            return Err(format!(
                "{} is model-only — resume needs a resume-<n>.dshk with the AdamW moments",
                resume_path.display()
            ));
        }

        let parent_log = resume_path
            .parent()
            .map(|d| d.join("chronology.dshl"))
            .ok_or_else(|| format!("{} has no parent directory", resume_path.display()))?;
        if !parent_log.is_file() {
            return Err(format!(
                "the parent sidecar {} does not exist — the resume checkpoint's records \
                 cannot be backed",
                parent_log.display()
            ));
        }

        let delta = config_delta(&config_line, &cfg.one_line());
        Ok(ParentProvenance {
            run: m.tag.clone(),
            step: ck.step,
            fingerprint: m.fingerprint,
            config_line,
            delta,
            parent_log,
            manifest_path: parent_manifest.to_path_buf(),
        })
    }

    /// `grok-resume` for an empty delta (a pure continuation), `grok-branch`
    /// otherwise — the manifest kind line.
    pub fn kind(&self) -> &'static str {
        if self.delta.is_empty() {
            "grok-resume"
        } else {
            "grok-branch"
        }
    }
}

/// The `model=` field of a recorded config line (`tiny` when absent — the
/// default arm's line carries no model field, the one_line trick).
fn config_model_kind(config_line: &str) -> &'static str {
    let field = config_line
        .split_whitespace()
        .find(|f| f.starts_with("model="))
        .and_then(|f| f.get(6..));
    match field {
        Some("tinymlm") => "tinymlm",
        Some("tiny-ternary") => "tiny-ternary",
        _ => "tiny",
    }
}

/// The field-level diff of two `one_line()` configs, excluding `steps`.
/// Pure string comparison over the recorded fields — both lines come from
/// the same formatter, so equal fields are equal strings.
pub fn config_delta(parent_line: &str, segment_line: &str) -> String {
    fn fields(line: &str) -> Vec<(&str, &str)> {
        line.split_whitespace()
            .filter_map(|f| f.split_once('='))
            .collect()
    }
    let old = fields(parent_line);
    let new = fields(segment_line);
    let mut out = Vec::new();
    for (k, v) in &new {
        if *k == "steps" {
            continue;
        }
        match old.iter().find(|(ok, _)| ok == k) {
            Some((_, ov)) if ov == v => {}
            Some((_, ov)) => out.push(format!("{k}: {ov} -> {v}")),
            None => out.push(format!("{k}: (unset) -> {v}")),
        }
    }
    for (k, ov) in &old {
        if *k == "steps" {
            continue;
        }
        if !new.iter().any(|(nk, _)| nk == k) {
            out.push(format!("{k}: {ov} -> (unset)"));
        }
    }
    out.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grokking::ModelKind;

    #[test]
    fn delta_reports_changed_fields_and_excludes_steps() {
        let parent = "p=13 B=8 steps=40 lr=0.01 wd=0 eval_every=10";
        let same_longer = "p=13 B=8 steps=80 lr=0.01 wd=0 eval_every=10";
        assert_eq!(
            config_delta(parent, same_longer),
            "",
            "steps alone is not a delta"
        );

        let branch = "p=13 B=8 steps=80 lr=0.01 wd=0.1 eval_every=10 model=tinymlm";
        let d = config_delta(parent, branch);
        assert!(d.contains("wd: 0 -> 0.1"), "{d}");
        assert!(d.contains("model: (unset) -> tinymlm"), "{d}");
        assert!(!d.contains("steps:"), "{d}");

        let dropped = "p=13 B=8 steps=80 lr=0.01 wd=0";
        let d = config_delta(parent, dropped);
        assert!(d.contains("eval_every: 10 -> (unset)"), "{d}");
    }

    #[test]
    fn model_kind_reads_the_optional_field() {
        assert_eq!(config_model_kind("p=97 wd=0.1"), "tiny");
        assert_eq!(config_model_kind("p=97 wd=0.1 model=tinymlm"), "tinymlm");
        assert_eq!(
            config_model_kind("p=97 wd=0.1 model=tiny-ternary"),
            "tiny-ternary"
        );
    }

    /// The ternary parent regression: a tiny-ternary parent's config line
    /// carries `model=tiny-ternary`, and the model-kind guard must read it
    /// back as the SAME kind the segment drives (found live on the item-5
    /// branch arm — the guard predates the tiny-ternary kind and mapped it
    /// to "tiny", refusing every ternary branch).
    #[test]
    fn provenance_load_accepts_a_tiny_ternary_parent() {
        let dir = crate::test_util::scratch_dir("branch-tern");
        let mut parent_cfg = crate::test_util::demo_cfg(40, 0.0);
        parent_cfg.model = ModelKind::TinyTernary;
        let stem = dir.join("parent");
        let mut out = Some(crate::grokking::RunOutput::create(&stem, &parent_cfg).unwrap());
        crate::grokking::run(&parent_cfg, &mut out);
        drop(out);

        let store = crate::test_util::store_dir_of(&stem, &parent_cfg);
        let resume_path = store.join("resume-40.dshk");
        assert!(resume_path.is_file(), "missing {resume_path:?}");
        let manifest = stem.with_extension("manifest");

        let mut seg_cfg = crate::test_util::demo_cfg(80, 0.1);
        seg_cfg.model = ModelKind::TinyTernary;
        let prov = ParentProvenance::load(&seg_cfg, &resume_path, &manifest).unwrap();
        assert!(prov.delta.contains("wd: 0 -> 0.1"), "delta: {}", prov.delta);
        assert_eq!(prov.kind(), "grok-branch");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The full provenance load against a REAL parent run: manifest +
    /// resume checkpoint + sidecar, and the model-kind guard.
    #[test]
    fn provenance_load_cites_a_real_parent_run() {
        let dir = crate::test_util::scratch_dir("branch-prov");
        let parent_cfg = crate::test_util::demo_cfg(40, 0.0);
        let stem = dir.join("parent");
        let mut out = Some(crate::grokking::RunOutput::create(&stem, &parent_cfg).unwrap());
        crate::grokking::run(&parent_cfg, &mut out);
        drop(out);

        let store = crate::test_util::store_dir_of(&stem, &parent_cfg);
        let resume_path = store.join("resume-40.dshk");
        assert!(resume_path.is_file(), "missing {resume_path:?}");
        let manifest = stem.with_extension("manifest");

        let mut seg_cfg = crate::test_util::demo_cfg(80, 0.1);
        let prov = ParentProvenance::load(&seg_cfg, &resume_path, &manifest).unwrap();
        assert_eq!(prov.step, 40);
        assert_eq!(prov.run, "parent");
        assert_eq!(
            prov.fingerprint,
            dashi_data::fingerprint::host_class_fingerprint()
        );
        assert!(prov.delta.contains("wd: 0 -> 0.1"), "delta: {}", prov.delta);
        assert_eq!(prov.kind(), "grok-branch");
        assert!(prov.parent_log.is_file());

        // same config (modulo steps) is a pure resume
        seg_cfg.weight_decay = 0.0;
        let prov = ParentProvenance::load(&seg_cfg, &resume_path, &manifest).unwrap();
        assert_eq!(prov.delta, "");
        assert_eq!(prov.kind(), "grok-resume");

        // model-kind guard: a tinymlm segment off a tiny parent is refused
        let mut wrong = crate::test_util::demo_cfg(80, 0.0);
        wrong.model = ModelKind::TinyMLM;
        let err = ParentProvenance::load(&wrong, &resume_path, &manifest).unwrap_err();
        assert!(err.contains("different architecture"), "{err}");

        // missing manifest fails closed (the BOM discipline)
        let err =
            ParentProvenance::load(&seg_cfg, &resume_path, &dir.join("nope.manifest")).unwrap_err();
        assert!(err.contains("parent manifest"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
