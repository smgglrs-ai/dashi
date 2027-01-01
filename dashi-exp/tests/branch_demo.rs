//! THE FIRST STEP-N BRANCH EXPERIMENT — the machinery demo at smoke
//! scale (the instrument the trajectory-store program has been building
//! toward).
//!
//! Four real binary runs of the grokking harness, mod-13 TinyMLM (the
//! MatMul-free lattice), all in fresh processes (the resume_gate
//! pattern: the segment shares no memory with the parent — everything it
//! knows comes from disk):
//!
//! 1. `plain` — an uninterrupted 80-step run at wd 0 (the reference);
//! 2. `parent` — 40 steps at wd 0, leaving `resume-40.dshk` (the branch
//!    point);
//! 3. `cont` — a resume of the parent at the SAME config to 80 steps
//!    (the correctness direction);
//! 4. `branch` — a resume with wd 0 -> 0.1 to 80 steps (the one-variable
//!    branch).
//!
//! Gates:
//! - **(a) bit-identical continuation**: `cont`'s sidecar, its dense and
//!   resume-grade checkpoints at every step past the branch point, and
//!   its eval records equal `plain`'s, bit for bit — resume does not
//!   fork a trajectory;
//! - **(b) parent citation**: the branch's manifest records
//!   `parent_run`, `parent_step`, `parent_fingerprint`, the parent's
//!   config line, the delta, and its own family root;
//! - **(c) anti-vacuity**: the branch's trajectory SHARES the parent's
//!   prefix byte-for-byte and DIVERGES from the parent's continuation —
//!   a delta that changes nothing would be a bug, not a finding.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use dashi_exp::grokking::parse_records_csv;

fn scratch_dir(tag: &str) -> PathBuf {
    let base = if Path::new("/tmp/opencode").is_dir() {
        PathBuf::from("/tmp/opencode")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("dashi-branch-demo-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The demo config: mod-13, TinyMLM (the lattice), B=8, d16/l1/ff32 —
/// minutes-class on the laptop by construction (the same shape the unit
/// gates run at). `wd` is the branch variable; `steps` the horizon.
fn base_flags() -> Vec<String> {
    [
        "--model",
        "tinymlm",
        "--p",
        "13",
        "--d-model",
        "16",
        "--d-ff",
        "32",
        "--n-layers",
        "1",
        "--batch-size",
        "8",
        "--eval-every",
        "10",
        "--checkpoint-every",
        "10",
        "--resume-every",
        "20",
        "--lr",
        "0.01",
    ]
    .iter()
    .flat_map(|s| [s.to_string()])
    .collect()
}

fn run_exp(cwd: &Path, extra: &[&str]) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dashi-exp"));
    cmd.arg("run")
        .args(base_flags())
        .args(extra)
        .current_dir(cwd);
    let out = cmd.output().expect("spawn dashi-exp");
    assert!(
        out.status.success(),
        "dashi-exp {} failed: {}\nstdout: {}",
        extra.join(" "),
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
    out
}

fn store_of(cwd: &Path, tag: &str) -> PathBuf {
    let root = cwd.join(format!("results/grok-{tag}-store"));
    let mut run_dir = None;
    for entry in fs::read_dir(&root).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            assert!(
                run_dir.replace(p).is_none(),
                "more than one run dir in {root:?}"
            );
        }
    }
    run_dir.unwrap_or_else(|| panic!("no run dir under {root:?}"))
}

fn stem_of(cwd: &Path, tag: &str) -> PathBuf {
    cwd.join(format!("results/grok-{tag}"))
}

#[test]
fn branch_demo_the_first_step_n_branch_experiment() {
    let cwd = scratch_dir("main");

    // 1. the plain 80-step reference (wd 0)
    run_exp(&cwd, &["--steps", "80", "--wd", "0", "--tag", "demo-plain"]);
    // 2. the parent: 40 steps at wd 0 — the branch point
    run_exp(
        &cwd,
        &["--steps", "40", "--wd", "0", "--tag", "demo-parent"],
    );
    let parent_store = store_of(&cwd, "demo-parent");
    let resume_path = parent_store.join("resume-40.dshk");
    assert!(
        resume_path.is_file(),
        "the branch point is missing: {resume_path:?}"
    );
    let parent_manifest = stem_of(&cwd, "demo-parent").with_extension("manifest");

    // 3. the continuation (same config) — the correctness direction
    run_exp(
        &cwd,
        &[
            "--steps",
            "80",
            "--wd",
            "0",
            "--resume",
            resume_path.to_str().unwrap(),
            "--parent-manifest",
            parent_manifest.to_str().unwrap(),
            "--tag",
            "demo-cont",
        ],
    );
    // 4. the branch: wd 0 -> 0.1 at step 40
    run_exp(
        &cwd,
        &[
            "--steps",
            "80",
            "--wd",
            "0.1",
            "--resume",
            resume_path.to_str().unwrap(),
            "--parent-manifest",
            parent_manifest.to_str().unwrap(),
            "--tag",
            "demo-branch",
        ],
    );

    let plain_store = store_of(&cwd, "demo-plain");
    let cont_store = store_of(&cwd, "demo-cont");
    let branch_store = store_of(&cwd, "demo-branch");

    // ---- GATE (a): the continuation is bit-identical to the plain run ----
    // the full sidecar: the segment seeded the parent's records and
    // reproduced the tail exactly
    assert_eq!(
        fs::read(plain_store.join("chronology.dshl")).unwrap(),
        fs::read(cont_store.join("chronology.dshl")).unwrap(),
        "the resumed sidecar differs from the uninterrupted run's"
    );
    // every checkpoint past the branch point, dense and resume-grade
    for step in [50u64, 60, 70, 80] {
        assert_eq!(
            fs::read(plain_store.join(format!("step-{step}.dshk"))).unwrap(),
            fs::read(cont_store.join(format!("step-{step}.dshk"))).unwrap(),
            "dense step-{step} bytes differ"
        );
    }
    for step in [60u64, 80] {
        assert_eq!(
            fs::read(plain_store.join(format!("resume-{step}.dshk"))).unwrap(),
            fs::read(cont_store.join(format!("resume-{step}.dshk"))).unwrap(),
            "resume-grade step-{step} bytes differ"
        );
    }
    // the eval records past the branch point: CSV data rows, bit for bit
    let plain_records = parse_records_csv(
        &fs::read_to_string(stem_of(&cwd, "demo-plain").with_extension("csv")).unwrap(),
    )
    .unwrap();
    let cont_records = parse_records_csv(
        &fs::read_to_string(stem_of(&cwd, "demo-cont").with_extension("csv")).unwrap(),
    )
    .unwrap();
    assert!(!cont_records.is_empty());
    assert_eq!(
        cont_records.iter().map(|r| r.step).collect::<Vec<_>>(),
        vec![50, 60, 70, 80],
        "the segment evaluates exactly the steps past the branch point"
    );
    for c in &cont_records {
        let p = plain_records.iter().find(|r| r.step == c.step).unwrap();
        assert_eq!(
            c.train_loss.to_bits(),
            p.train_loss.to_bits(),
            "step {}",
            c.step
        );
        assert_eq!(
            c.train_acc.to_bits(),
            p.train_acc.to_bits(),
            "step {}",
            c.step
        );
        assert_eq!(
            c.val_loss.to_bits(),
            p.val_loss.to_bits(),
            "step {}",
            c.step
        );
        assert_eq!(c.val_acc.to_bits(), p.val_acc.to_bits(), "step {}", c.step);
    }

    // ---- GATE (b): the branch manifest carries the parent citation ----
    let m = dashi_model::manifest::RunManifest::load(
        &stem_of(&cwd, "demo-branch").with_extension("manifest"),
    )
    .unwrap();
    assert_eq!(m.resume_from, Some(40));
    assert_eq!(m.payload_get("kind"), Some("grok-branch"));
    assert_eq!(m.payload_get("parent_run"), Some("grok-demo-parent"));
    assert_eq!(m.payload_get("parent_step"), Some("40"));
    assert_eq!(
        m.payload_get("parent_fingerprint").map(|x| x.to_string()),
        Some(format!(
            "{:#018x}",
            dashi_data::fingerprint::host_class_fingerprint()
        ))
    );
    assert!(m.payload_get("parent_config").unwrap().starts_with("p=13 "));
    assert!(m.payload_get("delta").unwrap().contains("wd: 0 -> 0.1"));
    assert_eq!(m.payload_get("family_root"), Some("grok-demo-branch"));
    // the continuation is a pure resume: empty delta, its own kind
    let cm = dashi_model::manifest::RunManifest::load(
        &stem_of(&cwd, "demo-cont").with_extension("manifest"),
    )
    .unwrap();
    assert_eq!(cm.payload_get("kind"), Some("grok-resume"));
    assert_eq!(cm.payload_get("delta"), Some("-"));
    assert_eq!(cm.payload_get("parent_run"), Some("grok-demo-parent"));
    assert!(cm.payload_get("family_root").is_none());

    // ---- GATE (c): the branch shares the prefix and diverges ----
    let parent_bytes = fs::read(parent_store.join("chronology.dshl")).unwrap();
    let branch_bytes = fs::read(branch_store.join("chronology.dshl")).unwrap();
    assert!(branch_bytes.len() > parent_bytes.len());
    assert_eq!(
        &branch_bytes[..parent_bytes.len()],
        &parent_bytes[..],
        "the branch's sidecar prefix is not the parent's, byte-identical"
    );
    assert_ne!(
        branch_bytes,
        fs::read(cont_store.join("chronology.dshl")).unwrap(),
        "the wd branch is bit-identical to the parent's continuation (gate vacuous)"
    );
    let branch_records = parse_records_csv(
        &fs::read_to_string(stem_of(&cwd, "demo-branch").with_extension("csv")).unwrap(),
    )
    .unwrap();
    let mut diverged = false;
    for b in &branch_records {
        if let Some(c) = cont_records.iter().find(|r| r.step == b.step) {
            if b.val_loss.to_bits() != c.val_loss.to_bits() {
                diverged = true;
            }
        }
    }
    assert!(diverged, "no eval record past the branch point diverged");

    // the parent's own artifacts are untouched (the fossil is read-only)
    assert_eq!(
        dashi_model::checkpoint::log_record_count(&parent_store.join("chronology.dshl")).unwrap(),
        40
    );
    let _ = fs::remove_dir_all(&cwd);
}
