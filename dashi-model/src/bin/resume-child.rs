//! The fresh-process arm of the resume gate
//! (`dashi-model/tests/resume_gate.rs`).
//!
//! NOT a user-facing binary: it exists so the gate can validate
//! continuation in a process that never saw the original run's memory —
//! everything it knows comes from the resume checkpoint on disk, the
//! sidecar log, and the corpus file. It exits 0 on a clean continuation
//! and 1 with a message otherwise (the parent test surfaces both).
//!
//! Usage:
//! ```text
//! resume-child <resume.dshk> <run_root> <corpus.txt> <seq_len> <steps> \
//!              <dense_every> <resume_every> <lr> <beta1> <beta2> <eps> <wd> \
//!              [<schedule-line>]
//! ```
//! `corpus.txt`: one document per line, tokens as decimal u32 separated by
//! single spaces (the parent writes it, so the corpus is bit-identical by
//! construction). The optional 13th argument is a scheduled run's
//! [`dashi_model::train::schedule_line`] string (absent = the previous
//! constant-lr semantics); the resumed segment must be handed the SAME
//! schedule the original run recorded.

use std::path::PathBuf;
use std::str::FromStr;

use dashi_data::corpus::TokenCorpus;
use dashi_model::checkpoint::CheckpointSchedule;
use dashi_model::train::{resume_with_capture, TrainParams};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 13 && args.len() != 14 {
        eprintln!(
            "usage: {} <resume.dshk> <run_root> <corpus.txt> <seq_len> <steps> \
             <dense_every> <resume_every> <lr> <beta1> <beta2> <eps> <wd> [<schedule-line>]",
            args.first().map(String::as_str).unwrap_or("resume-child")
        );
        std::process::exit(2);
    }
    let parse = |i: usize, name: &str| -> String {
        let v = args[i].clone();
        if v.is_empty() {
            eprintln!("bad value for {name}: empty");
            std::process::exit(2);
        }
        v
    };
    let resume_path = PathBuf::from(parse(1, "resume.dshk"));
    let run_root = PathBuf::from(parse(2, "run_root"));
    let corpus_path = PathBuf::from(parse(3, "corpus.txt"));
    let seq_len: usize = parse(4, "seq_len").parse().unwrap_or_else(|_| {
        eprintln!("bad seq_len");
        std::process::exit(2);
    });
    let steps: usize = parse(5, "steps").parse().unwrap_or_else(|_| {
        eprintln!("bad steps");
        std::process::exit(2);
    });
    let dense_every: u64 = parse(6, "dense_every").parse().unwrap_or_else(|_| {
        eprintln!("bad dense_every");
        std::process::exit(2);
    });
    let resume_every: u64 = parse(7, "resume_every").parse().unwrap_or_else(|_| {
        eprintln!("bad resume_every");
        std::process::exit(2);
    });
    let fnum = |i: usize, name: &str| {
        f32::from_str(&parse(i, name)).unwrap_or_else(|_| {
            eprintln!("bad {name}");
            std::process::exit(2);
        })
    };
    let tp = TrainParams {
        lr: fnum(8, "lr"),
        beta1: fnum(9, "beta1"),
        beta2: fnum(10, "beta2"),
        eps: fnum(11, "eps"),
        weight_decay: fnum(12, "wd"),
        schedule: if args.len() == 14 {
            Some(
                dashi_model::train::parse_schedule_line(&parse(13, "schedule-line"))
                    .unwrap_or_else(|e| {
                        eprintln!("bad schedule-line: {e}");
                        std::process::exit(2);
                    }),
            )
        } else {
            None
        },
    };

    let text = std::fs::read_to_string(&corpus_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", corpus_path.display()));
    let docs: Vec<Vec<u32>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|t| {
                    t.parse::<u32>()
                        .unwrap_or_else(|_| panic!("bad token {t:?}"))
                })
                .collect()
        })
        .collect();
    let corpus = TokenCorpus::from_docs(docs);

    let schedule = CheckpointSchedule::every(dense_every)
        .with_resume_every(resume_every)
        .with_run_root(run_root);

    match resume_with_capture(&resume_path, &corpus, seq_len, steps, &tp, &schedule) {
        Ok(run) => {
            println!(
                "resume-child: ok ({} segment records, {} checkpoints)",
                run.chronology.records().len(),
                run.checkpoint_paths.len()
            );
        }
        Err(e) => {
            eprintln!("resume-child: {e}");
            std::process::exit(1);
        }
    }
}
