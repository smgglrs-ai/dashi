//! Backward-compat harness for the RECORDED fossil streams (run
//! explicitly; ignored in the normal suite because it reads outside the
//! repo):
//!
//! ```sh
//! DASHI_FOSSIL_DIR=../dashi/results/checkpoints-grok-long \
//! DASHI_FOSSIL_MODEL_PARAMS=550016 \
//!     cargo test -p dashi-exp --test fossil_load -- --ignored
//! ```
//!
//! The recorded grok-long stream (120 × step-NNNNNN.bin, the pre-v2
//! minimal format) must keep loading through the magic-dispatching
//! loader — the fossil is READ-ONLY; the loader is the only side that
//! may change.

use std::path::PathBuf;

#[test]
#[ignore = "reads the main checkout's git-ignored fossil stream; set DASHI_FOSSIL_DIR"]
fn the_recorded_bin_fossil_stream_still_loads() {
    let dir = std::env::var("DASHI_FOSSIL_DIR").unwrap();
    let want_params: usize = std::env::var("DASHI_FOSSIL_MODEL_PARAMS")
        .expect("DASHI_FOSSIL_MODEL_PARAMS (the config's param count)")
        .parse()
        .unwrap();
    let dir = PathBuf::from(&dir);
    let n = std::fs::read_dir(&dir).unwrap().count();
    assert!(
        n >= 100,
        "expected the full fossil stream, found {n} files in {dir:?}"
    );
    for step in [500u64, 20000, 37500, 42500, 60000] {
        let ck = dashi_exp::inspect::StreamCheckpoint::load_step(&dir, step)
            .unwrap_or_else(|e| panic!("fossil step {step}: {e}"));
        assert_eq!(ck.step, step);
        assert_eq!(ck.params.len(), want_params);
        assert!(ck.params.iter().all(|x| x.is_finite()));
    }
}
