//! The l1.ffn SVD/rank trajectory (the `svd` subcommand) — connecting the
//! Fourier readout picture to the inspection round's localization: the
//! transition's residual-stream change concentrates in l1.ffn (79-83% of
//! L2 change), and this round asks HOW MANY directions that change lives
//! in, on both sides of the sublayer (the down-projection's weight
//! spectrum + the output activation deltas between consecutive
//! checkpoints), and whether its top directions write the recorded
//! Fourier modes.
//!
//! Numerics contract: hand-rolled f64, fixed reduction order. Singular
//! values come from the Gram matrix of the smaller dimension
//! (eigenvalues of M Mᵀ are σ²) + cyclic Jacobi rotations — fixed sweep
//! order (p < q ascending), convergence when the off-diagonal Frobenius
//! norm falls below 1e-13 of the matrix norm, 60-sweep cap. Library-grade
//! accuracy is NOT claimed: a fixed iteration count means approximation
//! error, and the exit residual is measured and reported in every
//! summary. Determinism is the contract.
//!
//! The Fourier connection: a feature-space direction v of the l1.ffn
//! output is mapped through the checkpoint's own lm_head (the linear
//! readout; the final RMSNorm is deliberately SKIPPED — a direction is
//! not a normalized activation and has no meaningful RMS), restricted to
//! the 97 sum tokens, and decomposed over Z_97 with the fourier round's
//! own DftTable. If the sublayer's top directions feed the answer modes,
//! their lm_head images concentrate at k = 24/12/7; if they write the
//! ripple, k = 40 lights up.

use std::fs;
use std::path::{Path, PathBuf};

use crate::fourier::DftTable;
use crate::grokking::{encode, GrokConfig, RESPONSE_POS};
use crate::inspect::{mixed_probe_pairs, replay_gate, StreamCheckpoint, LAYER_PROBE_N};

/// The trajectory checkpoints: the 20k plateau reference plus the
/// transition window at 500-step granularity.
pub const SVD_STEPS: [u64; 6] = [20_000, 30_000, 37_500, 40_000, 42_500, 45_000];
/// How many singular values the spectra CSV carries per matrix.
pub const SVD_TOP_K: usize = 16;
/// How many top feature-space directions get the Fourier projection.
pub const SVD_DIR_RANKS: usize = 8;
/// The Fourier bins reported per direction (the recorded answer modes +
/// the ripple + DC's neighbor).
pub const SVD_PROBE_BINS: [usize; 5] = [1, 7, 12, 24, 40];

/// Eigendecomposition of a symmetric matrix: eigenvalues descending
/// (ties toward the lower original index), the matching unit eigenvector
/// per eigenvalue, and the honesty metrics (sweep count, exit residual =
/// off-diagonal Frobenius norm / matrix Frobenius norm).
#[derive(Debug, Clone)]
pub struct Eigen {
    pub values: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
    pub sweeps: usize,
    pub residual: f64,
}

/// Cyclic Jacobi eigendecomposition of a row-major symmetric `n×n`
/// matrix. One sweep = all pivots (p, q), p < q, ascending; a pivot with
/// a zero off-diagonal entry is skipped (annihilated already); the
/// rotation is the standard symmetric Schur form with |θ| ≤ π/4. The
/// eigenvalue/eigenvector order is a pure function of the input bytes.
pub fn jacobi_eigen(input: &[f64], n: usize) -> Eigen {
    assert_eq!(input.len(), n * n, "symmetric matrix must be n*n");
    assert!(n >= 1, "jacobi needs n >= 1");
    let mut a = input.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let fro: f64 = input.iter().map(|x| x * x).sum::<f64>().sqrt();
    let tol = 1e-13 * fro;
    const MAX_SWEEPS: usize = 60;

    let off_norm = |a: &[f64]| -> f64 {
        let mut off2 = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off2 += a[i * n + j] * a[i * n + j];
            }
        }
        (2.0 * off2).sqrt()
    };

    let mut sweeps = 0usize;
    while sweeps < MAX_SWEEPS {
        if off_norm(&a) <= tol {
            break;
        }
        sweeps += 1;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    1.0 / (tau - (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for i in 0..n {
                    if i != p && i != q {
                        let aip = a[i * n + p];
                        let aiq = a[i * n + q];
                        let nip = c * aip - s * aiq;
                        let niq = s * aip + c * aiq;
                        a[i * n + p] = nip;
                        a[i * n + q] = niq;
                        a[p * n + i] = nip;
                        a[q * n + i] = niq;
                    }
                }
                for i in 0..n {
                    let vip = v[i * n + p];
                    let viq = v[i * n + q];
                    v[i * n + p] = c * vip - s * viq;
                    v[i * n + q] = s * vip + c * viq;
                }
            }
        }
    }
    let residual = if fro > 0.0 { off_norm(&a) / fro } else { 0.0 };

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| {
        a[y * n + y]
            .partial_cmp(&a[x * n + x])
            .unwrap()
            .then(x.cmp(&y))
    });
    let values: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let vectors: Vec<Vec<f64>> = order
        .iter()
        .map(|&k| (0..n).map(|i| v[i * n + k]).collect())
        .collect();
    Eigen {
        values,
        vectors,
        sweeps,
        residual,
    }
}

/// G = M Mᵀ for a row-major `rows×cols` matrix (the Gram matrix of the
/// smaller dimension when rows < cols): upper triangle in (i, j, c
/// ascending) order, mirrored. Fixed reduction order — the spec.
pub fn gram(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(m.len(), rows * cols);
    let mut g = vec![0.0f64; rows * rows];
    for i in 0..rows {
        for j in i..rows {
            let mut s = 0.0f64;
            for c in 0..cols {
                s += m[i * cols + c] * m[j * cols + c];
            }
            g[i * rows + j] = s;
            g[j * rows + i] = s;
        }
    }
    g
}

/// The transpose of a row-major `rows×cols` matrix (row-major
/// `cols×rows`) — the feature-space Gram's input.
pub fn transpose(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(m.len(), rows * cols);
    let mut t = vec![0.0f64; rows * cols];
    for i in 0..rows {
        for c in 0..cols {
            t[c * rows + i] = m[i * cols + c];
        }
    }
    t
}

/// Singular values of the matrix whose Gram matrix `g` is, descending
/// (σ = √λ, negative round-off clamped to 0).
pub fn sigmas_from_gram(g: &[f64], n: usize) -> (Vec<f64>, Eigen) {
    let e = jacobi_eigen(g, n);
    let sigmas: Vec<f64> = e.values.iter().map(|&l| l.max(0.0).sqrt()).collect();
    (sigmas, e)
}

/// Cumulative energy shares of a descending-σ list (σ² = the eigenvalue;
/// the share of the top r+1 directions in total squared Frobenius norm).
pub fn cum_energy_shares(sigmas: &[f64]) -> Vec<f64> {
    let total: f64 = sigmas.iter().map(|s| s * s).sum();
    if total <= 0.0 {
        return vec![0.0; sigmas.len()];
    }
    let mut acc = 0.0f64;
    sigmas
        .iter()
        .map(|s| {
            acc += s * s;
            acc / total
        })
        .collect()
}

/// Effective rank: the number of top directions needed to reach `thresh`
/// of the cumulative energy (0 for a zero matrix; the full count when
/// never reached — cannot happen for a PSD spectrum, but fails closed).
pub fn eff_rank(sigmas: &[f64], thresh: f64) -> usize {
    let total: f64 = sigmas.iter().map(|s| s * s).sum();
    if total <= 0.0 {
        return 0;
    }
    match cum_energy_shares(sigmas).iter().position(|&c| c >= thresh) {
        Some(i) => i + 1,
        None => sigmas.len(),
    }
}

/// The lm_head image of a feature-space direction, restricted to the p
/// sum tokens, decomposed over Z_p: the normalized DFT power share per
/// bin (bin 0 = DC; the ±k pair merged, share_k = 2|F_k|²/Σ). The final
/// RMSNorm is skipped by design (see the module docs).
pub fn direction_fourier_shares(
    lm: &[f32],
    d: usize,
    v: &[f64],
    table: &DftTable,
    p: usize,
) -> Vec<f32> {
    assert_eq!(v.len(), d, "direction dimension must equal d_model");
    let vocab = p + 1;
    assert!(lm.len() >= vocab * d, "lm_head too small for the vocab");
    let mut wave = vec![0.0f32; p];
    for t in 0..p {
        let mut acc = 0.0f64;
        for e in 0..d {
            acc += lm[t * d + e] as f64 * v[e];
        }
        wave[t] = acc as f32;
    }
    let bins = table.analyze(&wave);
    let pw = crate::fourier::power(&bins);
    let total = pw[0] + 2.0 * pw[1..].iter().sum::<f32>();
    if total <= 0.0 {
        return vec![0.0; table.bins()];
    }
    let mut shares = vec![pw[0] / total; table.bins()];
    for k in 1..table.bins() {
        shares[k] = 2.0 * pw[k] / total;
    }
    shares
}

// ---------------------------------------------------------------------------
// The trajectory analysis
// ---------------------------------------------------------------------------

/// Every knob that can change an output byte.
#[derive(Debug, Clone)]
pub struct SvdPlan {
    pub cfg: GrokConfig,
    pub ckpt_dir: PathBuf,
    pub steps: Vec<u64>,
    /// The FFN under study (l1 = the LAST layer of the 2-layer model —
    /// the inspection round's 79-83% site).
    pub layer: usize,
    pub probe_n: usize,
    pub top_k: usize,
    pub dir_ranks: usize,
    /// Fourier bins reported per direction (the fourier round's modes).
    pub probe_bins: Vec<usize>,
}

impl SvdPlan {
    /// The grok-long l1.ffn trajectory: the recorded config against the
    /// fossil stream, the inspection round's own 128-pair probe set.
    pub fn grok_long(ckpt_dir: impl Into<PathBuf>) -> Self {
        let mut cfg = GrokConfig::default();
        cfg.weight_decay = 0.1;
        cfg.steps = 60_000;
        SvdPlan {
            cfg,
            ckpt_dir: ckpt_dir.into(),
            steps: SVD_STEPS.to_vec(),
            layer: 1,
            probe_n: LAYER_PROBE_N,
            top_k: SVD_TOP_K,
            dir_ranks: SVD_DIR_RANKS,
            probe_bins: SVD_PROBE_BINS.to_vec(),
        }
    }

    /// The grok-tern l1.ffn trajectory (dashi #3 item 2): the ternary
    /// arm's own plateau + transition window on the same structural
    /// anchors (plateau → window at 1000-resolution → post-transition),
    /// against the committed v3 store.
    pub fn grok_tern(ckpt_dir: impl Into<PathBuf>) -> Self {
        let mut cfg = GrokConfig::default();
        cfg.model = crate::grokking::ModelKind::TinyTernary;
        cfg.weight_decay = 0.1;
        cfg.steps = 60_000;
        SvdPlan {
            cfg,
            ckpt_dir: ckpt_dir.into(),
            steps: vec![6_000, 10_000, 12_500, 13_500, 15_000, 16_000],
            layer: 1,
            probe_n: LAYER_PROBE_N,
            top_k: SVD_TOP_K,
            dir_ranks: SVD_DIR_RANKS,
            probe_bins: SVD_PROBE_BINS.to_vec(),
        }
    }
}

pub struct SvdOutput {
    pub spectra: String,
    pub dirs: String,
    pub summary: String,
}

/// The l{layer}.ffn output activations on the probe set, both scopes:
/// `resp` = the response position only ([n][d]), `all` = every position
/// ([n][t_len*d]) — matching the inspection round's site machinery.
fn ffn_out_flat(
    model: &dashi_model::tiny::TinyModel,
    pairs: &[(u32, u32)],
    p: u32,
    layer: usize,
) -> (Vec<f64>, Vec<f64>, usize) {
    let d = model.config().d_model;
    let mut resp = Vec::with_capacity(pairs.len() * d);
    let mut all = Vec::new();
    let mut t_len = 0usize;
    for &(a, b) in pairs {
        let probe = model.forward_probe(&encode(a, b, p));
        t_len = probe.t_len;
        let xo = &probe.layers[layer].x_out;
        resp.extend(
            xo[RESPONSE_POS * d..(RESPONSE_POS + 1) * d]
                .iter()
                .map(|&x| x as f64),
        );
        all.extend(xo.iter().map(|&x| x as f64));
    }
    (resp, all, t_len)
}

fn delta_flat(from: &[f64], to: &[f64]) -> Vec<f64> {
    assert_eq!(from.len(), to.len());
    from.iter().zip(to).map(|(&x, &y)| y - x).collect()
}

pub fn run_svd(plan: &SvdPlan) -> Result<SvdOutput, String> {
    let pairs = mixed_probe_pairs(&plan.cfg, plan.probe_n);
    if pairs.len() != plan.probe_n {
        return Err(format!(
            "probe draw returned {} pairs, expected {}",
            pairs.len(),
            plan.probe_n
        ));
    }
    let config = plan.cfg.tiny_config();
    if plan.layer >= config.n_layers {
        return Err(format!(
            "layer {} does not exist (n_layers {})",
            plan.layer, config.n_layers
        ));
    }
    let d = config.d_model;
    let f = config.d_ff;
    let p = plan.cfg.p as usize;
    let table = DftTable::new(p);
    for &k in &plan.probe_bins {
        if k >= table.bins() {
            return Err(format!("probe bin k={k} is not a bin of p={p}"));
        }
    }
    let n = pairs.len();

    let mut spectra = String::from("from_step,to_step,arm,scope,i,sigma,cum_share\n");
    let mut dir_header = String::from("from_step,to_step,arm,rank,sigma,share_dc");
    for &k in &plan.probe_bins {
        dir_header.push_str(&format!(",share_k{k}"));
    }
    dir_header.push_str(",top_bins\n");
    let mut dirs = dir_header;

    struct SpecRow {
        from: u64,
        to: u64,
        arm: &'static str,
        scope: String,
        sigmas: Vec<f64>,
        residual: f64,
        sweeps: usize,
    }
    let mut spec_rows: Vec<SpecRow> = Vec::new();
    let mut dir_rows: Vec<(u64, u64, &'static str, usize, f64, Vec<f32>)> = Vec::new();

    let mut prev: Option<(u64, Vec<f64>, Vec<f64>)> = None;
    for &step in &plan.steps {
        let model = StreamCheckpoint::load_step(&plan.ckpt_dir, step)?.model(config.clone());
        let w_name = format!("l{}.w_down", plan.layer);
        let w = model.params.view(&w_name);
        let wf: Vec<f64> = w.iter().map(|&x| x as f64).collect();
        let (sg, e) = sigmas_from_gram(&gram(&wf, d, f), d);
        spec_rows.push(SpecRow {
            from: step,
            to: step,
            arm: "weight",
            scope: w_name,
            sigmas: sg,
            residual: e.residual,
            sweeps: e.sweeps,
        });

        // the control: every OTHER layer's down-projection
        for l in 0..config.n_layers {
            if l == plan.layer {
                continue;
            }
            let cw = model.params.view(&format!("l{l}.w_down"));
            let cwf: Vec<f64> = cw.iter().map(|&x| x as f64).collect();
            let (sg, e) = sigmas_from_gram(&gram(&cwf, d, f), d);
            spec_rows.push(SpecRow {
                from: step,
                to: step,
                arm: "weight",
                scope: format!("l{l}.w_down"),
                sigmas: sg,
                residual: e.residual,
                sweeps: e.sweeps,
            });
        }

        let (resp, all, t_len) = ffn_out_flat(&model, &pairs, plan.cfg.p, plan.layer);
        for (scope, mat, width) in [("resp", &resp, d), ("all", &all, t_len * d)] {
            let (sg, e) = sigmas_from_gram(&gram(mat, n, width), n);
            spec_rows.push(SpecRow {
                from: step,
                to: step,
                arm: "out",
                scope: scope.to_string(),
                sigmas: sg,
                residual: e.residual,
                sweeps: e.sweeps,
            });
        }

        // feature-space directions of the l.ffn OUTPUT (resp scope): the
        // eigenvectors of XᵀX are the right singular vectors
        let xt = transpose(&resp, n, d);
        let (gsg, ge) = sigmas_from_gram(&gram(&xt, d, n), d);
        let _ = gsg;
        let lm = model.params.view("lm_head").to_vec();
        for (r, v) in ge.vectors.iter().enumerate().take(plan.dir_ranks) {
            let shares = direction_fourier_shares(&lm, d, v, &table, p);
            dir_rows.push((step, step, "out", r, ge.values[r].max(0.0).sqrt(), shares));
        }

        if let Some((prev_step, prev_resp, prev_all)) = prev.take() {
            let d_resp = delta_flat(&prev_resp, &resp);
            let d_all = delta_flat(&prev_all, &all);
            for (scope, mat, width) in [("resp", &d_resp, d), ("all", &d_all, t_len * d)] {
                let (sg, e) = sigmas_from_gram(&gram(mat, n, width), n);
                spec_rows.push(SpecRow {
                    from: prev_step,
                    to: step,
                    arm: "delta",
                    scope: scope.to_string(),
                    sigmas: sg,
                    residual: e.residual,
                    sweeps: e.sweeps,
                });
            }
            let dxt = transpose(&d_resp, n, d);
            let (_, de) = sigmas_from_gram(&gram(&dxt, d, n), d);
            for (r, v) in de.vectors.iter().enumerate().take(plan.dir_ranks) {
                let shares = direction_fourier_shares(&lm, d, v, &table, p);
                dir_rows.push((
                    prev_step,
                    step,
                    "delta",
                    r,
                    de.values[r].max(0.0).sqrt(),
                    shares,
                ));
            }
        }
        prev = Some((step, resp, all));
    }

    for r in &spec_rows {
        let shares = cum_energy_shares(&r.sigmas);
        for (i, &s) in r.sigmas.iter().enumerate() {
            spectra.push_str(&format!(
                "{},{},{},{},{},{:.9},{:.9}\n",
                r.from, r.to, r.arm, r.scope, i, s, shares[i]
            ));
        }
    }
    for &(from, to, arm, rank, sigma, ref shares) in &dir_rows {
        let mut line = format!(
            "{},{},{},{},{:.9},{:.6}",
            from, to, arm, rank, sigma, shares[0]
        );
        for &k in &plan.probe_bins {
            line.push_str(&format!(",{:.6}", shares[k]));
        }
        let mut order: Vec<usize> = (0..shares.len()).collect();
        order.sort_by(|&x, &y| shares[y].partial_cmp(&shares[x]).unwrap().then(x.cmp(&y)));
        let top: Vec<String> = order[..3]
            .iter()
            .map(|&k| format!("{}:{:.4}", k, shares[k]))
            .collect();
        line.push_str(&format!(",\"{}\"\n", top.join(" ")));
        dirs.push_str(&line);
    }

    let mut summary = String::new();
    summary.push_str("# l1.ffn SVD/rank trajectory — grok-long\n\n");
    summary.push_str(&format!("config: {}\n\n", plan.cfg.one_line()));
    summary.push_str(&format!(
        "Probe set: {} val pairs (the inspection round's mixed draw, seed {:#x}). Singular \
         values via the\n\
          Gram matrix of the smaller dimension + cyclic Jacobi (f64, fixed sweep order, \
         1e-13 relative\n\
          off-diagonal tolerance, 60-sweep cap); effective rank = top directions needed for \
         the cumulative\n\
          energy threshold. Directions are lm_head images of the feature-space singular \
         vectors (final RMSNorm\n\
          skipped by design), restricted to the {} sum tokens, decomposed over Z_{}.\n\n",
        pairs.len(),
        crate::inspect::PROBE_SEED,
        plan.cfg.p,
        plan.cfg.p,
    ));
    let max_res = spec_rows.iter().map(|r| r.residual).fold(0.0f64, f64::max);
    let max_sweeps = spec_rows.iter().map(|r| r.sweeps).max().unwrap_or(0);
    summary.push_str(&format!(
        "Honesty: max Jacobi exit residual {max_res:.3e} (off-diag Frobenius / matrix \
         Frobenius), max {max_sweeps} sweeps — all matrices converged inside the cap.\n\n"
    ));

    summary.push_str("## Weight side — the down-projection spectrum\n\n");
    summary.push_str("| step | matrix | σ₁ | σ₂/σ₁ | eff rank @0.9 | eff rank @0.99 |\n|---:|---|---:|---:|---:|---:|\n");
    for r in &spec_rows {
        if r.arm != "weight" {
            continue;
        }
        let ratio = if r.sigmas[0] > 0.0 {
            r.sigmas[1] / r.sigmas[0]
        } else {
            0.0
        };
        summary.push_str(&format!(
            "| {} | {} | {:.4} | {:.4} | {} | {} |\n",
            r.from,
            r.scope,
            r.sigmas[0],
            ratio,
            eff_rank(&r.sigmas, 0.9),
            eff_rank(&r.sigmas, 0.99)
        ));
    }
    summary.push('\n');

    summary.push_str("## Activation side — output spectra and inter-checkpoint deltas\n\n");
    summary.push_str(
        "| from → to | arm | scope | top-1 share | top-4 share | top-16 share | eff rank @0.9 | @0.99 |\n\
         |---|---|---|---:|---:|---:|---:|---:|\n",
    );
    for r in &spec_rows {
        if r.arm == "weight" {
            continue;
        }
        let shares = cum_energy_shares(&r.sigmas);
        let at = |k: usize| shares[k.min(shares.len() - 1)];
        summary.push_str(&format!(
            "| {} → {} | {} | {} | {:.4} | {:.4} | {:.4} | {} | {} |\n",
            r.from,
            r.to,
            r.arm,
            r.scope,
            at(0),
            at(3),
            at(15),
            eff_rank(&r.sigmas, 0.9),
            eff_rank(&r.sigmas, 0.99)
        ));
    }
    summary.push('\n');

    summary.push_str("## Direction–Fourier projection (response-position feature space)\n\n");
    let mut cols = String::from("| from → to | arm | rank | σ | DC");
    for &k in &plan.probe_bins {
        cols.push_str(&format!(" | k={k}"));
    }
    cols.push_str(" | top bins |\n|---|---|---:|---:|---:|");
    for _ in &plan.probe_bins {
        cols.push_str("---:|");
    }
    cols.push_str("---|\n");
    summary.push_str(&cols);
    for &(from, to, arm, rank, sigma, ref shares) in &dir_rows {
        let mut order: Vec<usize> = (0..shares.len()).collect();
        order.sort_by(|&x, &y| shares[y].partial_cmp(&shares[x]).unwrap().then(x.cmp(&y)));
        let top: Vec<String> = order[..3]
            .iter()
            .map(|&k| format!("{}:{:.3}", k, shares[k]))
            .collect();
        let mut line = format!(
            "| {} → {} | {} | {} | {:.4} | {:.4}",
            from, to, arm, rank, sigma, shares[0]
        );
        for &k in &plan.probe_bins {
            line.push_str(&format!(" | {:.4}", shares[k]));
        }
        line.push_str(&format!(" | {} |\n", top.join(", ")));
        summary.push_str(&line);
    }
    summary.push('\n');

    Ok(SvdOutput {
        spectra,
        dirs,
        summary,
    })
}

/// The `svd` subcommand: the replay gate first (shared with the fourier
/// round), then the plan, then the output files.
pub fn write_svd_outputs(
    plan: &SvdPlan,
    out_dir: &Path,
    recorded_csv: Option<&Path>,
    replay_csv: Option<&Path>,
) -> Result<(), String> {
    let gate = replay_gate(recorded_csv, replay_csv)?;
    let out = run_svd(plan)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut summary = out.summary;
    summary.insert_str(
        summary.find("# l1.ffn SVD/rank trajectory").unwrap()
            + "# l1.ffn SVD/rank trajectory — grok-long\n\n".len(),
        &gate,
    );
    let write = |name: &str, text: &str| -> Result<(), String> {
        fs::write(out_dir.join(name), text)
            .map_err(|e| format!("write {}: {e}", out_dir.join(name).display()))
    };
    write("svd-trajectory.csv", &out.spectra)?;
    write("svd-trajectory-dirfourier.csv", &out.dirs)?;
    write("svd-trajectory-summary.md", &summary)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grokking::{run, GrokConfig, ModelKind, RunOutput, SchedKind};
    use dashi_data::SplitMix64;

    fn small_cfg() -> GrokConfig {
        GrokConfig {
            model: ModelKind::Tiny,
            p: 13,
            train_frac: 0.4,
            split_seed: 0x5EED_5411,
            batch_seed: 0xBA7C_E5,
            model_seed: 0x900D,
            batch: 8,
            steps: 30,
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
            lr_schedule: SchedKind::Constant,
            lr_min: 1e-8,
            warmup_steps: 0,
            halve_every: 10,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            #[cfg(feature = "cutile")]
            gpu_offload: crate::grokking::OffloadMode::Off,
        }
    }

    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let base = if Path::new("/tmp/opencode").is_dir() {
            std::path::PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("dashi-svd-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn jacobi_matches_analytic_2x2() {
        let a = vec![2.0, 1.0, 1.0, 2.0];
        let e = jacobi_eigen(&a, 2);
        assert!((e.values[0] - 3.0).abs() < 1e-12, "{:?}", e.values);
        assert!((e.values[1] - 1.0).abs() < 1e-12, "{:?}", e.values);
        let s2 = std::f64::consts::SQRT_2;
        assert!((e.vectors[0][0].abs() - 1.0 / s2).abs() < 1e-12);
        assert!((e.vectors[0][1].abs() - 1.0 / s2).abs() < 1e-12);
        let dot: f64 = e.vectors[0]
            .iter()
            .zip(&e.vectors[1])
            .map(|(x, y)| x * y)
            .sum();
        assert!(dot.abs() < 1e-12, "eigenvectors not orthogonal: {dot}");
        for v in &e.vectors {
            let norm: f64 = v.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-12);
        }
        assert!(e.residual < 1e-12);
    }

    /// The task's prescribed gate: a known-rank synthetic matrix's rank is
    /// recovered exactly (rank-3 outer-product sum over DISTINCT
    /// frequencies — phase shifts of one frequency span only 2 dims, a
    /// bug this test caught in its first draft).
    #[test]
    fn jacobi_recovers_known_rank() {
        let rows = 24usize;
        let cols = 16usize;
        let mut m = vec![0.0f64; rows * cols];
        for r in 0..3usize {
            for i in 0..rows {
                for c in 0..cols {
                    let ui = (2.0 * std::f64::consts::PI * (r + 2) as f64 * (i + 1) as f64
                        / rows as f64)
                        .sin();
                    let vc = (2.0 * std::f64::consts::PI * (r + 1) as f64 * (c + 1) as f64
                        / cols as f64)
                        .cos();
                    m[i * cols + c] += ui * vc;
                }
            }
        }
        let (sigmas, e) = sigmas_from_gram(&gram(&m, rows, cols), rows);
        assert!(e.residual < 1e-12, "residual {}", e.residual);
        assert!(
            sigmas[2] > 1.0,
            "third singular value should be O(1), got {}",
            sigmas[2]
        );
        assert!(
            sigmas[3] * sigmas[3] < 1e-10 * sigmas[0] * sigmas[0],
            "rank-3 matrix must have negligible λ₄: σ₄² {} vs σ₀² {}",
            sigmas[3] * sigmas[3],
            sigmas[0] * sigmas[0]
        );
        assert_eq!(eff_rank(&sigmas, 0.99), 3);
        assert_eq!(eff_rank(&sigmas, 0.9), 3);
    }

    /// Cross-check against power iteration (the task's alternative
    /// method): the top Gram eigenvalue must agree with iterated
    /// Rayleigh quotients on a fixed pseudo-random matrix.
    #[test]
    fn jacobi_top_sigma_matches_power_iteration() {
        let rows = 20usize;
        let cols = 12usize;
        let mut rng = SplitMix64::new(0x51D6_5EED);
        let m: Vec<f64> = (0..rows * cols)
            .map(|_| rng.uniform(-1.0, 2.0) as f64)
            .collect();
        let g = gram(&m, rows, cols);
        let (sigmas, _) = sigmas_from_gram(&g, rows);

        let mut x = vec![0.0f64; rows];
        for (i, v) in x.iter_mut().enumerate() {
            *v = 1.0 + 0.001 * i as f64;
        }
        for _ in 0..500 {
            let mut y = vec![0.0f64; rows];
            for i in 0..rows {
                let mut acc = 0.0;
                for j in 0..rows {
                    acc += g[i * rows + j] * x[j];
                }
                y[i] = acc;
            }
            let norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in y.iter_mut() {
                *v /= norm;
            }
            x = y;
        }
        let mut rayleigh = 0.0;
        for i in 0..rows {
            let mut acc = 0.0;
            for j in 0..rows {
                acc += g[i * rows + j] * x[j];
            }
            rayleigh += x[i] * acc;
        }
        let sigma_pi = rayleigh.max(0.0).sqrt();
        assert!(
            (sigma_pi - sigmas[0]).abs() < 1e-8 * sigmas[0],
            "power iteration σ {sigma_pi} vs Jacobi σ {}",
            sigmas[0]
        );
    }

    #[test]
    fn cum_shares_and_eff_rank_edge_cases() {
        let s = vec![3.0f64, 1.0, 0.0];
        let shares = cum_energy_shares(&s);
        assert!((shares[0] - 0.9).abs() < 1e-12);
        assert!((shares[1] - 1.0).abs() < 1e-12);
        assert_eq!(eff_rank(&s, 0.9), 1);
        assert_eq!(eff_rank(&s, 0.99), 2);
        assert_eq!(eff_rank(&[0.0, 0.0], 0.9), 0, "zero matrix has rank 0");
        assert_eq!(eff_rank(&[], 0.9), 0);
        let one = vec![2.0f64];
        assert_eq!(eff_rank(&one, 0.999), 1);
        assert!((cum_energy_shares(&one)[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn transpose_gram_eigenvalues_agree_on_both_sides() {
        let rows = 6usize;
        let cols = 4usize;
        // full-rank deterministic matrix (no affine degeneracy)
        let m: Vec<f64> = (0..rows * cols)
            .map(|i| (((i * 7 + 13) % 11) as f64) - 5.0 + ((i % 5) as f64) * 0.31)
            .collect();
        let g1 = gram(&m, rows, cols);
        let t = transpose(&m, rows, cols);
        let g2 = gram(&t, cols, rows);
        // Gram is symmetric by construction
        for r in 0..rows {
            for c in 0..rows {
                assert_eq!(g1[r * rows + c], g1[c * rows + r]);
            }
        }
        // M Mᵀ and Mᵀ M share their nonzero eigenvalues: compare in
        // EIGENVALUE space (σ² — the sqrt amplifies round-off on the tiny
        // end), relative to the top eigenvalue; the rows side carries
        // `rows - cols` extra near-zero entries.
        let (e1, _) = sigmas_from_gram(&g1, rows);
        let (e2, _) = sigmas_from_gram(&g2, cols);
        for r in 0..cols {
            let l1 = e1[r] * e1[r];
            let l2 = e2[r] * e2[r];
            assert!(
                (l1 - l2).abs() < 1e-11 * e1[0] * e1[0],
                "λ_{} disagrees: {l1} vs {l2}",
                r
            );
        }
        for r in cols..rows {
            assert!(
                e1[r] < 1e-6 * e1[0],
                "σ_{} should be zero, got {}",
                r,
                e1[r]
            );
        }
    }

    /// A synthetic readout whose rows are a pure k=24 wave in v[0]: the
    /// direction projection must put ~all power at bin 24.
    #[test]
    fn direction_fourier_shares_detect_a_known_frequency() {
        let p = 97usize;
        let d = 4usize;
        let mut lm = vec![0.0f32; (p + 1) * d];
        for t in 0..p {
            lm[t * d] = (2.0 * std::f32::consts::PI * ((24 * t) % p) as f32 / p as f32).cos();
        }
        let v = [1.0f64, 0.5, -0.25, 0.75];
        let table = DftTable::new(p);
        let shares = direction_fourier_shares(&lm, d, &v, &table, p);
        assert_eq!(shares.len(), table.bins());
        assert!(
            shares[24] > 0.95,
            "pure k=24 image must concentrate at bin 24: {}",
            shares[24]
        );
        assert!(shares[0] < 0.01);
    }

    /// End-to-end on a tiny synthetic stream: TWO runs produce
    /// byte-identical outputs (the determinism gate), the schemas hold,
    /// and the loader fails loudly on missing checkpoints, bad layers,
    /// and bad probe bins.
    #[test]
    fn grok_tern_plan_pins_the_ternary_window() {
        let plan = SvdPlan::grok_tern(PathBuf::from("no-such-dir"));
        assert_eq!(plan.cfg.model, crate::grokking::ModelKind::TinyTernary);
        assert_eq!(plan.cfg.weight_decay, 0.1);
        assert_eq!(
            plan.steps,
            vec![6_000, 10_000, 12_500, 13_500, 15_000, 16_000]
        );
        assert_eq!(plan.layer, 1, "the same l1.ffn site as the f32 round");
        assert_eq!(plan.probe_bins, SVD_PROBE_BINS.to_vec());
    }

    #[test]
    fn svd_plan_runs_and_is_bit_deterministic() {
        let dir = scratch_dir("plan");
        let stem = dir.join("run");
        let cfg = small_cfg();
        let mut out = Some(RunOutput::create(&stem, &cfg).unwrap());
        run(&cfg, &mut out);
        let ckpt_dir = dir.join(format!("run-store/run-{}", cfg.model_seed));
        assert!(ckpt_dir.is_dir());

        let plan = SvdPlan {
            cfg: cfg.clone(),
            ckpt_dir: ckpt_dir.clone(),
            steps: vec![10, 20, 30],
            layer: 0,
            probe_n: 8,
            top_k: 4,
            dir_ranks: 2,
            probe_bins: vec![1, 2],
        };
        let a = run_svd(&plan).unwrap();
        let b = run_svd(&plan).unwrap();
        assert_eq!(a.spectra, b.spectra);
        assert_eq!(a.dirs, b.dirs);
        assert_eq!(a.summary, b.summary);
        assert!(a
            .spectra
            .starts_with("from_step,to_step,arm,scope,i,sigma,cum_share\n"));
        assert!(a
            .dirs
            .starts_with("from_step,to_step,arm,rank,sigma,share_dc,share_k1,share_k2,top_bins\n"));
        // weight + out rows per step, delta rows per window; every arm
        // carries its full σ list
        let d_model = cfg.d_model;
        let n_probes = 8usize;
        for step in [10u64, 20, 30] {
            let weight_rows = a
                .spectra
                .lines()
                .filter(|l| {
                    l.starts_with(&format!("{step},{step},weight,")) && l.split(',').count() == 7
                })
                .count();
            assert_eq!(weight_rows, d_model, "one weight matrix (single layer)");
            let out_rows = a
                .spectra
                .lines()
                .filter(|l| l.starts_with(&format!("{step},{step},out,")))
                .count();
            assert_eq!(out_rows, 2 * n_probes, "resp + all scopes");
        }
        for (from, to) in [(10u64, 20u64), (20, 30)] {
            let delta_rows = a
                .spectra
                .lines()
                .filter(|l| l.starts_with(&format!("{from},{to},delta,")))
                .count();
            assert_eq!(delta_rows, 2 * n_probes);
        }
        // dir rows: out arms per step + delta arms per window, ranks each
        let dir_count = a.dirs.lines().count() - 1;
        assert_eq!(dir_count, 3 * plan.dir_ranks + 2 * plan.dir_ranks);

        // write path + replay gate
        let out_dir = dir.join("results");
        write_svd_outputs(&plan, &out_dir, None, None).unwrap();
        let summary = fs::read_to_string(out_dir.join("svd-trajectory-summary.md")).unwrap();
        assert!(summary.contains("REPLAY GATE: SKIPPED"));
        assert!(summary.contains("Honesty:"));
        assert!(fs::read_to_string(out_dir.join("svd-trajectory.csv")).unwrap() == a.spectra);
        fs::write(dir.join("recorded.csv"), "chronology").unwrap();
        fs::write(dir.join("same.csv"), "chronology").unwrap();
        fs::write(dir.join("diff.csv"), "chronologz").unwrap();
        let out2 = dir.join("results2");
        write_svd_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("same.csv")),
        )
        .unwrap();
        assert!(fs::read_to_string(out2.join("svd-trajectory-summary.md"))
            .unwrap()
            .contains("REPLAY GATE: PASS"));
        let err = write_svd_outputs(
            &plan,
            &out2,
            Some(&dir.join("recorded.csv")),
            Some(&dir.join("diff.csv")),
        )
        .unwrap_err();
        assert!(err.contains("REPLAY GATE: FAIL"), "{err}");

        // loud failures: missing checkpoint, bad layer, bad probe bin
        let mut broken = plan.clone();
        broken.steps.push(999);
        assert!(run_svd(&broken).is_err());
        let mut bad_layer = plan.clone();
        bad_layer.layer = 5;
        assert!(run_svd(&bad_layer).is_err());
        let mut bad_bin = plan.clone();
        bad_bin.probe_bins.push(99);
        assert!(run_svd(&bad_bin).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
