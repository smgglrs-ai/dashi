//! The val-curvature harness (`curv` subcommand, dashi #3 item 2):
//! finite-difference dynamics of a recorded eval chronology — val-accuracy
//! first/second differences and val-CE slopes through a step window, with an
//! optional transition-anchored join across two arms (the f32 baseline's
//! 42.5k window vs the ternary's 15k window on a common relative axis).
//!
//! Pure text math over the recorded CSVs — no checkpoints touched, nothing
//! recomputed; the numbers are properties of the recorded artifacts.

#[derive(Debug, Clone, PartialEq)]
pub struct EvalRow {
    pub step: u64,
    pub train_loss: f32,
    pub train_acc: f32,
    pub val_loss: f32,
    pub val_acc: f32,
}

/// Parse a recorded chronology CSV: `#` comment lines skipped, the
/// `step,train_loss,train_acc,val_loss,val_acc` header expected, data
/// rows ascending by step. Garbage fails loudly, never silently.
pub fn parse_csv(text: &str) -> Result<Vec<EvalRow>, String> {
    let mut rows: Vec<EvalRow> = Vec::new();
    let mut saw_header = false;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !saw_header {
            if line != "step,train_loss,train_acc,val_loss,val_acc" {
                return Err(format!("unexpected CSV header: {line:?}"));
            }
            saw_header = true;
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        if f.len() != 5 {
            return Err(format!("bad data row ({} fields): {line:?}", f.len()));
        }
        let step: u64 = f[0]
            .trim()
            .parse()
            .map_err(|_| format!("bad step {line:?}"))?;
        let num = |i: usize| -> Result<f32, String> {
            f[i].trim()
                .parse::<f32>()
                .map_err(|_| format!("bad field {line:?}"))
        };
        let row = EvalRow {
            step,
            train_loss: num(1)?,
            train_acc: num(2)?,
            val_loss: num(3)?,
            val_acc: num(4)?,
        };
        if let Some(prev) = rows.last() {
            if prev.step >= row.step {
                return Err(format!("steps not ascending at {}", row.step));
            }
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("no data rows".into());
    }
    Ok(rows)
}

#[derive(Debug, Clone, PartialEq)]
pub struct CurvRow {
    pub step: u64,
    /// steps from the window center (the transition anchor)
    pub rel: i64,
    pub val_acc: f64,
    /// per-interval first difference (None on the window's first row)
    pub d_acc: Option<f64>,
    /// per-interval second difference (None on the first two)
    pub d2_acc: Option<f64>,
    pub val_ce: f64,
    pub d_ce: Option<f64>,
}

impl CurvRow {
    pub fn csv_line(&self) -> String {
        let opt = |v: &Option<f64>| v.map(|x| format!("{x:.6}")).unwrap_or_default();
        format!(
            "{},{},{:.6},{},{},{:.6},{}\n",
            self.step,
            self.rel,
            self.val_acc,
            opt(&self.d_acc),
            opt(&self.d2_acc),
            self.val_ce,
            opt(&self.d_ce),
        )
    }
}

pub const CURV_HEADER: &str = "step,rel,val_acc,d_acc,d2_acc,val_ce,d_ce\n";

/// Curvature over [center - half, center + half], with per-interval
/// differences (the recorded eval cadence — 250 for every grok arm — is
/// the interval unit; mixed cadences are refused).
pub fn curvature(
    rows: &[EvalRow],
    center: u64,
    half: u64,
) -> Result<(Vec<CurvRow>, String), String> {
    if rows.len() < 2 {
        return Err("need at least two eval rows".into());
    }
    let cadence = rows[1].step - rows[0].step;
    for w in rows.windows(2) {
        if w[1].step - w[0].step != cadence {
            return Err("mixed eval cadence — the finite differences need a uniform grid".into());
        }
    }
    let lo = center.saturating_sub(half);
    let hi = center + half;
    let mut out = Vec::new();
    let mut prev_acc: Option<f64> = None;
    let mut prev_d: Option<f64> = None;
    let mut prev_ce: Option<f64> = None;
    for r in rows {
        let acc = r.val_acc as f64;
        let ce = r.val_loss as f64;
        let d_acc = prev_acc.map(|p| acc - p);
        let d2 = match (&prev_d, &d_acc) {
            (Some(p), Some(d)) => Some(d - p),
            _ => None,
        };
        let d_ce = prev_ce.map(|p| ce - p);
        if r.step >= lo && r.step <= hi {
            out.push(CurvRow {
                step: r.step,
                rel: r.step as i64 - center as i64,
                val_acc: acc,
                d_acc,
                d2_acc: d2,
                val_ce: ce,
                d_ce,
            });
        }
        prev_acc = Some(acc);
        prev_d = d_acc;
        prev_ce = Some(ce);
    }
    if out.is_empty() {
        return Err(format!("no eval rows in [{lo}, {hi}]"));
    }
    // window summary: the curvature peak (max |d2|), the largest single
    // climb, and the CE trend
    let peak = out
        .iter()
        .filter_map(|r| r.d2_acc.map(|d| (d.abs(), r)))
        .fold(None::<(f64, &CurvRow)>, |best, (d, r)| match best {
            Some((bd, _)) if bd >= d => best,
            _ => Some((d, r)),
        });
    let max_climb = out.iter().filter_map(|r| r.d_acc.map(|d| (d, r))).fold(
        None::<(f64, &CurvRow)>,
        |best, (d, r)| match best {
            Some((bd, _)) if bd >= d => best,
            _ => Some((d, r)),
        },
    );
    let ce_drop: f64 = out.last().unwrap().val_ce - out[0].val_ce;
    let span = out.last().unwrap().step - out[0].step;
    let mut summary = String::new();
    if let Some((d, r)) = peak {
        summary.push_str(&format!(
            "curvature peak |d2| = {d:.4} pts/interval at step {} (rel {})\n",
            r.step, r.rel
        ));
    }
    if let Some((d, r)) = max_climb {
        summary.push_str(&format!(
            "largest single-interval climb = {d:.4} pts at step {} (rel {})\n",
            r.step, r.rel
        ));
    }
    summary.push_str(&format!(
        "val CE: {:.4} -> {:.4} over {} steps (slope {:.6} nats/step)\n",
        out[0].val_ce,
        out.last().unwrap().val_ce,
        span,
        ce_drop / span as f64
    ));
    Ok((out, summary))
}

/// The aligned join across two arms on the relative axis. Both arms must
/// share the eval cadence; rows are joined where the relative steps match.
pub fn aligned_join(a: &[CurvRow], b: &[CurvRow]) -> String {
    let mut s = String::from("rel,a_step,b_step,a_acc,b_acc,a_d2,b_d2,a_ce,b_ce\n");
    for ra in a {
        if let Some(rb) = b.iter().find(|r| r.rel == ra.rel) {
            let opt = |v: &Option<f64>| v.map(|x| format!("{x:.4}")).unwrap_or_default();
            s.push_str(&format!(
                "{},{},{},{:.4},{:.4},{},{},{:.4},{:.4}\n",
                ra.rel,
                ra.step,
                rb.step,
                ra.val_acc,
                rb.val_acc,
                opt(&ra.d2_acc),
                opt(&rb.d2_acc),
                ra.val_ce,
                rb.val_ce,
            ));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth() -> Vec<EvalRow> {
        // a mini S-curve: flat 0.40, climb to 0.95, flat; CE mirrors it
        (0..=10)
            .map(|i| {
                let acc = if i < 4 {
                    0.40
                } else if i < 8 {
                    0.40 + 0.14 * (i - 4) as f32
                } else {
                    0.95
                };
                let ce = 2.5 - 2.0 * (acc - 0.4);
                EvalRow {
                    step: i as u64 * 250,
                    train_loss: 0.01,
                    train_acc: 1.0,
                    val_loss: ce,
                    val_acc: acc,
                }
            })
            .collect()
    }

    #[test]
    fn parse_rejects_garbage_and_orders() {
        let rows =
            parse_csv("# c\nstep,train_loss,train_acc,val_loss,val_acc\n0,1,2,3,4\n250,1,2,3,5\n")
                .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].val_acc, 5.0);
        assert!(parse_csv("step,train_loss,train_acc,val_loss,val_acc\n").is_err());
        assert!(parse_csv("no header\n0,1,2,3,4\n").is_err());
        assert!(
            parse_csv("step,train_loss,train_acc,val_loss,val_acc\n250,1,2,3,4\n0,1,2,3,4\n")
                .is_err(),
            "non-ascending steps refused"
        );
        assert!(parse_csv("step,train_loss,train_acc,val_loss,val_acc\n0,1,2,3\n").is_err());
    }

    #[test]
    fn curvature_finds_the_peak_and_slopes() {
        let rows = synth();
        let (table, summary) = curvature(&rows, 1250, 750).unwrap();
        assert_eq!(table.first().unwrap().step, 500);
        assert_eq!(table.last().unwrap().step, 2000);
        // first row in-window has no first difference (its predecessor is
        // outside the window but the differences run over the FULL series)
        assert_eq!(table[0].d_acc, Some(0.0));
        // the climb starts at step 1250 (d=0.14 from the flat plateau),
        // which is also the curvature peak (d2 jumps 0 -> 0.14); the
        // tolerance is f32-eps — the synth values round-trip through f32
        let r1250 = table.iter().find(|r| r.step == 1250).unwrap();
        assert!((r1250.d_acc.unwrap() - 0.14).abs() < 1e-6);
        assert!((r1250.d2_acc.unwrap() - 0.14).abs() < 1e-6);
        assert!(summary.contains("curvature peak"));
        assert!(summary.contains("nats/step"));
        // window bounds respected
        assert!(table.iter().all(|r| r.step + 750 >= 1250 && r.step <= 2000));
    }

    #[test]
    fn aligned_join_matches_on_relative_steps() {
        let rows = synth();
        let (a, _) = curvature(&rows, 1250, 500).unwrap();
        // second arm: same shape, center shifted one interval later
        let (b, _) = curvature(&rows, 1500, 500).unwrap();
        let joined = aligned_join(&a, &b);
        assert!(joined.starts_with("rel,a_step,b_step,a_acc,b_acc,a_d2,b_d2,a_ce,b_ce\n"));
        // rel=0 exists in both (a step 1250? not an eval step — the join is
        // on REL steps that exist in both tables)
        let lines: Vec<&str> = joined.lines().skip(1).collect();
        assert!(!lines.is_empty());
        for line in lines {
            let f: Vec<&str> = line.split(',').collect();
            let rel: i64 = f[0].parse().unwrap();
            assert!((a.iter().any(|r| r.rel == rel)));
            assert!((b.iter().any(|r| r.rel == rel)));
        }
    }
}
