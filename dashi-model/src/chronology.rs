//! The fossil record: per-step, per-position loss history.
//!
//! Every training step appends one [`StepRecord`] — the mean loss, the batch
//! index that produced it, and the per-position losses underneath the mean.
//! The record is the unit of replay: `loss` is exactly the mean of
//! `per_position` under the model's fixed reduction order (positions
//! ascending, divided once), so any downstream analysis can re-derive — and
//! verify — the aggregate from the fossils. Serialized alongside every
//! checkpoint (see [`crate::checkpoint`]).

/// One training step's loss record.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRecord {
    /// 0-based training step (the update this loss was measured BEFORE).
    pub step: u64,
    /// The batcher call index that produced this step's window.
    pub batch_index: u64,
    /// Mean loss over positions, positions ascending, divided once.
    pub loss: f32,
    /// Per-position losses, positions ascending: position `t` is the loss of
    /// predicting `tokens[t + 1]` from `tokens[..=t]`.
    pub per_position: Vec<f32>,
}

/// The full loss history of a training run, in step order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LossChronology {
    pub per_step: Vec<StepRecord>,
}

impl LossChronology {
    pub fn new() -> Self {
        LossChronology { per_step: Vec::new() }
    }

    pub fn record(&mut self, rec: StepRecord) {
        self.per_step.push(rec);
    }

    pub fn records(&self) -> &[StepRecord] {
        &self.per_step
    }

    pub fn len(&self) -> usize {
        self.per_step.len()
    }

    pub fn is_empty(&self) -> bool {
        self.per_step.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chronology_records_in_step_order() {
        let mut ch = LossChronology::new();
        assert!(ch.is_empty());
        for s in 0..3u64 {
            ch.record(StepRecord {
                step: s,
                batch_index: s,
                loss: 1.0 / (s + 1) as f32,
                per_position: vec![0.5; s as usize + 1],
            });
        }
        assert_eq!(ch.len(), 3);
        assert_eq!(ch.records().len(), 3);
        assert!(ch
            .records()
            .windows(2)
            .all(|w| w[0].step < w[1].step));
        assert_eq!(ch.records()[2].per_position.len(), 3);
        let mut ch2 = LossChronology::new();
        ch2.record(ch.records()[0].clone());
        assert_eq!(ch2.records()[0], ch.records()[0]);
    }
}
