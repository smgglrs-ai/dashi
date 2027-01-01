//! Deterministic tokenized corpus + batch schedule.
//!
//! The corpus is ONE flat token stream: documents concatenated in document
//! order, separated by a fixed separator token (the separator is part of the
//! experiment's identity — it is a real token the model trains on, not a
//! boundary marker the pipeline hides).
//!
//! The batcher is the pure-function core of the data pipeline: batch `i` is a
//! function of `(corpus, seq_len, stride, i)` and NOTHING else. Windows slide
//! over the flat stream in `seq_len + 1` token slices (input = the first
//! `seq_len` tokens, targets = the last `seq_len`), advancing by `stride`
//! starts per call and wrapping at the epoch boundary by modular arithmetic —
//! so `next()` is exactly "increment the index, delegate to `batch_at`", and
//! replaying a run needs only the recorded index, never the call history.

/// The default separator token inserted between documents.
pub const DEFAULT_SEP: u32 = 0;

/// Errors at the corpus/batcher API boundary. `Result`, never a panic: a
/// too-short corpus is an experiment-configuration mistake, and the rig
/// reports it like any other failed precondition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorpusError {
    EmptyCorpus,
    ZeroSeqLen,
    ZeroStride,
    SequenceTooLong { corpus_len: usize, seq_len: usize },
}

impl std::fmt::Display for CorpusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CorpusError::EmptyCorpus => write!(f, "corpus is empty"),
            CorpusError::ZeroSeqLen => write!(f, "seq_len must be >= 1"),
            CorpusError::ZeroStride => write!(f, "stride must be >= 1"),
            CorpusError::SequenceTooLong {
                corpus_len,
                seq_len,
            } => write!(
                f,
                "seq_len {seq_len} needs a window of seq_len+1 tokens, corpus has {corpus_len}"
            ),
        }
    }
}

impl std::error::Error for CorpusError {}

/// A tokenized corpus: documents concatenated in document order around a
/// fixed separator token into one flat stream.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenCorpus {
    flat: Vec<u32>,
    sep: u32,
}

impl TokenCorpus {
    /// Concatenate `docs` in order with [`DEFAULT_SEP`] between neighbors.
    pub fn from_docs(docs: Vec<Vec<u32>>) -> Self {
        TokenCorpus::from_docs_with_sep(docs, DEFAULT_SEP)
    }

    /// Concatenate `docs` in order with `sep` between neighbors (never
    /// leading or trailing — `sep` only separates, it does not terminate).
    pub fn from_docs_with_sep(docs: Vec<Vec<u32>>, sep: u32) -> Self {
        let total: usize =
            docs.iter().map(|d| d.len()).sum::<usize>() + docs.len().saturating_sub(1);
        let mut flat = Vec::with_capacity(total);
        for (i, doc) in docs.into_iter().enumerate() {
            if i > 0 {
                flat.push(sep);
            }
            flat.extend(doc);
        }
        TokenCorpus { flat, sep }
    }

    pub fn sep(&self) -> u32 {
        self.sep
    }

    /// The flat token stream — the substrate every window slices.
    pub fn flat(&self) -> &[u32] {
        &self.flat
    }

    pub fn len(&self) -> usize {
        self.flat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.flat.is_empty()
    }
}

/// One training window: `input` = window `[..seq_len]`, `targets` =
/// window `[1..]` — position `t` predicts `targets[t]`, so the two views
/// overlap by `seq_len - 1` tokens and every target is a real next token.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    pub input: Vec<u32>,
    pub targets: Vec<u32>,
}

impl Batch {
    /// The full flat window the model consumes: `input` extended by the final
    /// target. Feeding this to the LM makes position `t` read `input[t]` and
    /// predict `targets[t]` — the exact alignment the batch advertises.
    pub fn tokens(&self) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(self.input.len() + 1);
        tokens.extend_from_slice(&self.input);
        if let Some(&last) = self.targets.last() {
            tokens.push(last);
        }
        tokens
    }
}

/// Sliding-window batcher over a [`TokenCorpus`]. Batch `i` is the pure
/// function `window_at(corpus, seq_len, stride, i)`; the only mutable state
/// is the call index.
#[derive(Debug, Clone)]
pub struct CorpusBatcher<'a> {
    corpus: &'a TokenCorpus,
    seq_len: usize,
    stride: usize,
    num_windows: usize,
    index: usize,
}

impl<'a> CorpusBatcher<'a> {
    /// Stride-1 batcher (the default schedule).
    pub fn new(corpus: &'a TokenCorpus, seq_len: usize) -> Result<Self, CorpusError> {
        CorpusBatcher::with_stride(corpus, seq_len, 1)
    }

    /// Windows advance `stride` starts per call. Errors — never panics — on
    /// an empty corpus, `seq_len == 0`, `stride == 0`, or a corpus shorter
    /// than one full window (`seq_len + 1` tokens).
    pub fn with_stride(
        corpus: &'a TokenCorpus,
        seq_len: usize,
        stride: usize,
    ) -> Result<Self, CorpusError> {
        if corpus.is_empty() {
            return Err(CorpusError::EmptyCorpus);
        }
        if seq_len == 0 {
            return Err(CorpusError::ZeroSeqLen);
        }
        if stride == 0 {
            return Err(CorpusError::ZeroStride);
        }
        // len >= seq_len + 1 <=> seq_len < len (overflow-free form)
        if seq_len >= corpus.len() {
            return Err(CorpusError::SequenceTooLong {
                corpus_len: corpus.len(),
                seq_len,
            });
        }
        Ok(CorpusBatcher {
            corpus,
            seq_len,
            stride,
            num_windows: corpus.len() - seq_len,
            index: 0,
        })
    }

    /// Windows per epoch: `corpus_len - seq_len` starts of `seq_len + 1`
    /// tokens each.
    pub fn num_windows(&self) -> usize {
        self.num_windows
    }

    /// The call index `next()` will serve next.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Epoch wrap by modular arithmetic — the pure function of the call
    /// index. Computed as `((i % m) * (stride % m)) % m` so no intermediate
    /// can overflow before the corpus exceeds 2^32 tokens.
    pub fn window_start(&self, i: usize) -> usize {
        let m = self.num_windows;
        ((i % m).wrapping_mul(self.stride % m)) % m
    }

    /// Batch `i` — a pure function of `(corpus, seq_len, stride, i)`.
    pub fn batch_at(&self, i: usize) -> Batch {
        let start = self.window_start(i);
        let window = &self.corpus.flat[start..start + self.seq_len + 1];
        Batch {
            input: window[..self.seq_len].to_vec(),
            targets: window[1..].to_vec(),
        }
    }

    /// Move the cursor to `index` — a pure cursor jump. `batch_at` is a
    /// pure function of the index, so seeking is the resume path's only
    /// data dependency; every index is valid (the epoch wraps).
    pub fn seek(&mut self, index: usize) {
        self.index = index;
    }

    /// Serve batch `index`, then advance. The epoch wraps, so a valid batcher
    /// always yields `Some` — the `Option` keeps the stream shape honest about
    /// the batcher being an iterator-like cursor, not an unbounded producer.
    pub fn next(&mut self) -> Option<Batch> {
        let batch = self.batch_at(self.index);
        self.index = self.index.wrapping_add(1);
        Some(batch)
    }
}

/// The free-function pure accessor: `batch_at(corpus, seq_len, i)` with the
/// default stride-1 schedule. Validates on every call, so it can never slice
/// an invalid corpus even when called standalone.
pub fn batch_at(corpus: &TokenCorpus, seq_len: usize, i: usize) -> Result<Batch, CorpusError> {
    let batcher = CorpusBatcher::new(corpus, seq_len)?;
    Ok(batcher.batch_at(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_corpus() -> TokenCorpus {
        TokenCorpus::from_docs_with_sep(vec![vec![1, 2, 3, 4], vec![5, 6, 7]], 9)
    }

    #[test]
    fn from_docs_concatenates_with_separator_between_neighbors() {
        let c = demo_corpus();
        assert_eq!(c.flat(), &[1, 2, 3, 4, 9, 5, 6, 7]);
        assert_eq!(c.sep(), 9);
        assert_eq!(c.len(), 8);
        // default-sep form
        let d = TokenCorpus::from_docs(vec![vec![1], vec![2]]);
        assert_eq!(d.flat(), &[1, DEFAULT_SEP, 2]);
        // single doc: no separator at all
        let s = TokenCorpus::from_docs(vec![vec![7, 8]]);
        assert_eq!(s.flat(), &[7, 8]);
        // empty docs list: an empty stream, not a panic
        assert!(TokenCorpus::from_docs(vec![]).is_empty());
        // separators live between NEIGHBORS regardless of doc content, so
        // two empty docs yield exactly one separator token
        assert_eq!(
            TokenCorpus::from_docs(vec![vec![], vec![]]).flat(),
            &[DEFAULT_SEP]
        );
    }

    #[test]
    fn batch_input_target_alignment() {
        let c = demo_corpus();
        let b = batch_at(&c, 4, 0).unwrap();
        assert_eq!(b.input, &[1, 2, 3, 4]);
        assert_eq!(b.targets, &[2, 3, 4, 9]);
        // overlap invariant: targets[t] == input[t+1] for t < seq_len-1
        for t in 0..3 {
            assert_eq!(b.targets[t], b.input[t + 1]);
        }
        // tokens() reconstructs the full window the model trains on
        assert_eq!(b.tokens(), &[1, 2, 3, 4, 9]);
    }

    #[test]
    fn batch_at_is_pure_in_the_index() {
        let c = demo_corpus();
        let batcher = CorpusBatcher::new(&c, 3).unwrap();
        for i in 0..3 * batcher.num_windows() + 5 {
            let a = batcher.batch_at(i);
            let b = batcher.batch_at(i);
            assert_eq!(a, b, "batch_at({i}) not stable");
            // agrees with the free function
            assert_eq!(a, batch_at(&c, 3, i).unwrap());
            // slices the real stream: window matches flat[start..start+seq_len+1]
            let start = batcher.window_start(i);
            assert_eq!(a.tokens(), &c.flat()[start..start + 4]);
        }
    }

    #[test]
    fn window_stream_wraps_at_epoch_boundaries() {
        let c = demo_corpus(); // len 8, seq_len 3 -> 5 windows per epoch
        let mut batcher = CorpusBatcher::new(&c, 3).unwrap();
        assert_eq!(batcher.num_windows(), 5);
        let mut served = Vec::new();
        for i in 0..12 {
            assert_eq!(batcher.index(), i);
            served.push(batcher.next().unwrap());
        }
        // epoch 0: starts 0..4; epoch 1 restarts at 0
        for (i, b) in served.iter().enumerate() {
            let expected = batcher.batch_at(i);
            assert_eq!(*b, expected, "next() diverged from batch_at at {i}");
        }
        assert_eq!(served[5], served[0]);
        assert_eq!(served[10], served[0]);
        // the last window of an epoch ends at the stream end
        assert_eq!(batcher.batch_at(4).tokens(), &c.flat()[4..8]);
    }

    #[test]
    fn stride_advances_and_wraps_deterministically() {
        let c = demo_corpus();
        let batcher = CorpusBatcher::with_stride(&c, 3, 2).unwrap();
        // starts 0, 2, 4, then (6 % 5) = 1, (8 % 5) = 3, (10 % 5) = 0 ...
        let starts: Vec<usize> = (0..7).map(|i| batcher.window_start(i)).collect();
        assert_eq!(starts, vec![0, 2, 4, 1, 3, 0, 2]);
        for (i, &s) in starts.iter().enumerate() {
            assert_eq!(batcher.batch_at(i).tokens(), &c.flat()[s..s + 4]);
        }
    }

    #[test]
    fn seek_moves_the_cursor_purely() {
        let c = demo_corpus();
        let mut batcher = CorpusBatcher::new(&c, 3).unwrap();
        assert_eq!(batcher.index(), 0);
        batcher.seek(7);
        assert_eq!(batcher.index(), 7);
        assert_eq!(batcher.next().unwrap(), batcher.batch_at(7));
        assert_eq!(batcher.index(), 8);
        // seeking past an epoch boundary is legal — batch_at wraps
        batcher.seek(10_000);
        let b = batcher.next().unwrap();
        assert_eq!(b, batcher.batch_at(10_000));
    }

    #[test]
    fn invalid_configurations_error_not_panic() {
        let c = demo_corpus();
        assert!(matches!(
            CorpusBatcher::new(&TokenCorpus::from_docs(vec![]), 3),
            Err(CorpusError::EmptyCorpus)
        ));
        assert!(matches!(
            CorpusBatcher::new(&c, 0),
            Err(CorpusError::ZeroSeqLen)
        ));
        assert!(matches!(
            CorpusBatcher::with_stride(&c, 3, 0),
            Err(CorpusError::ZeroStride)
        ));
        assert!(matches!(
            CorpusBatcher::new(&c, 8),
            Err(CorpusError::SequenceTooLong {
                corpus_len: 8,
                seq_len: 8
            })
        ));
        assert!(batch_at(&c, 8, 0).is_err());
        // exactly one full window is legal
        assert!(CorpusBatcher::new(&c, 7).is_ok());
        // a single-separator corpus is still a corpus
        let tiny = TokenCorpus::from_docs(vec![vec![1, 2]]);
        assert_eq!(batch_at(&tiny, 1, 0).unwrap().tokens(), &[1, 2]);
    }

    #[test]
    fn error_messages_are_actionable() {
        let e = CorpusError::SequenceTooLong {
            corpus_len: 4,
            seq_len: 9,
        };
        let msg = format!("{e}");
        assert!(msg.contains("seq_len 9") && msg.contains("4"), "{msg}");
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The batcher's OOB surface is the window slice
    /// `flat[start..start + seq_len + 1]` under a symbolic call index. Fixed
    /// small dims, symbolic index bounded to several epochs past the wrap —
    /// integer-only, no floats. Proves: no panic for ANY index (the modular
    /// wrap keeps `start` in `[0, num_windows)`), the batch shapes hold, and
    /// the advertised input/target alignment is structurally true.
    #[kani::proof]
    #[kani::unwind(16)]
    fn batcher_index_arithmetic_never_oob() {
        let corpus = TokenCorpus::from_docs_with_sep(vec![vec![5u32, 6], vec![7, 8, 9]], 1);
        // flat = [5, 6, 1, 7, 8, 9]: len 6
        const SEQ_LEN: usize = 3;
        let batcher = CorpusBatcher::new(&corpus, SEQ_LEN).unwrap();
        assert!(batcher.num_windows() == 3);

        let i: usize = kani::any();
        kani::assume(i < 32);

        let start = batcher.window_start(i);
        assert!(start < batcher.num_windows());
        assert!(start + SEQ_LEN + 1 <= corpus.len());

        let b = batcher.batch_at(i);
        assert!(b.input.len() == SEQ_LEN);
        assert!(b.targets.len() == SEQ_LEN);
        for t in 0..SEQ_LEN - 1 {
            assert!(b.targets[t] == b.input[t + 1]);
        }
        let tokens = b.tokens();
        assert!(tokens.len() == SEQ_LEN + 1);
        for t in 0..SEQ_LEN + 1 {
            assert!(tokens[t] == corpus.flat()[start + t]);
        }
    }
}
