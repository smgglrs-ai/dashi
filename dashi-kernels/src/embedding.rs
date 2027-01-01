//! Token embedding lookup, single sequence — forward + scatter-add backward.
//!
//! The backward's accumulation order IS the spec: positions in ascending `t`,
//! then element `e` — multiple positions can share a token, and f32
//! accumulation is not order-independent.

/// `out[t*d+e] = table[ids[t]*d+e]`. Panics on shape mismatch or an id out
/// of vocab range.
pub fn embedding_forward(ids: &[u32], table: &[f32], vocab: usize, d: usize, out: &mut [f32]) {
    assert_eq!(
        table.len(),
        vocab * d,
        "table: {} elements, expected {}x{}",
        table.len(),
        vocab,
        d
    );
    assert_eq!(
        out.len(),
        ids.len() * d,
        "out: {} elements, expected {}x{}",
        out.len(),
        ids.len(),
        d
    );
    for t in 0..ids.len() {
        assert!(
            ids[t] < vocab as u32,
            "id {} out of vocab {}",
            ids[t],
            vocab
        );
        let base = ids[t] as usize * d;
        for e in 0..d {
            out[t * d + e] = table[base + e];
        }
    }
}

/// Zeroes `d_table`, then scatter-adds in ascending position order `t`, then
/// element `e`: `d_table[ids[t]*d+e] += d_out[t*d+e]`. Panics on shape
/// mismatch or an id out of vocab range.
pub fn embedding_backward(ids: &[u32], d_out: &[f32], vocab: usize, d: usize, d_table: &mut [f32]) {
    assert_eq!(
        d_out.len(),
        ids.len() * d,
        "d_out: {} elements, expected {}x{}",
        d_out.len(),
        ids.len(),
        d
    );
    assert_eq!(
        d_table.len(),
        vocab * d,
        "d_table: {} elements, expected {}x{}",
        d_table.len(),
        vocab,
        d
    );
    for v in d_table.iter_mut() {
        *v = 0.0;
    }
    for t in 0..ids.len() {
        assert!(
            ids[t] < vocab as u32,
            "id {} out of vocab {}",
            ids[t],
            vocab
        );
        let base = ids[t] as usize * d;
        for e in 0..d {
            d_table[base + e] += d_out[t * d + e];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_copies_rows() {
        let table: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let ids = [2u32, 0];
        let mut out = vec![0.0f32; 6];
        embedding_forward(&ids, &table, 4, 3, &mut out);
        assert_eq!(out, vec![6.0, 7.0, 8.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn backward_scatters_and_zeroes_untouched_tokens() {
        let ids = [1u32, 0, 1];
        let d_out = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut d_table = vec![f32::NAN; 4];
        embedding_backward(&ids, &d_out, 2, 2, &mut d_table);
        assert_eq!(d_table, vec![3.0, 4.0, 1.0 + 5.0, 2.0 + 6.0]);
    }

    #[test]
    fn backward_accumulates_in_ascending_position_order() {
        // Three positions sharing token 1: ((1e20 + -1e20) + 1.0) = 1.0 in
        // ascending t; any other pairing order gives 0.0. The accumulation
        // order is observable, and this pins it.
        let ids = [1u32, 1, 1];
        let d_out = [1e20f32, -1e20, 1.0];
        let mut d_table = vec![0.0f32; 2];
        embedding_backward(&ids, &d_out, 2, 1, &mut d_table);
        assert_eq!(d_table, vec![0.0, 1.0]);
    }

    #[test]
    fn forward_id_out_of_vocab_panics() {
        let table = vec![0.0f32; 4];
        let mut out = vec![0.0f32; 2];
        let result =
            std::panic::catch_unwind(move || embedding_forward(&[3u32], &table, 2, 2, &mut out));
        assert!(result.is_err());
    }

    #[test]
    fn backward_shapes_must_match() {
        let ids = vec![0u32, 1];
        let d_out = vec![0.0f32; 4];
        let mut d_table = vec![0.0f32; 5];
        let result =
            std::panic::catch_unwind(move || embedding_backward(&ids, &d_out, 2, 2, &mut d_table));
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// Two-sided gate with REPEATED ids (small vocab forces collisions):
        /// f64 central finite differences of J = ⟨out, R⟩ validate the
        /// scatter analytic gradient; the f32 kernel must sit in the f32
        /// band. d_table is pre-poisoned with NaN to prove the zero-fill.
        #[test]
        fn backward_matches_finite_differences(
            t_len in 1usize..=8,
            vocab in 2usize..=6,
            d in 1usize..=3,
            seed in any::<u64>(),
        ) {
            let mut rng = dashi_data::SplitMix64::new(seed);
            let draw = |rng: &mut dashi_data::SplitMix64| (rng.uniform(-2.0, 4.0) as f64) as f32 as f64;
            let ids: Vec<u32> = (0..t_len)
                .map(|_| (rng.next_u64() % vocab as u64) as u32)
                .collect();
            let table: Vec<f64> = (0..vocab * d).map(|_| draw(&mut rng)).collect();
            let r: Vec<f64> = (0..t_len * d).map(|_| draw(&mut rng)).collect();

            let j = |table: &[f64]| -> f64 {
                let mut acc = 0.0f64;
                for t in 0..t_len {
                    for e in 0..d {
                        acc += table[ids[t] as usize * d + e] * r[t * d + e];
                    }
                }
                acc
            };

            let mut analytic = vec![0.0f64; vocab * d];
            for t in 0..t_len {
                for e in 0..d {
                    analytic[ids[t] as usize * d + e] += r[t * d + e];
                }
            }

            let h = 1e-6f64;
            for idx in 0..vocab * d {
                let mut tp = table.clone();
                let mut tm = table.clone();
                tp[idx] += h;
                tm[idx] -= h;
                let fd = (j(&tp) - j(&tm)) / (2.0 * h);
                prop_assert!((fd - analytic[idx]).abs() <= 1e-6 * (1.0 + analytic[idx].abs()));
            }

            let r32: Vec<f32> = r.iter().map(|v| *v as f32).collect();
            let mut d_table = vec![f32::NAN; vocab * d];
            embedding_backward(&ids, &r32, vocab, d, &mut d_table);
            for idx in 0..vocab * d {
                prop_assert!((d_table[idx] as f64 - analytic[idx]).abs() <= 1e-4 * (1.0 + analytic[idx].abs()));
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Kani 0.67 checks NaN generation: a raw kani::any::<f32>() yields NaN/Inf
    // bit patterns, so every float draw is bounded to a finite magnitude
    // (tempura's finite-f32 harness pattern). 1e10 keeps every intermediate
    // here finite (worst products <= ~1e20, far under f32::MAX).
    fn any_bounded_f32() -> f32 {
        let v: f32 = kani::any();
        kani::assume(v.abs() <= 1.0e10);
        v
    }

    #[kani::proof]
    #[kani::unwind(32)]
    fn embedding_backward_bounded_no_panic() {
        const T: usize = 4;
        const VOCAB: usize = 8;
        const D: usize = 3;
        let mut ids = Vec::with_capacity(T);
        for _ in 0..T {
            let id: u32 = kani::any();
            kani::assume((id as usize) < VOCAB);
            ids.push(id);
        }
        let mut d_out = Vec::with_capacity(T * D);
        for _ in 0..T * D {
            d_out.push(any_bounded_f32());
        }
        let mut d_table = vec![0.0f32; VOCAB * D];
        embedding_backward(&ids, &d_out, VOCAB, D, &mut d_table);
    }
}
