//! # dashi-data — deterministic data pipeline primitives
//!
//! Every data decision in dashi must be a pure function of recorded
//! parameters (seed, world size, rank). No wall-clock, no hash-map
//! iteration order, no OS entropy: the same corpus + seed + world layout
//! produces the same training sequence, bit-for-bit, on every host.

pub mod corpus;
pub mod fingerprint;

/// SplitMix64 — the deterministic RNG for all of dashi's seeded draws.
/// No `rand` dependency; the generator IS the spec.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.state)
    }

    /// Uniform in `[0, 1)`, 24 mantissa bits.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32 as f32) / 16_777_216.0f32
    }

    /// Uniform in `[lo, lo + span)`.
    pub fn uniform(&mut self, lo: f32, span: f32) -> f32 {
        lo + self.next_f32() * span
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The rank that owns `doc_id` — a pure function of (doc_id, seed, world).
/// Hash-based assignment, so the shard is a PARTITION by construction
/// (exactly one owner per doc) and rank assignment is order-independent.
pub fn doc_rank(doc_id: u64, seed: u64, world: u32) -> u32 {
    assert!(world >= 1, "world must be >= 1");
    (mix(doc_id ^ mix(seed)) % world as u64) as u32
}

/// This rank's docs, in corpus order (the filter never reorders).
pub fn shard_doc_ids(doc_ids: &[u64], seed: u64, world: u32, rank: u32) -> Vec<u64> {
    assert!(rank < world, "rank {} out of world {}", rank, world);
    doc_ids
        .iter()
        .copied()
        .filter(|&d| doc_rank(d, seed, world) == rank)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_partition_the_corpus_for_every_world_layout() {
        let docs: Vec<u64> = (0..1000).collect();
        for world in [1u32, 2, 3, 4] {
            for seed in [0u64, 7, 0xDEAD_BEEF] {
                let mut owned: Vec<Vec<u64>> = Vec::new();
                for rank in 0..world {
                    owned.push(shard_doc_ids(&docs, seed, world, rank));
                }
                let flat_len: usize = owned.iter().map(|v| v.len()).sum();
                assert_eq!(flat_len, docs.len(), "world {world} seed {seed}");
                let mut flat: Vec<u64> = owned.into_iter().flatten().collect();
                flat.sort_unstable();
                assert_eq!(flat, docs, "world {world} seed {seed}");
            }
        }
    }

    #[test]
    fn shards_preserve_corpus_order() {
        // A DESCENDING corpus makes order-preservation observable: the
        // shard must also be strictly descending (a sorted-and-refiltered
        // shard would be ascending).
        let docs: Vec<u64> = (0..200).rev().collect();
        for rank in 0..3u32 {
            let shard = shard_doc_ids(&docs, 12345, 3, rank);
            assert!(!shard.is_empty(), "rank {rank}");
            assert!(
                shard.windows(2).all(|w| w[0] > w[1]),
                "rank {rank}: shard not in corpus order: {:?}",
                &shard[..shard.len().min(8)]
            );
        }
    }

    #[test]
    fn assignment_is_deterministic_and_world_one_owns_everything() {
        assert_eq!(doc_rank(99, 5, 1), 0);
        assert_eq!(doc_rank(99, 5, 4), doc_rank(99, 5, 4));
        assert_eq!(shard_doc_ids(&[1, 2, 3], 9, 1, 0), vec![1, 2, 3]);
    }

    #[test]
    fn splitmix64_known_vector() {
        // Fixed state sequence — pin the generator against accidental change
        // (verified against the reference formulation, seed 0).
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        let mut rng = SplitMix64::new(42);
        let f = rng.next_f32();
        assert!((0.0..1.0).contains(&f));
    }
}
