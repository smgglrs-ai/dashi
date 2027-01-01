//! The flat parameter vector + manifest.
//!
//! ALL trainable parameters live in one `Vec<f32>`, addressed through an
//! ordered manifest of named entries. The flat layout is the point: training
//! runs through `dp_step(params, grads, combine, opt)` + AdamW directly, with
//! no per-layer reshuffling between the model view and the optimizer view.
//!
//! Initialization is a pure function of `(specs, seed)`: parameters are drawn
//! in manifest order, each in storage order, uniform in `±init_scale` from
//! one `SplitMix64` stream — the same (specs, seed) gives the same bits on
//! every host.

use dashi_data::SplitMix64;

/// How a parameter's `init_scale` is chosen. `FanIn(k)` → `1/√k` (the classic
/// input-width scaling); `Constant(c)` → `c` (the GPT-2 embedding convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    FanIn(usize),
    Constant(f32),
}

/// One named parameter: where it lives in the flat vector and its shape.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamEntry {
    pub name: String,
    pub offset: usize,
    pub len: usize,
    pub shape: Vec<usize>,
}

/// A spec handed to [`ParamStore::from_specs`].
#[derive(Debug, Clone)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub init: Init,
}

impl ParamSpec {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, init: Init) -> Self {
        ParamSpec {
            name: name.into(),
            shape,
            init,
        }
    }
}

/// The flat parameter store: one `Vec<f32>` + the ordered manifest.
///
/// Name lookups are a linear scan over the manifest — manifest order is the
/// spec (it drives both the init draw order and the gradient layout), and a
/// small scan avoids hash-order questions entirely.
#[derive(Debug, Clone)]
pub struct ParamStore {
    data: Vec<f32>,
    manifest: Vec<ParamEntry>,
}

impl ParamStore {
    /// Builds the store from specs, drawing each parameter's init in manifest
    /// order, storage order, uniform in `±init_scale` from one `SplitMix64`
    /// stream seeded with `seed`. Panics on an empty spec list, a duplicate
    /// name, an empty shape, or a zero total size.
    pub fn from_specs(specs: Vec<ParamSpec>, seed: u64) -> Self {
        assert!(!specs.is_empty(), "ParamStore needs at least one parameter");
        let mut names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        assert!(
            names.windows(2).all(|w| w[0] != w[1]),
            "duplicate param names in manifest"
        );
        let mut manifest = Vec::with_capacity(specs.len());
        let mut data = Vec::new();
        let mut rng = SplitMix64::new(seed);
        for spec in &specs {
            assert!(!spec.shape.is_empty(), "param {:?} has no shape", spec.name);
            let len: usize = spec.shape.iter().product();
            assert!(len > 0, "param {:?} has zero elements", spec.name);
            let scale = match spec.init {
                Init::FanIn(fan_in) => {
                    assert!(fan_in >= 1, "param {:?} has fan_in 0", spec.name);
                    1.0f32 / (fan_in as f32).sqrt()
                }
                Init::Constant(c) => c,
            };
            let offset = data.len();
            for _ in 0..len {
                // uniform in [-scale, scale): one fixed draw form
                data.push(rng.uniform(-scale, 2.0 * scale));
            }
            manifest.push(ParamEntry {
                name: spec.name.clone(),
                offset,
                len,
                shape: spec.shape.clone(),
            });
        }
        ParamStore { data, manifest }
    }

    pub fn param_count(&self) -> usize {
        self.data.len()
    }

    pub fn manifest(&self) -> &[ParamEntry] {
        &self.manifest
    }

    pub fn entry(&self, i: usize) -> &ParamEntry {
        &self.manifest[i]
    }

    /// Manifest index of `name`. Panics on an unknown name.
    pub fn index_of(&self, name: &str) -> usize {
        self.manifest
            .iter()
            .position(|e| e.name == name)
            .unwrap_or_else(|| panic!("unknown param {name:?}"))
    }

    /// The flat offset of `name`'s first element. Panics on an unknown name.
    pub fn offset_of(&self, name: &str) -> usize {
        self.entry(self.index_of(name)).offset
    }

    /// The parameter's storage as a row-major slice of its `shape`.
    /// Panics on an unknown name.
    pub fn view(&self, name: &str) -> &[f32] {
        let e = &self.manifest[self.index_of(name)];
        &self.data[e.offset..e.offset + e.len]
    }

    /// Mutable [`ParamStore::view`].
    pub fn view_mut(&mut self, name: &str) -> &mut [f32] {
        let i = self.index_of(name);
        let e = &self.manifest[i];
        &mut self.data[e.offset..e.offset + e.len]
    }

    /// The parameter at manifest index `i` as a slice. Panics on `i` out of
    /// the manifest.
    pub fn view_at(&self, i: usize) -> &[f32] {
        let e = &self.manifest[i];
        &self.data[e.offset..e.offset + e.len]
    }

    /// Mutable [`ParamStore::view_at`].
    pub fn view_mut_at(&mut self, i: usize) -> &mut [f32] {
        let e = &self.manifest[i];
        &mut self.data[e.offset..e.offset + e.len]
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_specs() -> Vec<ParamSpec> {
        vec![
            ParamSpec::new("a", vec![2, 3], Init::FanIn(3)),
            ParamSpec::new("b", vec![4], Init::FanIn(1)),
            ParamSpec::new("c", vec![2, 2], Init::Constant(0.02)),
        ]
    }

    #[test]
    fn manifest_is_contiguous_and_ordered() {
        let store = ParamStore::from_specs(demo_specs(), 7);
        assert_eq!(store.param_count(), 6 + 4 + 4);
        let m = store.manifest();
        assert_eq!(m[0].name, "a");
        assert_eq!(m[0].offset, 0);
        assert_eq!(m[1].offset, m[0].offset + m[0].len);
        assert_eq!(m[2].offset, m[1].offset + m[1].len);
        assert_eq!(m[2].offset + m[2].len, store.param_count());
    }

    #[test]
    fn view_view_mut_roundtrip() {
        let mut store = ParamStore::from_specs(demo_specs(), 7);
        assert_eq!(store.view("a").len(), 6);
        assert_eq!(store.view("b").len(), 4);
        for (i, x) in store.view_mut("b").iter_mut().enumerate() {
            *x = i as f32;
        }
        assert_eq!(store.view("b"), &[0.0, 1.0, 2.0, 3.0]);
        // "b" lives right after "a": mutating through data_mut must be
        // observable through view.
        store.data_mut()[6] = 99.0;
        assert_eq!(store.view("b")[0], 99.0);
        // view_at agrees with view
        assert_eq!(store.view_at(1), store.view("b"));
        let idx = store.index_of("c");
        assert_eq!(store.view_at(idx).len(), 4);
    }

    #[test]
    fn init_deterministic_same_seed_bit_identical() {
        let a = ParamStore::from_specs(demo_specs(), 0xC0FFEE);
        let b = ParamStore::from_specs(demo_specs(), 0xC0FFEE);
        assert_eq!(a.data().len(), b.data().len());
        for (x, y) in a.data().iter().zip(b.data()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        let c = ParamStore::from_specs(demo_specs(), 0xC0FFEF);
        assert!(a
            .data()
            .iter()
            .zip(c.data())
            .any(|(x, y)| x.to_bits() != y.to_bits()));
    }

    #[test]
    fn init_respects_scale_bounds() {
        let store = ParamStore::from_specs(demo_specs(), 1);
        for &x in store.view("a") {
            assert!(x.abs() <= 1.0f32 / 3.0f32.sqrt(), "a draw {x} out of ±1/√3");
        }
        for &x in store.view("b") {
            assert!(x.abs() <= 1.0, "b draw {x} out of ±1");
        }
        for &x in store.view("c") {
            assert!(x.abs() <= 0.02, "c draw {x} out of ±0.02");
        }
    }

    #[test]
    fn init_draw_order_is_manifest_then_storage() {
        // The first element drawn is manifest[0]'s first element; with the
        // same seed, a store whose first spec matches draws the same first
        // value.
        let a = ParamStore::from_specs(demo_specs(), 42);
        let mut first_only = demo_specs();
        first_only.truncate(1);
        let b = ParamStore::from_specs(first_only, 42);
        assert_eq!(a.view("a")[0].to_bits(), b.view("a")[0].to_bits());
    }

    #[test]
    fn unknown_name_panics() {
        let result = std::panic::catch_unwind(|| {
            let store = ParamStore::from_specs(demo_specs(), 1);
            store.view("nope");
        });
        assert!(result.is_err());
    }

    #[test]
    fn duplicate_names_panic() {
        let specs = vec![
            ParamSpec::new("a", vec![2], Init::FanIn(1)),
            ParamSpec::new("a", vec![2], Init::FanIn(1)),
        ];
        let result = std::panic::catch_unwind(move || ParamStore::from_specs(specs, 1));
        assert!(result.is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The OOB surface of ParamStore is manifest slicing: `data[offset..offset+len]`
    /// under a symbolic manifest with symbolic entry/element indices. The
    /// assumes pin exactly the well-formedness invariants from_specs builds
    /// (offset + len <= total, len <= total), so this harness proves the
    /// slicing cannot leave the flat vector for ANY well-formed manifest.
    #[kani::proof]
    #[kani::unwind(10)]
    fn view_at_view_mut_at_never_oob_symbolic_manifest() {
        const TOTAL: usize = 24;
        let e0_off: usize = kani::any();
        let e0_len: usize = kani::any();
        let e1_off: usize = kani::any();
        let e1_len: usize = kani::any();
        let e2_off: usize = kani::any();
        let e2_len: usize = kani::any();
        kani::assume(e0_len <= TOTAL);
        kani::assume(e0_off <= TOTAL - e0_len);
        kani::assume(e1_len <= TOTAL);
        kani::assume(e1_off <= TOTAL - e1_len);
        kani::assume(e2_len <= TOTAL);
        kani::assume(e2_off <= TOTAL - e2_len);
        let manifest = vec![
            ParamEntry {
                name: "a".to_string(),
                offset: e0_off,
                len: e0_len,
                shape: vec![e0_len],
            },
            ParamEntry {
                name: "b".to_string(),
                offset: e1_off,
                len: e1_len,
                shape: vec![e1_len],
            },
            ParamEntry {
                name: "c".to_string(),
                offset: e2_off,
                len: e2_len,
                shape: vec![e2_len],
            },
        ];
        let mut store = ParamStore {
            data: vec![0.0f32; TOTAL],
            manifest,
        };

        let i: usize = kani::any();
        kani::assume(i < 3);
        let j: usize = kani::any();
        kani::assume(j < store.entry(i).len);
        let _ = store.view_at(i)[j];
        store.view_mut_at(i)[j] = 1.0;

        // the flat vector itself stays in bounds
        assert!(store.data().len() == TOTAL);
    }

    /// The name-lookup path: a fixed manifest, a symbolic choice among the
    /// valid names — index_of's scan, view/view_mut slicing and offset_of
    /// must stay in bounds. (Kept to 1-byte names and a struct-literal
    /// manifest: pure integer/scan arithmetic, the documented CBMC-friendly
    /// class — from_specs' sort is a string-machinery detour Kani doesn't
    /// need here.)
    #[kani::proof]
    #[kani::unwind(10)]
    fn view_by_name_never_oob() {
        const NAMES: [&str; 3] = ["a", "b", "c"];
        let manifest = vec![
            ParamEntry {
                name: "a".to_string(),
                offset: 0,
                len: 6,
                shape: vec![2, 3],
            },
            ParamEntry {
                name: "b".to_string(),
                offset: 6,
                len: 4,
                shape: vec![4],
            },
            ParamEntry {
                name: "c".to_string(),
                offset: 10,
                len: 4,
                shape: vec![2, 2],
            },
        ];
        let mut store = ParamStore {
            data: vec![0.0f32; 14],
            manifest,
        };
        let i: usize = kani::any();
        kani::assume(i < 3);
        let name = NAMES[i];
        let idx = store.index_of(name);
        let j: usize = kani::any();
        kani::assume(j < store.entry(idx).len);
        let _ = store.view(name)[j];
        store.view_mut(name)[j] += 1.0;
        let _ = store.offset_of(name);
    }
}
