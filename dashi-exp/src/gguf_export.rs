//! The GGUF exporter — the dashi-trains-tempura-serves bridge (dashi #2
//! rung 2; the TinyMLM arm is dashi #4 rung M2).
//!
//! Two arms:
//!
//! - **TinyModel-ternary** (the validated arm, unchanged): a llama-arch
//!   GGUF v3 that tempura serves through its validated `forward_quantized`
//!   path with ZERO tempura-side changes.
//! - **TinyMLM** (the M2 arm, this round): a `matmulfree`-arch GGUF v3 —
//!   the MLGRU bridge's export contract. The FFN half reuses the
//!   validated llama-SwiGLU ternary mapping VERBATIM (gate/up/down TQ2_0
//!   in the ggml stride geometry, every block scale = f16(the per-tensor
//!   absmean), never re-quantized per block); the mixer half is NEW
//!   tensor surface (4 TQ2_0 projections + 4 gains + 4 biases per layer).
//!   The exported codes ARE the trained forward's codes: the model's
//!   `QuantW::of` (tiny.rs:220) and the exporter both call
//!   `dashi_kernels::ternary::ternarize` — one function, identical by
//!   construction.
//!
//! The M2 contract's three silent-corruption points, addressed by
//! construction and pinned by tests:
//!
//! 1. **The arch key is `matmulfree`, never a llama fallthrough.**
//!    tempura's `Architecture::from_gguf_name` ends in
//!    `_ => Architecture::Llama` (config.rs:387 at fa5a3640) — an
//!    unmapped arch string would SILENTLY build a transformer forward
//!    over recurrent weights. The file carries the distinct key; the
//!    test pins `general.architecture == "matmulfree"` and the absence
//!    of any `llama.*` KV. The M3 loader (tempura #62) must match the
//!    key exactly — and refuse unknown keys.
//! 2. **NO positional machinery.** The llama arm needed
//!    `rope.dimension_count = 0` (the validated trick); the matmulfree
//!    arm has no RoPE at all — the recurrence's state carries position
//!    implicitly. The KV set carries ZERO rope/positional keys, pinned
//!    by test: nothing a loader could inherit a rotation from.
//! 3. **h_{-1} = 0 is EXPLICIT contract, not assumption.**
//!    `matmulfree.mixer.initial_state = "zeros"` — the M3 loader
//!    matches the value exactly and fails closed on anything else.
//!
//! Exports a trained ternary TinyModel as a llama-arch GGUF v3 file that
//! tempura serves through its validated `forward_quantized` path with
//! ZERO tempura-side changes:
//!
//! - arch = `llama` (NOT `bitnet` — tempura's loader forces
//!   `SquaredRelu` for any arch containing "bitnet", and this model is
//!   SwiGLU; llama defaults to SiluGate, the act this model trained
//!   with);
//! - `llama.rope.dimension_count = 0` — TinyModel has NO positional
//!   encoding (the causal mask is the only position signal), and the
//!   llama arch applies RoPE unconditionally otherwise
//!   (`rope_dim.unwrap_or(head_dim)` → full rotation when the key is
//!   absent). Zero rotating dims = the identity. This is the mapping's
//!   single most likely silent-corruption point — the stage-1 oracle
//!   exists to pin it;
//! - the seven ternary projections (q/k/v/o/gate/up/down) export as
//!   TQ2_0 (ggml type 35, tempura's ggml-canonical id): the TRAINED
//!   codes packed in the ggml stride geometry, with EVERY block's fp16
//!   scale set to f16(the per-tensor absmean) — the effective weight
//!   `trit · scale` up to ONE fp16 rounding of the scale. Never
//!   re-quantized per-block: the served model IS the trained model.
//!   The `f32` flavor writes the dequantized `trit · f32(scale)`
//!   weights as plain F32 tensors — the stage-1 arch-parity file
//!   (identical math, no packing seams);
//! - BitNet b1.58's sub-norms export under their llama.cpp names
//!   (`blk.{l}.attn_sub_norm.weight` / `blk.{l}.ffn_sub_norm.weight`) —
//!   tempura maps them onto `self_attn.attn_sub_norm` /
//!   `mlp.ffn_sub_norm` and applies them at exactly the placement this
//!   model trained with (attention output → o_proj; FFN intermediate →
//!   down_proj);
//! - embedding, the block norms, the sub-norms and lm_head stay F32
//!   (the b1.58 paper's split).
//!
//! GGUF v3 wire contract (mirrors tempura's gguf_loader, the reader of
//! record): magic `0x46554747` + version 3, u64 tensor/KV counts, KVs
//! (u64-len strings, u32 type tags per the GgufValue table), tensor
//! infos (name, u32 n_dims, u64 dims in ggml `ne` order — innermost
//! first, u32 ggml type, u64 offset relative to the 32-byte-aligned
//! data start), then the tensor bytes laid out CONTIGUOUSLY — the
//! loader derives each tensor's byte size from ADJACENT offsets, so
//! there is no padding between tensors and the file ends at the last
//! tensor's last byte.
//!
//! The order-faithful note: the ggml row-major element order (ne0
//! fastest) IS dashi's ParamStore row-major [out][in] order — the
//! weight bytes and the TQ2_0 block linearization copy position for
//! position, no transposes anywhere.
//!
//! ## The TinyMLM arm's tensor inventory (the M3 loader's contract)
//!
//! Per layer 20 tensors (mixer_norm + 4·(proj, gain, bias) + ffn_norm +
//! 3·(proj, gain)); whole model `1 + 20·L + 2`, staged in this FIXED
//! order for reproducible bytes (the loader is name-keyed):
//!
//! | dashi param (shape) | GGUF tensor | type |
//! |---|---|---|
//! | tok_emb [vocab,d] | `token_embd.weight` | F32 |
//! | l{l}.attn_norm [d] | `blk.{l}.mixer_norm.weight` | F32 |
//! | l{l}.mixer.w_{f,c,g,o} [d,d] | `blk.{l}.mlgru_{f,c,g,o}.weight` | TQ2_0 |
//! | l{l}.mixer.gain_{f,c,g,o} [d] | `blk.{l}.mlgru_{f,c,g,o}_sub_norm.weight` | F32 |
//! | l{l}.mixer.b_{f,c,g,o} [d] | `blk.{l}.mlgru_{f,c,g,o}.bias` | F32 |
//! | l{l}.ffn_norm [d] | `blk.{l}.ffn_norm.weight` | F32 |
//! | l{l}.ffn.w_gate [f,d] | `blk.{l}.ffn_gate.weight` | TQ2_0 |
//! | l{l}.ffn.gain_gate [d] | `blk.{l}.ffn_gate_sub_norm.weight` | F32 |
//! | l{l}.ffn.w_up [f,d] | `blk.{l}.ffn_up.weight` | TQ2_0 |
//! | l{l}.ffn.gain_up [d] | `blk.{l}.ffn_up_sub_norm.weight` | F32 |
//! | l{l}.ffn.w_down [d,f] | `blk.{l}.ffn_down.weight` | TQ2_0 |
//! | l{l}.ffn.gain_down [f] | `blk.{l}.ffn_down_sub_norm.weight` | F32 |
//! | final_norm [d] | `output_norm.weight` | F32 |
//! | lm_head [vocab,d] | `output.weight` | F32 |
//!
//! Naming decisions (recorded before the code, dashi #4
//! issuecomment-8289961515): every ternary projection `P` carries
//! `P_sub_norm` — BitLinear's internal RMSNorm gain, applied to P's
//! input: the trained placement BY CONSTRUCTION (the validated
//! `ffn_sub_norm` mechanism extended uniformly to all 7 sites, 4 mixer +
//! 3 FFN). `mixer_norm`, NOT `attn_norm` — there is no attention; no
//! llama assumptions leak into the file. The FFN projection names STAY
//! the llama ones so the M3 loader can reuse the SwiGLU branch
//! machinery. The mixer projections' shapes at the anchor (d=128) ride
//! the f32-dequant loader route (the recorded row-multiple grain: both
//! TQ2_0 extents must be ≡ 0 mod 256 for the typed trit-dot/Q8K route).

use std::io::Write;
use std::path::Path;

use dashi_kernels::ternary::ternarize;
use dashi_model::checkpoint::{Checkpoint, LoadedCheckpoint};
use dashi_model::tiny::{TinyConfig, TinyModel};
use dashi_model::tinymlm::{TinyMLM, TinyMLMConfig};

/// GGUF constants (tempura's gguf_loader is the reader of record).
const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: usize = 32;
const GGML_F32: u32 = 0;
const GGML_TQ2_0: u32 = 35;
/// GgufValue type tags (read_metadata_value's table).
const KV_U32: u32 = 4;
const KV_I32: u32 = 5;
const KV_F32: u32 = 6;
const KV_STRING: u32 = 8;
const KV_ARRAY: u32 = 9;

/// Which weights the projection tensors carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFlavor {
    /// Dequantized `trit · f32(scale)` weights as F32 tensors — the
    /// stage-1 arch-parity file (identical math to training, no
    /// packing seams; isolates the architecture mapping).
    F32,
    /// The trained codes packed as TQ2_0, every block scale =
    /// f16(the per-tensor absmean) — the stage-2 file (adds exactly the
    /// two recorded seams: fp16 scale rounding, serving-side
    /// activation quantization).
    Tq2_0,
}

impl ExportFlavor {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "f32" => Ok(ExportFlavor::F32),
            "tq2_0" => Ok(ExportFlavor::Tq2_0),
            _ => Err(format!("unknown flavor {s:?} (expected f32|tq2_0)")),
        }
    }
}

/// f32 → f16 bits, round-to-nearest-even (IEEE 754 binary16). The
/// standard bit algorithm: subnormals renormalize against the f16
/// exponent bias; ties round to even mantissas; overflow saturates to
/// infinity. tempura's `f16_to_f32` is the exact inverse on every
/// value this produces (round-trip is identity for f16→f32→f16).
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;

    if exp == 0xff {
        // Inf / NaN: f16 carries the class through
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16 & 0x3ff) | 0x0200;
    }
    // unbiased exponent → f16 biased
    let e = exp - 127 + 15;
    if e >= 0x1f {
        // overflow → ±inf (RNE saturates)
        return sign | 0x7c00;
    }
    if e <= 0 {
        // subnormal (or zero): value = keep · 2^(exp-150) with the
        // implicit one (keep = 2^23 + mant); the f16 subnormal grid is
        // sub · 2^-24, so sub = keep · 2^(exp-126) — shift right with
        // RNE. Values below half the smallest subnormal (exp < 102,
        // i.e. e < -10) round to ±0.
        if e < -10 {
            return sign;
        }
        debug_assert!((102..=112).contains(&exp));
        let shift = (126 - exp) as u32;
        let keep = mant | 0x80_0000;
        let half = 1u32 << (shift - 1);
        let mut sub = keep >> shift;
        let rem = keep & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (sub & 1) == 1) {
            sub += 1;
        }
        if sub == 0x400 {
            // rounded up into the smallest NORMAL f16 (2^-14)
            return sign | 0x0400;
        }
        return sign | sub as u16;
    }
    // normal: RNE on the 13 dropped mantissa bits
    let mut m = mant;
    let mut e16 = e as u16;
    let round_bits = m & 0x1fff;
    m >>= 13;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e16 += 1;
            if e16 >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | (e16 << 10) | m as u16
}

/// Pack ternary codes into TQ2_0 blocks (the ggml stride geometry,
/// tempura dequantize_row_tq2_0's exact inverse):
///
/// ```text
/// block b (256 elements): qs[64] then d (f16 scale) — 66 bytes
/// element e: b = e/256, r = e%256, g = r/128, l = (r%128)/32, m = r%32
/// qs[b*66 + g*32 + m] |= (code + 1) << (2*l)      {-1,0,1} → {0,1,2}
/// d[b] = f16 scale bits
/// ```
pub fn pack_tq2_0(codes: &[i8], scale: f32, out: &mut Vec<u8>) {
    assert_eq!(
        codes.len() % 256,
        0,
        "TQ2_0 needs 256-element blocks, got {}",
        codes.len()
    );
    let n_blocks = codes.len() / 256;
    out.reserve(n_blocks * 66);
    for b in 0..n_blocks {
        let qs_start = out.len();
        for _ in 0..64 {
            out.push(0);
        }
        for r in 0..256 {
            let code = codes[b * 256 + r];
            debug_assert!(code == -1 || code == 0 || code == 1);
            let (g, l, m) = (r / 128, (r % 128) / 32, r % 32);
            out[qs_start + g * 32 + m] |= ((code + 1) as u8) << (2 * l);
        }
        out.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
    }
}

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    put_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}

fn put_f32(b: &mut Vec<u8>, v: f32) {
    b.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// One tensor staged for writing.
struct StagedTensor {
    name: String,
    /// ggml `ne` dims, innermost first (for a row-major [out][in]
    /// weight: `[in, out]`).
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

/// The export's full tensor map, built from the ternary TinyModel.
/// Returns the staged tensors in a FIXED order (embed, per layer
/// attn_norm/q/k/v/sub_norm/o/ffn_norm/gate/up/sub_norm/down, final
/// norm, lm_head) — the loader is name-keyed, the order is for
/// reproducible bytes.
fn stage_tensors(model: &TinyModel, flavor: ExportFlavor) -> Result<Vec<StagedTensor>, String> {
    let config = model.config();
    let d = config.d_model;
    let f = config.d_ff;
    let vocab = config.vocab;
    let params = &model.params;

    let mut out: Vec<StagedTensor> = Vec::new();
    // F32 tensor: dims ne=[inner, outer], row-major data
    fn f32_tensor(out: &mut Vec<StagedTensor>, name: String, dims: Vec<u64>, weights: &[f32]) {
        let mut data = Vec::with_capacity(weights.len() * 4);
        for &w in weights {
            data.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        out.push(StagedTensor {
            name,
            dims,
            ggml_type: GGML_F32,
            data,
        });
    }
    // A ternary projection: latent → codes + absmean scale, then the
    // flavor's payload. dims ne=[k, n] for dashi's row-major [n][k].
    fn ternary(
        out: &mut Vec<StagedTensor>,
        name: String,
        n: usize,
        k: usize,
        latent: &[f32],
        flavor: ExportFlavor,
    ) -> Result<(), String> {
        if latent.len() != n * k {
            return Err(format!(
                "{name}: {} elements, expected {n}x{k}",
                latent.len()
            ));
        }
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; n * k];
        ternarize(latent, &mut scale, &mut codes);
        match flavor {
            ExportFlavor::F32 => {
                let dequant: Vec<f32> = codes.iter().map(|&c| c as f32 * scale).collect();
                let mut data = Vec::with_capacity(dequant.len() * 4);
                for &w in &dequant {
                    data.extend_from_slice(&w.to_bits().to_le_bytes());
                }
                out.push(StagedTensor {
                    name,
                    dims: vec![k as u64, n as u64],
                    ggml_type: GGML_F32,
                    data,
                });
            }
            ExportFlavor::Tq2_0 => {
                // The ggml-canonical row-multiple grain (found at serve
                // time, dashi #2 rung 3): the TYPED consume path quantizes
                // activations per row and indexes weight blocks per row, so
                // BOTH extents must be ≡ 0 mod 256 — total-elements divis
                // ibility (pack_tq2_0's assert) is necessary but NOT
                // sufficient. A violation still exports: the file is
                // well-formed and rides tempura's f32-dequant loader route
                // (llama.cpp refuses it outright) — but the trit-dot/Q8K
                // route is closed, so say so loudly, not silently.
                if n % 256 != 0 || k % 256 != 0 {
                    eprintln!(
                        "export: {name} is [{n}x{k}] — TQ2_0 rows must be ≡ 0 mod 256 for the \
                         typed serving route (trit-dot + Q8K activations); this file will serve \
                         only through the f32-dequant loader route"
                    );
                }
                let mut data = Vec::new();
                pack_tq2_0(&codes, scale, &mut data);
                out.push(StagedTensor {
                    name,
                    dims: vec![k as u64, n as u64],
                    ggml_type: GGML_TQ2_0,
                    data,
                });
            }
        }
        Ok(())
    }

    f32_tensor(
        &mut out,
        "token_embd.weight".into(),
        vec![d as u64, vocab as u64],
        params.view("tok_emb"),
    );
    for l in 0..config.n_layers {
        let p = format!("blk.{l}");
        f32_tensor(
            &mut out,
            format!("{p}.attn_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.attn_norm")),
        );
        ternary(
            &mut out,
            format!("{p}.attn_q.weight"),
            d,
            d,
            params.view(&format!("l{l}.wq")),
            flavor,
        )?;
        ternary(
            &mut out,
            format!("{p}.attn_k.weight"),
            d,
            d,
            params.view(&format!("l{l}.wk")),
            flavor,
        )?;
        ternary(
            &mut out,
            format!("{p}.attn_v.weight"),
            d,
            d,
            params.view(&format!("l{l}.wv")),
            flavor,
        )?;
        f32_tensor(
            &mut out,
            format!("{p}.attn_sub_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.attn_sub_norm")),
        );
        ternary(
            &mut out,
            format!("{p}.attn_output.weight"),
            d,
            d,
            params.view(&format!("l{l}.wo")),
            flavor,
        )?;
        f32_tensor(
            &mut out,
            format!("{p}.ffn_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.ffn_norm")),
        );
        ternary(
            &mut out,
            format!("{p}.ffn_gate.weight"),
            f,
            d,
            params.view(&format!("l{l}.w_gate")),
            flavor,
        )?;
        ternary(
            &mut out,
            format!("{p}.ffn_up.weight"),
            f,
            d,
            params.view(&format!("l{l}.w_up")),
            flavor,
        )?;
        f32_tensor(
            &mut out,
            format!("{p}.ffn_sub_norm.weight"),
            vec![f as u64],
            params.view(&format!("l{l}.ffn_sub_norm")),
        );
        ternary(
            &mut out,
            format!("{p}.ffn_down.weight"),
            d,
            f,
            params.view(&format!("l{l}.w_down")),
            flavor,
        )?;
    }
    f32_tensor(
        &mut out,
        "output_norm.weight".into(),
        vec![d as u64],
        params.view("final_norm"),
    );
    f32_tensor(
        &mut out,
        "output.weight".into(),
        vec![d as u64, vocab as u64],
        params.view("lm_head"),
    );
    Ok(out)
}

/// Build the GGUF metadata KV pairs for a ternary TinyModel config.
fn metadata_kvs(config: &TinyConfig) -> Vec<(String, KvVal)> {
    let vocab = config.vocab;
    // dashi's token semantics: ids 0..p-1 carry the operand/answer
    // tokens, id p is '='. The tokenizer is inert for id-driven
    // probing but a real one makes the file llama.cpp-friendly.
    let mut tokens: Vec<KvVal> = Vec::with_capacity(vocab);
    let mut scores: Vec<KvVal> = Vec::with_capacity(vocab);
    let mut types: Vec<KvVal> = Vec::with_capacity(vocab);
    for i in 0..config.vocab {
        let s = if i == config.vocab - 1 {
            "=".to_string()
        } else {
            i.to_string()
        };
        tokens.push(KvVal::String(s));
        scores.push(KvVal::F32(0.0));
        types.push(KvVal::I32(1));
    }
    vec![
        ("general.architecture".into(), KvVal::String("llama".into())),
        (
            "general.name".into(),
            KvVal::String("dashi-grok-tern".into()),
        ),
        (
            "llama.embedding_length".into(),
            KvVal::U32(config.d_model as u32),
        ),
        (
            "llama.feed_forward_length".into(),
            KvVal::U32(config.d_ff as u32),
        ),
        (
            "llama.attention.head_count".into(),
            KvVal::U32(config.n_heads as u32),
        ),
        (
            "llama.attention.head_count_kv".into(),
            KvVal::U32(config.n_heads as u32),
        ),
        (
            "llama.attention.key_length".into(),
            KvVal::U32((config.d_model / config.n_heads) as u32),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            KvVal::F32(1e-6),
        ),
        (
            "llama.block_count".into(),
            KvVal::U32(config.n_layers as u32),
        ),
        ("llama.vocab_size".into(), KvVal::U32(vocab as u32)),
        (
            "llama.context_length".into(),
            KvVal::U32(config.max_seq as u32),
        ),
        ("llama.rope.freq_base".into(), KvVal::F32(10000.0)),
        // THE load-bearing trick: TinyModel has no positional
        // encoding; zero rotating dims make the llama-arch RoPE the
        // identity (tempura reads the key explicitly; absent → full
        // head_dim rotation, which would corrupt the mapping).
        ("llama.rope.dimension_count".into(), KvVal::U32(0)),
        ("tokenizer.ggml.model".into(), KvVal::String("llama".into())),
        (
            "tokenizer.ggml.tokens".into(),
            KvVal::Array(KV_STRING, tokens),
        ),
        ("tokenizer.ggml.scores".into(), KvVal::Array(KV_F32, scores)),
        ("tokenizer.ggml.types".into(), KvVal::Array(KV_I32, types)),
    ]
}

enum KvVal {
    U32(u32),
    I32(i32),
    F32(f32),
    String(String),
    Array(u32, Vec<KvVal>),
}

fn put_kv(b: &mut Vec<u8>, key: &str, val: &KvVal) {
    let type_tag = match val {
        KvVal::U32(_) => KV_U32,
        KvVal::I32(_) => KV_I32,
        KvVal::F32(_) => KV_F32,
        KvVal::String(_) => KV_STRING,
        KvVal::Array(_, _) => KV_ARRAY,
    };
    put_str(b, key);
    put_u32(b, type_tag);
    match val {
        KvVal::U32(v) => put_u32(b, *v),
        KvVal::I32(v) => b.extend_from_slice(&v.to_le_bytes()),
        KvVal::F32(v) => put_f32(b, *v),
        KvVal::String(s) => put_str(b, s),
        KvVal::Array(elem, vals) => {
            put_u32(b, *elem);
            put_u64(b, vals.len() as u64);
            for v in vals {
                put_kv_value_only(b, v);
            }
        }
    }
}

fn put_kv_value_only(b: &mut Vec<u8>, val: &KvVal) {
    match val {
        KvVal::U32(v) => put_u32(b, *v),
        KvVal::I32(v) => b.extend_from_slice(&v.to_le_bytes()),
        KvVal::F32(v) => put_f32(b, *v),
        KvVal::String(s) => put_str(b, s),
        KvVal::Array(..) => unreachable!("nested arrays are not in the contract"),
    }
}

/// Serialize the staged tensors + KV pairs as a GGUF v3 file (the
/// writer both arms share; the byte layout is the loader contract —
/// see the module docs).
fn write_gguf_file(
    tensors: &[StagedTensor],
    kvs: &[(String, KvVal)],
    path: &Path,
) -> Result<(), String> {
    let mut head = Vec::new();
    put_u32(&mut head, GGUF_MAGIC);
    put_u32(&mut head, GGUF_VERSION);
    put_u64(&mut head, tensors.len() as u64);
    put_u64(&mut head, kvs.len() as u64);
    for (k, v) in kvs {
        put_kv(&mut head, k, v);
    }
    // tensor infos: offsets are RELATIVE to the 32-byte-aligned data
    // start, tensors laid out CONTIGUOUSLY (the loader derives byte
    // sizes from adjacent offsets — any padding would corrupt sizes)
    let mut info = Vec::new();
    let mut rel = 0u64;
    for t in tensors {
        put_str(&mut info, &t.name);
        put_u32(&mut info, t.dims.len() as u32);
        for &dim in &t.dims {
            put_u64(&mut info, dim);
        }
        put_u32(&mut info, t.ggml_type);
        put_u64(&mut info, rel);
        rel += t.data.len() as u64;
    }
    let data_start = (head.len() + info.len()).div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
    let mut file = Vec::with_capacity(data_start + rel as usize);
    file.extend_from_slice(&head);
    file.extend_from_slice(&info);
    file.resize(data_start, 0);
    for t in tensors {
        file.extend_from_slice(&t.data);
    }
    assert_eq!(
        file.len(),
        data_start + rel as usize,
        "trailing bytes would corrupt the last tensor's size"
    );

    let mut f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    f.write_all(&file).map_err(|e| e.to_string())?;
    Ok(())
}

/// Export the model to `path` as a llama-arch GGUF v3. Fails closed on
/// any non-ternary config (the export IS the ternary weight path — an
/// f32 model has no codes to pack) and on IO errors.
pub fn export_gguf(model: &TinyModel, flavor: ExportFlavor, path: &Path) -> Result<(), String> {
    let config = model.config();
    if !config.ternary {
        return Err(
            "the GGUF export is the ternary weight path's bridge — this TinyConfig has ternary=false \
             (the f32 model's serving story is a different rung)"
                .into(),
        );
    }
    let tensors = stage_tensors(model, flavor)?;
    let kvs = metadata_kvs(config);

    write_gguf_file(&tensors, &kvs, path)
}

/// Load a ternary TinyModel from a DSHK checkpoint (v1/v2/v3; the
/// config's ternary flag governs — v1/v2 decode to the f32 path and
/// fail the ternary check in [`export_gguf`]).
pub fn load_model_from_checkpoint(path: &Path) -> Result<TinyModel, String> {
    let ck = Checkpoint::load(path).map_err(|e| e.to_string())?;
    let config = match ck {
        LoadedCheckpoint::V2(ref c) => c.config.clone(),
        LoadedCheckpoint::V1(ref c) => c.config.clone(),
    };
    let params = match ck {
        LoadedCheckpoint::V2(c) => c.params,
        LoadedCheckpoint::V1(c) => c.params,
    };
    Ok(TinyModel::from_params(config, params))
}

// ---------------------------------------------------------------------------
// The TinyMLM arm (dashi #4 rung M2) — the `matmulfree` GGUF contract.
// ---------------------------------------------------------------------------

/// The MLGRU arch key — tempura #62's name, the exporter/loader
/// agreement. NEVER "llama": tempura's `from_gguf_name` falls through
/// unknown arch strings to `Architecture::Llama` (the silent-corruption
/// point 1); the distinct key + the M3 explicit arm close it.
pub const MLM_ARCH_KEY: &str = "matmulfree";

/// Stage the TinyMLM's full tensor map in the FIXED documented order
/// (the module-doc inventory). The FFN half reuses the validated
/// llama-SwiGLU ternary mapping verbatim; the mixer half is the new
/// surface.
fn stage_tensors_mlm(model: &TinyMLM, flavor: ExportFlavor) -> Result<Vec<StagedTensor>, String> {
    let config = model.config();
    let d = config.d_model;
    let f = config.d_ff;
    let vocab = config.vocab;
    let params = &model.params;

    let mut out: Vec<StagedTensor> = Vec::new();
    // F32 tensor: dims ne=[inner, outer], row-major data (the shared
    // helper grammar — the tinymlm arm has no biases on the FFN side
    // and no sub-norm on the outer norms, so both helpers are local)
    fn f32_tensor(out: &mut Vec<StagedTensor>, name: String, dims: Vec<u64>, weights: &[f32]) {
        let mut data = Vec::with_capacity(weights.len() * 4);
        for &w in weights {
            data.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        out.push(StagedTensor {
            name,
            dims,
            ggml_type: GGML_F32,
            data,
        });
    }
    // A BitLinear projection: latent → codes + absmean scale (the SAME
    // `ternarize` the forward's QuantW::of calls), then the flavor's
    // payload. dims ne=[k, n] for dashi's row-major [n][k].
    fn ternary(
        out: &mut Vec<StagedTensor>,
        name: String,
        n: usize,
        k: usize,
        latent: &[f32],
        flavor: ExportFlavor,
    ) -> Result<(), String> {
        if latent.len() != n * k {
            return Err(format!(
                "{name}: {} elements, expected {n}x{k}",
                latent.len()
            ));
        }
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; n * k];
        ternarize(latent, &mut scale, &mut codes);
        match flavor {
            ExportFlavor::F32 => {
                let dequant: Vec<f32> = codes.iter().map(|&c| c as f32 * scale).collect();
                f32_tensor(out, name, vec![k as u64, n as u64], &dequant);
            }
            ExportFlavor::Tq2_0 => {
                // The recorded row-multiple grain (dashi #2 rung 3): the
                // typed consume path needs BOTH extents ≡ 0 mod 256. The
                // anchor shape (d=128) violates k — the file still
                // exports and rides the f32-dequant loader route; say so
                // loudly, never silently.
                if n % 256 != 0 || k % 256 != 0 {
                    eprintln!(
                        "export: {name} is [{n}x{k}] — TQ2_0 rows must be ≡ 0 mod 256 for the \
                         typed serving route (trit-dot + Q8K activations); this file will serve \
                         only through the f32-dequant loader route"
                    );
                }
                let mut data = Vec::new();
                pack_tq2_0(&codes, scale, &mut data);
                out.push(StagedTensor {
                    name,
                    dims: vec![k as u64, n as u64],
                    ggml_type: GGML_TQ2_0,
                    data,
                });
            }
        }
        Ok(())
    }

    f32_tensor(
        &mut out,
        "token_embd.weight".into(),
        vec![d as u64, vocab as u64],
        params.view("tok_emb"),
    );
    for l in 0..config.n_layers {
        let p = format!("blk.{l}");
        // the mixer half: outer norm + 4 BitLinears (weight, gain, bias)
        f32_tensor(
            &mut out,
            format!("{p}.mixer_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.attn_norm")),
        );
        for g in ["f", "c", "g", "o"] {
            ternary(
                &mut out,
                format!("{p}.mlgru_{g}.weight"),
                d,
                d,
                params.view(&format!("l{l}.mixer.w_{g}")),
                flavor,
            )?;
            f32_tensor(
                &mut out,
                format!("{p}.mlgru_{g}_sub_norm.weight"),
                vec![d as u64],
                params.view(&format!("l{l}.mixer.gain_{g}")),
            );
            f32_tensor(
                &mut out,
                format!("{p}.mlgru_{g}.bias"),
                vec![d as u64],
                params.view(&format!("l{l}.mixer.b_{g}")),
            );
        }
        // the FFN half: the validated llama-SwiGLU ternary mapping —
        // llama names, [out,in] geometry, gains as the sub-norm
        // mechanism at the trained (BitLinear-internal) placement
        f32_tensor(
            &mut out,
            format!("{p}.ffn_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.ffn_norm")),
        );
        ternary(
            &mut out,
            format!("{p}.ffn_gate.weight"),
            f,
            d,
            params.view(&format!("l{l}.ffn.w_gate")),
            flavor,
        )?;
        f32_tensor(
            &mut out,
            format!("{p}.ffn_gate_sub_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.ffn.gain_gate")),
        );
        ternary(
            &mut out,
            format!("{p}.ffn_up.weight"),
            f,
            d,
            params.view(&format!("l{l}.ffn.w_up")),
            flavor,
        )?;
        f32_tensor(
            &mut out,
            format!("{p}.ffn_up_sub_norm.weight"),
            vec![d as u64],
            params.view(&format!("l{l}.ffn.gain_up")),
        );
        ternary(
            &mut out,
            format!("{p}.ffn_down.weight"),
            d,
            f,
            params.view(&format!("l{l}.ffn.w_down")),
            flavor,
        )?;
        f32_tensor(
            &mut out,
            format!("{p}.ffn_down_sub_norm.weight"),
            vec![f as u64],
            params.view(&format!("l{l}.ffn.gain_down")),
        );
    }
    f32_tensor(
        &mut out,
        "output_norm.weight".into(),
        vec![d as u64],
        params.view("final_norm"),
    );
    f32_tensor(
        &mut out,
        "output.weight".into(),
        vec![d as u64, vocab as u64],
        params.view("lm_head"),
    );
    Ok(out)
}

/// The matmulfree KV set: dims, the shared RMSNorm epsilon, the
/// EXPLICIT initial-state convention (corruption point 3), the
/// synthetic tokenizer block — and, by absence, NO positional
/// machinery (corruption point 2: nothing a loader could inherit a
/// rotation from; pinned by test).
fn metadata_kvs_mlm(config: &TinyMLMConfig) -> Vec<(String, KvVal)> {
    let vocab = config.vocab;
    let mut tokens: Vec<KvVal> = Vec::with_capacity(vocab);
    let mut scores: Vec<KvVal> = Vec::with_capacity(vocab);
    let mut types: Vec<KvVal> = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let s = if i == vocab - 1 {
            "=".to_string()
        } else {
            i.to_string()
        };
        tokens.push(KvVal::String(s));
        scores.push(KvVal::F32(0.0));
        types.push(KvVal::I32(1));
    }
    vec![
        (
            "general.architecture".into(),
            KvVal::String(MLM_ARCH_KEY.into()),
        ),
        ("general.name".into(), KvVal::String("dashi-tinymlm".into())),
        (
            "matmulfree.embedding_length".into(),
            KvVal::U32(config.d_model as u32),
        ),
        (
            "matmulfree.feed_forward_length".into(),
            KvVal::U32(config.d_ff as u32),
        ),
        (
            "matmulfree.block_count".into(),
            KvVal::U32(config.n_layers as u32),
        ),
        ("matmulfree.vocab_size".into(), KvVal::U32(vocab as u32)),
        (
            "matmulfree.context_length".into(),
            KvVal::U32(config.max_seq as u32),
        ),
        // governs EVERY RMSNorm: the block norms AND the 7 BitLinear
        // gains (one EPS, tinymlm.rs:167)
        ("matmulfree.layer_norm_rms_epsilon".into(), KvVal::F32(1e-6)),
        // corruption point 3: h_{-1} = 0 as machine-checkable contract.
        // The M3 loader matches "zeros" exactly and FAILS CLOSED on any
        // other value — the convention is never an assumption.
        (
            "matmulfree.mixer.initial_state".into(),
            KvVal::String("zeros".into()),
        ),
        ("tokenizer.ggml.model".into(), KvVal::String("llama".into())),
        (
            "tokenizer.ggml.tokens".into(),
            KvVal::Array(KV_STRING, tokens),
        ),
        ("tokenizer.ggml.scores".into(), KvVal::Array(KV_F32, scores)),
        ("tokenizer.ggml.types".into(), KvVal::Array(KV_I32, types)),
    ]
}

/// Export a TinyMLM to `path` as a `matmulfree`-arch GGUF v3 (dashi #4
/// rung M2). Fails closed on IO errors and any shape/view mismatch.
pub fn export_gguf_mlm(model: &TinyMLM, flavor: ExportFlavor, path: &Path) -> Result<(), String> {
    let tensors = stage_tensors_mlm(model, flavor)?;
    let kvs = metadata_kvs_mlm(model.config());
    write_gguf_file(&tensors, &kvs, path)
}

/// Load a TinyMLM from a DSHK checkpoint. The v3 header encodes the
/// SHARED shape only (tiny_config's 8 slots — the model kind lives in
/// the run manifest, the BOM discipline), so the TinyMLMConfig rebuilds
/// from the overlapping fields (vocab, d_model, n_layers, d_ff,
/// max_seq, seed); `n_heads`/`ternary` are Tiny-model fields, unused
/// here. Fails closed on a param-count mismatch — the shape is the
/// contract, never silently scrambled.
pub fn load_mlm_from_checkpoint(path: &Path) -> Result<TinyMLM, String> {
    let ck = Checkpoint::load(path).map_err(|e| e.to_string())?;
    let (tiny_config, params) = match ck {
        LoadedCheckpoint::V2(c) => (c.config, c.params),
        LoadedCheckpoint::V1(c) => (c.config, c.params),
    };
    let config = TinyMLMConfig {
        vocab: tiny_config.vocab,
        d_model: tiny_config.d_model,
        n_layers: tiny_config.n_layers,
        d_ff: tiny_config.d_ff,
        max_seq: tiny_config.max_seq,
        seed: tiny_config.seed,
    };
    let model = TinyMLM::new(config.clone());
    if model.params.param_count() != params.len() {
        return Err(format!(
            "{} carries {} parameters, a tinymlm at d={} f={} L={} vocab={} wants {} — pass \
             --model tiny (the header does not record the model kind; the manifest does)",
            path.display(),
            params.len(),
            config.d_model,
            config.d_ff,
            config.n_layers,
            config.vocab,
            model.params.param_count()
        ));
    }
    Ok(TinyMLM::from_params(config, params))
}

/// The round-trip gate (fail closed): re-read the exported file with the
/// minimal reader and verify EVERY tensor against the model —
///
/// - the F32 tensors bit-equal the checkpoint's parameter slices;
/// - the TQ2_0 tensors unpack (the stride geometry) to EXACTLY the
///   codes `ternarize` produces from the latents (the trained forward's
///   codes — QuantW::of and this both call it), every block's f16
///   scale == f16(the per-tensor absmean);
/// - the F32 flavor's dequantized projections == `trit · f32(scale)`.
///
/// This is the M2 form of the loader round-trip gate (the tempura
/// read-back is M3's bridge oracle); `--verify` on the CLI is the
/// receipts mechanism.
pub fn verify_mlm_round_trip(
    model: &TinyMLM,
    flavor: ExportFlavor,
    path: &Path,
) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let parsed = parse_gguf(&data)?;
    let config = model.config();
    let params = &model.params;

    // the corruption-point pins, re-checked on the artifact (not only
    // in the tests): the arch key, the initial state, no rope KVs
    let arch = parsed
        .kv_string("general.architecture")
        .ok_or("general.architecture missing")?;
    if arch != MLM_ARCH_KEY {
        return Err(format!("arch key is {arch:?}, want {MLM_ARCH_KEY:?}"));
    }
    let init = parsed
        .kv_string("matmulfree.mixer.initial_state")
        .ok_or("matmulfree.mixer.initial_state missing")?;
    if init != "zeros" {
        return Err(format!("initial_state is {init:?}, want \"zeros\""));
    }
    if parsed
        .kvs
        .iter()
        .any(|(k, _)| k.contains("rope") || k.contains("position") || k.starts_with("llama."))
    {
        return Err("positional/llama KVs present in a matmulfree file".into());
    }

    // index the tensor data by name (the loader is name-keyed)
    let find = |name: &str| -> Result<(Vec<u64>, u32, &[u8]), String> {
        let (_, dims, ty, span) = parsed
            .tensor(name)
            .ok_or_else(|| format!("tensor {name:?} missing"))?;
        Ok((dims.to_vec(), *ty, &data[span.0..span.1]))
    };
    let check_f32 = |name: &str, want: &[f32]| -> Result<(), String> {
        let (dims, ty, bytes) = find(name)?;
        if ty != GGML_F32 {
            return Err(format!("{name}: type {ty}, want F32"));
        }
        if dims.iter().product::<u64>() != want.len() as u64 {
            return Err(format!(
                "{name}: {} elems, want {}",
                dims.iter().product::<u64>(),
                want.len()
            ));
        }
        for (i, &w) in want.iter().enumerate() {
            let got = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            if got.to_bits() != w.to_bits() {
                return Err(format!("{name}[{i}]: {got:e} != {w:e} (bits)"));
            }
        }
        Ok(())
    };
    let check_ternary = |name: &str, latent: &[f32]| -> Result<(), String> {
        let (dims, ty, bytes) = find(name)?;
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; latent.len()];
        ternarize(latent, &mut scale, &mut codes);
        match flavor {
            ExportFlavor::Tq2_0 => {
                if ty != GGML_TQ2_0 {
                    return Err(format!("{name}: type {ty}, want TQ2_0"));
                }
                if dims.iter().product::<u64>() != latent.len() as u64 {
                    return Err(format!(
                        "{name}: {} elems, want {}",
                        dims.iter().product::<u64>(),
                        latent.len()
                    ));
                }
                // unpack every element through the stride geometry
                for (e, &want_code) in codes.iter().enumerate() {
                    let b = e / 256;
                    let r = e % 256;
                    let (g, l, m) = (r / 128, (r % 128) / 32, r % 32);
                    let byte = bytes[b * 66 + g * 32 + m];
                    let trit = ((byte >> (2 * l)) & 3) as i32 - 1;
                    if trit as i8 != want_code {
                        return Err(format!("{name}[{e}]: trit {trit}, want {want_code}"));
                    }
                }
                // every block's f16 scale == f16(the absmean)
                let want_d = f32_to_f16_bits(scale);
                for b in 0..latent.len() / 256 {
                    let got = u16::from_le_bytes([bytes[b * 66 + 64], bytes[b * 66 + 65]]);
                    if got != want_d {
                        return Err(format!(
                            "{name} block {b}: scale {got:#06x}, want {want_d:#06x}"
                        ));
                    }
                }
            }
            ExportFlavor::F32 => {
                if ty != GGML_F32 {
                    return Err(format!("{name}: type {ty}, want F32"));
                }
                for (i, &c) in codes.iter().enumerate() {
                    let got = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                    let want = c as f32 * scale;
                    if got.to_bits() != want.to_bits() {
                        return Err(format!("{name}[{i}]: {got:e} != {want:e} (dequant bits)"));
                    }
                }
            }
        }
        Ok(())
    };

    check_f32("token_embd.weight", params.view("tok_emb"))?;
    for l in 0..config.n_layers {
        let p = format!("blk.{l}");
        check_f32(
            &format!("{p}.mixer_norm.weight"),
            params.view(&format!("l{l}.attn_norm")),
        )?;
        for g in ["f", "c", "g", "o"] {
            check_ternary(
                &format!("{p}.mlgru_{g}.weight"),
                params.view(&format!("l{l}.mixer.w_{g}")),
            )?;
            check_f32(
                &format!("{p}.mlgru_{g}_sub_norm.weight"),
                params.view(&format!("l{l}.mixer.gain_{g}")),
            )?;
            check_f32(
                &format!("{p}.mlgru_{g}.bias"),
                params.view(&format!("l{l}.mixer.b_{g}")),
            )?;
        }
        check_f32(
            &format!("{p}.ffn_norm.weight"),
            params.view(&format!("l{l}.ffn_norm")),
        )?;
        check_ternary(
            &format!("{p}.ffn_gate.weight"),
            params.view(&format!("l{l}.ffn.w_gate")),
        )?;
        check_f32(
            &format!("{p}.ffn_gate_sub_norm.weight"),
            params.view(&format!("l{l}.ffn.gain_gate")),
        )?;
        check_ternary(
            &format!("{p}.ffn_up.weight"),
            params.view(&format!("l{l}.ffn.w_up")),
        )?;
        check_f32(
            &format!("{p}.ffn_up_sub_norm.weight"),
            params.view(&format!("l{l}.ffn.gain_up")),
        )?;
        check_ternary(
            &format!("{p}.ffn_down.weight"),
            params.view(&format!("l{l}.ffn.w_down")),
        )?;
        check_f32(
            &format!("{p}.ffn_down_sub_norm.weight"),
            params.view(&format!("l{l}.ffn.gain_down")),
        )?;
    }
    check_f32("output_norm.weight", params.view("final_norm"))?;
    check_f32("output.weight", params.view("lm_head"))?;
    Ok(())
}

/// A parsed GGUF file (the minimal reader — mirrors tempura's parser;
/// test + verification use, never serving).
struct ParsedGguf {
    kvs: Vec<(String, String)>,
    /// (name, dims, ggml type, ABSOLUTE byte range in the file)
    tensors: Vec<TensorInfo>,
}

/// One parsed tensor: (name, dims, ggml type, absolute byte range).
type TensorInfo = (String, Vec<u64>, u32, (usize, usize));

impl ParsedGguf {
    fn kv_string(&self, key: &str) -> Option<String> {
        self.kvs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    }

    fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|(n, _, _, _)| n == name)
    }
}

/// Parse a GGUF v3 file: header, KVs (stringified values), tensor
/// infos + CONTIGUOUS data spans (the loader's adjacent-offset sizing).
fn parse_gguf(data: &[u8]) -> Result<ParsedGguf, String> {
    let mut o = 0usize;
    let u32le = |d: &[u8], o: &mut usize| -> Result<u32, String> {
        let v = u32::from_le_bytes(d.get(*o..*o + 4).ok_or("short u32")?.try_into().unwrap());
        *o += 4;
        Ok(v)
    };
    let u64le = |d: &[u8], o: &mut usize| -> Result<u64, String> {
        let v = u64::from_le_bytes(d.get(*o..*o + 8).ok_or("short u64")?.try_into().unwrap());
        *o += 8;
        Ok(v)
    };
    let string = |d: &[u8], o: &mut usize| -> Result<String, String> {
        let len = u64le(d, o)? as usize;
        let s = String::from_utf8(d.get(*o..*o + len).ok_or("short string")?.to_vec())
            .map_err(|e| e.to_string())?;
        *o += len;
        Ok(s)
    };
    if u32le(data, &mut o)? != GGUF_MAGIC {
        return Err("bad magic".into());
    }
    if u32le(data, &mut o)? != GGUF_VERSION {
        return Err("bad version".into());
    }
    let tensor_count = u64le(data, &mut o)? as usize;
    let kv_count = u64le(data, &mut o)? as usize;
    let mut kvs = Vec::new();
    for _ in 0..kv_count {
        let k = string(data, &mut o)?;
        let t = u32le(data, &mut o)?;
        let v = match t {
            KV_U32 => format!("{}", u32le(data, &mut o)?),
            KV_I32 => format!("{}", u32le(data, &mut o)? as i32),
            KV_F32 => format!("{}", f32::from_bits(u32le(data, &mut o)?)),
            KV_STRING => string(data, &mut o)?,
            KV_ARRAY => {
                let elem = u32le(data, &mut o)?;
                let n = u64le(data, &mut o)? as usize;
                let mut vals = Vec::new();
                for _ in 0..n {
                    vals.push(match elem {
                        KV_STRING => string(data, &mut o)?,
                        KV_F32 => format!("{}", f32::from_bits(u32le(data, &mut o)?)),
                        KV_I32 | KV_U32 => format!("{}", u32le(data, &mut o)? as i32),
                        _ => return Err(format!("array elem type {elem}")),
                    });
                }
                format!("[{}]", vals.join(","))
            }
            _ => return Err(format!("KV type {t}")),
        };
        kvs.push((k, v));
    }
    let mut tensors = Vec::new();
    let mut spans = Vec::new();
    for _ in 0..tensor_count {
        let name = string(data, &mut o)?;
        let n_dims = u32le(data, &mut o)? as usize;
        let mut dims = Vec::new();
        for _ in 0..n_dims {
            dims.push(u64le(data, &mut o)?);
        }
        let ty = u32le(data, &mut o)?;
        let off = u64le(data, &mut o)? as usize;
        let ne: u64 = dims.iter().product();
        let size = match ty {
            GGML_F32 => (ne * 4) as usize,
            GGML_TQ2_0 => (ne / 256 * 66) as usize,
            _ => return Err(format!("tensor {name}: type {ty}")),
        };
        spans.push((off, size));
        tensors.push((name, dims, ty, (off, off + size)));
    }
    let data_start = o.div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
    // the contiguity contract: sizes derive from ADJACENT offsets
    let mut cursor = 0usize;
    for (off, size) in &spans {
        if *off != cursor {
            return Err(format!("tensor offsets not contiguous: {off} != {cursor}"));
        }
        cursor += size;
    }
    if data_start + cursor != data.len() {
        return Err("file does not end at the last tensor's last byte".into());
    }
    // absolute byte ranges (the info offsets are relative to data_start)
    for t in &mut tensors {
        t.3 .0 += data_start;
        t.3 .1 += data_start;
    }
    Ok(ParsedGguf { kvs, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f16 known vectors (RNE): exact representables round-trip, the
    /// halfway case rounds to even, overflow saturates to inf.
    #[test]
    fn f16_conversion_vectors() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff); // f16 max
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00); // → +inf (RNE saturates)
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        // halfway between 2048 (0x6800) and 2050 (0x6801): 2049 → even
        // mantissa → 2048. halfway between 2050 (0x6801, odd) and 2052
        // (0x6802, even): 2051 → 2052.
        assert_eq!(f32_to_f16_bits(2049.0), 0x6800);
        assert_eq!(f32_to_f16_bits(2051.0), 0x6802);
        // subnormals: the grid is sub·2^-24 — 2^-24 IS the smallest
        // subnormal (sub=1, exactly representable); 2^-23 = sub 2;
        // 1.5·2^-23 = 3·2^-24 = sub 3, also exact; 2^-25 is halfway
        // between sub=0 and sub=1 → ties-to-even → 0.
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-23)), 0x0002);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-23) * 1.5), 0x0003);
        // 3·2^-25: halfway between sub=1 and sub=2 → even → 2
        assert_eq!(f32_to_f16_bits(3.0f32 * 2.0f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_f16_bits(1e-5), f32_to_f16_bits(1e-5)); // deterministic
    }

    /// The packer against a hand-computed block: the ggml stride
    /// geometry element↔(byte, bit-pair) map, and the scale payload.
    #[test]
    fn tq2_0_packer_matches_the_stride_geometry() {
        // 256 codes with known placement: code = +1 at r=0, -1 at
        // r=1, 0 elsewhere; then +1 at every element of group g=1,
        // bit-pair l=1 (r in 160..192)
        let mut codes = [0i8; 256];
        codes[0] = 1;
        codes[1] = -1;
        for r in 160..192 {
            codes[r] = 1;
        }
        let mut out = Vec::new();
        pack_tq2_0(&codes, 0.25, &mut out);
        assert_eq!(out.len(), 66);
        // r=0 → g=0,l=0,m=0 → qs[0] bits 0-1 = code+1 = 2
        assert_eq!(out[0] & 0x3, 2);
        // r=1 → g=0,l=0,m=1 → qs[1] bits 0-1 = 0
        assert_eq!(out[1] & 0x3, 0);
        // r=160 → g=1,l=1,m=0 → qs[32] bits 2-3 = 2 (r%128 = 32 → l=1,
        // the bit-pair index — NOT l=0; the geometry's most-read-it-
        // wrong corner, pinned here against the decoder's formula)
        assert_eq!((out[32] >> 2) & 0x3, 2);
        // r=191 → g=1,l=1,m=31 → qs[32+31] bits 2-3 = 2
        assert_eq!((out[63] >> 2) & 0x3, 2);
        // r=32 → g=0,l=1,m=0 → qs[0] bits 2-3: code 0 encodes as 1 (the
        // {-1,0,1} → {0,1,2} mapping — a zero code WRITES, it is not a skip)
        assert_eq!((out[0] >> 2) & 0x3, 1);
        codes[32] = -1;
        let mut out2 = Vec::new();
        pack_tq2_0(&codes, 0.25, &mut out2);
        assert_eq!((out2[0] >> 2) & 0x3, 0); // -1 → code+1 = 0
        codes[64] = 1;
        let mut out3 = Vec::new();
        pack_tq2_0(&codes, 0.25, &mut out3);
        assert_eq!((out3[0] >> 4) & 0x3, 2); // r=64 → l=2
        codes[96] = 1;
        let mut out4 = Vec::new();
        pack_tq2_0(&codes, 0.25, &mut out4);
        assert_eq!((out4[0] >> 6) & 0x3, 2); // r=96 → l=3
                                             // the scale payload: f16(0.25) = 2^-2 → e16=13, m=0 → 0x3400 LE
        assert_eq!(&out[64..66], &[0x00, 0x34]);
        // and the pack↔unpack inverse on random codes (the external
        // anchor is tempura's dequantize_row_tq2_0; this pins the
        // local inverse so regressions surface without the oracle run)
        let mut rng = dashi_data::SplitMix64::new(0x77C0);
        let codes: Vec<i8> = (0..512)
            .map(|_| [(-1i8), 0, 1][(rng.next_u64() % 3) as usize])
            .collect();
        let mut packed = Vec::new();
        pack_tq2_0(&codes, 0.02, &mut packed);
        assert_eq!(packed.len(), 2 * 66);
        for e in 0..512usize {
            let b = e / 256;
            let r = e % 256;
            let (g, l, m) = (r / 128, (r % 128) / 32, r % 32);
            let byte = packed[b * 66 + g * 32 + m];
            let trit = ((byte >> (2 * l)) & 3) as i32 - 1;
            assert_eq!(trit as i8, codes[e], "element {e}");
        }
        // round-trip the scale through the f16 bits
        let d = u16::from_le_bytes([packed[64], packed[65]]);
        assert_eq!(d, f32_to_f16_bits(0.02));
    }

    /// The GGUF byte layout: header, KVs, tensor infos, alignment,
    /// contiguous data — parsed back with a minimal test-only reader
    /// mirroring tempura's parser (the writer's round-trip gate).
    #[test]
    fn gguf_layout_round_trips_through_a_minimal_reader() {
        let config = TinyConfig {
            vocab: 16,
            d_model: 32,
            n_heads: 2,
            n_layers: 2,
            d_ff: 64,
            max_seq: 8,
            seed: 0x0F7,
            ternary: true,
        };
        let model = TinyModel::new(config);
        let dir = if Path::new("/tmp/opencode").is_dir() {
            "/tmp/opencode".to_string()
        } else {
            std::env::temp_dir().to_string_lossy().into_owned()
        };
        let path = PathBuf::from(dir).join(format!("dashi-gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let f32_file = path.join("f32.gguf");
        export_gguf(&model, ExportFlavor::F32, &f32_file).unwrap();
        let tq_file = path.join("tq2.gguf");
        export_gguf(&model, ExportFlavor::Tq2_0, &tq_file).unwrap();

        let parse = |file: &PathBuf| {
            let data = std::fs::read(file).unwrap();
            let mut o = 0usize;
            let u32le = |data: &[u8], o: &mut usize| {
                let v = u32::from_le_bytes(data[*o..*o + 4].try_into().unwrap());
                *o += 4;
                v
            };
            let u64le = |data: &[u8], o: &mut usize| {
                let v = u64::from_le_bytes(data[*o..*o + 8].try_into().unwrap());
                *o += 8;
                v
            };
            let string = |data: &[u8], o: &mut usize| {
                let len = u64le(data, o) as usize;
                let s = String::from_utf8(data[*o..*o + len].to_vec()).unwrap();
                *o += len;
                s
            };
            assert_eq!(u32le(&data, &mut o), GGUF_MAGIC);
            assert_eq!(u32le(&data, &mut o), GGUF_VERSION);
            let tensor_count = u64le(&data, &mut o) as usize;
            let kv_count = u64le(&data, &mut o) as usize;
            let mut kvs = Vec::new();
            for _ in 0..kv_count {
                let k = string(&data, &mut o);
                let t = u32le(&data, &mut o);
                let v = match t {
                    KV_U32 => format!("{}", u32le(&data, &mut o)),
                    KV_I32 => format!("{}", u32le(&data, &mut o) as i32),
                    KV_F32 => format!("{}", f32::from_bits(u32le(&data, &mut o))),
                    KV_STRING => string(&data, &mut o),
                    KV_ARRAY => {
                        let elem = u32le(&data, &mut o);
                        let n = u64le(&data, &mut o) as usize;
                        let mut vals = Vec::new();
                        for _ in 0..n {
                            vals.push(match elem {
                                KV_STRING => string(&data, &mut o),
                                KV_F32 => format!("{}", f32::from_bits(u32le(&data, &mut o))),
                                KV_I32 => format!("{}", u32le(&data, &mut o) as i32),
                                _ => panic!("test reader: elem {elem}"),
                            });
                        }
                        format!("[{}]", vals.join(","))
                    }
                    _ => panic!("test reader: type {t}"),
                };
                kvs.push((k, v));
            }
            let mut infos = Vec::new();
            for _ in 0..tensor_count {
                let name = string(&data, &mut o);
                let n_dims = u32le(&data, &mut o) as usize;
                let mut dims = Vec::new();
                for _ in 0..n_dims {
                    dims.push(u64le(&data, &mut o));
                }
                let ty = u32le(&data, &mut o);
                let off = u64le(&data, &mut o);
                infos.push((name, dims, ty, off));
            }
            let data_start = o.div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
            (data, kvs, infos, data_start)
        };

        for (file, expect_tq) in [(&f32_file, false), (&tq_file, true)] {
            let (data, kvs, infos, data_start) = parse(file);
            // the metadata contract
            let get = |k: &str| {
                kvs.iter()
                    .find(|(key, _)| key == k)
                    .map(|(_, v)| v.clone())
                    .unwrap()
            };
            assert_eq!(get("general.architecture"), "llama");
            assert_eq!(get("llama.embedding_length"), "32");
            assert_eq!(get("llama.feed_forward_length"), "64");
            assert_eq!(get("llama.attention.head_count"), "2");
            assert_eq!(get("llama.block_count"), "2");
            assert_eq!(get("llama.vocab_size"), "16");
            assert_eq!(get("llama.context_length"), "8");
            assert_eq!(
                get("llama.attention.layer_norm_rms_epsilon"),
                format!("{}", 1e-6f32)
            );
            assert_eq!(get("llama.rope.dimension_count"), "0");
            assert_eq!(get("tokenizer.ggml.model"), "llama");
            assert!(get("tokenizer.ggml.tokens").starts_with("[0,1,2"));
            // the tensor map: names, dims, types, and the contiguity
            // the loader's adjacent-offset sizing demands
            assert_eq!(infos.len(), 1 + 11 * 2 + 2);
            let find = |name: &str| infos.iter().find(|(n, _, _, _)| n == name).unwrap().clone();
            let (_, dims, ty, _) = find("token_embd.weight");
            assert_eq!(dims, vec![32, 16]);
            assert_eq!(ty, GGML_F32);
            let (_, dims, ty, _) = find("blk.0.attn_q.weight");
            assert_eq!(dims, vec![32, 32]);
            assert_eq!(ty, if expect_tq { GGML_TQ2_0 } else { GGML_F32 });
            let (_, dims, _, _) = find("blk.0.ffn_gate.weight");
            assert_eq!(dims, vec![32, 64]); // ne=[in, out]
            let (_, dims, _, _) = find("blk.0.ffn_down.weight");
            assert_eq!(dims, vec![64, 32]);
            let (_, dims, ty, _) = find("blk.1.ffn_sub_norm.weight");
            assert_eq!(dims, vec![64]);
            assert_eq!(ty, GGML_F32);
            let (_, dims, _, _) = find("output.weight");
            assert_eq!(dims, vec![32, 16]);
            // offsets contiguous from data_start, sizes match the type
            // formulas (TQ2_0: ne/256*66; F32: ne*4)
            let mut cursor = data_start;
            for (_, dims, ty, off) in &infos {
                assert_eq!(
                    *off as usize,
                    cursor - data_start,
                    "tensor offsets must be contiguous"
                );
                let ne: u64 = dims.iter().product();
                let size = match *ty {
                    GGML_F32 => (ne * 4) as usize,
                    GGML_TQ2_0 => (ne / 256 * 66) as usize,
                    _ => panic!(),
                };
                cursor += size;
            }
            assert_eq!(
                cursor,
                data.len(),
                "the file must end at the last tensor's last byte"
            );
        }
        let _ = std::fs::remove_dir_all(&path);
    }

    use std::path::PathBuf;

    /// The d=256 arm's format contract (dashi #3 item 1): at the
    /// 256-grain-legal shape every TQ2_0 tensor's extents are ≡ 0 mod
    /// 256 on BOTH axes, and the packed bytes are exactly what the
    /// typed serving route's `quantized_row_size` derives per row
    /// (k/256 · 66 bytes) — the file a772's NEON trit-dot + Q8K
    /// activation-quant path consumes. The d=128 shape (row-multiple
    /// violation) still exports but only rides the f32-dequant route.
    #[test]
    fn tq2_0_row_grain_at_the_d256_arm_shape() {
        let config = TinyConfig {
            vocab: 98,
            d_model: 256,
            n_heads: 4,
            n_layers: 2,
            d_ff: 512,
            max_seq: 8,
            seed: 0x0F7,
            ternary: true,
        };
        let model = TinyModel::new(config);
        let dir = if Path::new("/tmp/opencode").is_dir() {
            "/tmp/opencode".to_string()
        } else {
            std::env::temp_dir().to_string_lossy().into_owned()
        };
        let path = PathBuf::from(dir).join(format!("dashi-gguf-d256-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let tq_file = path.join("d256-tq2.gguf");
        export_gguf(&model, ExportFlavor::Tq2_0, &tq_file).unwrap();

        // minimal tensor-info reader (the layout test's, size-focused)
        let data = std::fs::read(&tq_file).unwrap();
        let mut o = 0usize;
        let u32le = |d: &[u8], o: &mut usize| {
            let v = u32::from_le_bytes(d[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let u64le = |d: &[u8], o: &mut usize| {
            let v = u64::from_le_bytes(d[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let string = |d: &[u8], o: &mut usize| {
            let len = u64le(d, o) as usize;
            let s = String::from_utf8(d[*o..*o + len].to_vec()).unwrap();
            *o += len;
            s
        };
        assert_eq!(u32le(&data, &mut o), GGUF_MAGIC);
        assert_eq!(u32le(&data, &mut o), GGUF_VERSION);
        let tensor_count = u64le(&data, &mut o) as usize;
        let kv_count = u64le(&data, &mut o) as usize;
        for _ in 0..kv_count {
            string(&data, &mut o);
            let t = u32le(&data, &mut o);
            match t {
                KV_U32 | KV_I32 | KV_F32 => o += 4,
                KV_STRING => {
                    string(&data, &mut o);
                }
                KV_ARRAY => {
                    let elem = u32le(&data, &mut o);
                    let n = u64le(&data, &mut o) as usize;
                    for _ in 0..n {
                        match elem {
                            KV_STRING => {
                                string(&data, &mut o);
                            }
                            KV_I32 | KV_F32 | KV_U32 => o += 4,
                            _ => panic!("test reader: elem {elem}"),
                        }
                    }
                }
                _ => panic!("test reader: type {t}"),
            }
        }
        let mut tq_tensors = 0usize;
        let mut spans: Vec<(usize, usize)> = Vec::new(); // (off, ty-derived size)
        for _ in 0..tensor_count {
            let name = string(&data, &mut o);
            let n_dims = u32le(&data, &mut o) as usize;
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                dims.push(u64le(&data, &mut o));
            }
            let ty = u32le(&data, &mut o);
            let off = u64le(&data, &mut o) as usize;
            let size = match ty {
                GGML_F32 => (dims.iter().product::<u64>() * 4) as usize,
                GGML_TQ2_0 => {
                    tq_tensors += 1;
                    // ne = [k, n] for dashi's row-major [n][k]
                    let (k, n) = (dims[0] as usize, dims[1] as usize);
                    assert_eq!(
                        k % 256,
                        0,
                        "{name}: reduction dim k={k} must be ≡ 0 mod 256"
                    );
                    assert_eq!(n % 256, 0, "{name}: output dim n={n} must be ≡ 0 mod 256");
                    // the typed route derives bytes PER ROW: n × (k/256 · 66)
                    n * (k / 256) * 66
                }
                _ => panic!("test reader: type {ty}"),
            };
            spans.push((off, size));
        }
        // the loader sizes tensors from ADJACENT offsets: contiguity is
        // the serve-time contract (mul_mat_q asserts src0.len() ==
        // n · quantized_row_size(k, TQ2_0))
        let data_start = o.div_ceil(GGUF_ALIGNMENT) * GGUF_ALIGNMENT;
        let mut cursor = 0usize;
        for (off, size) in &spans {
            assert_eq!(*off, cursor, "tensor offsets must be contiguous");
            cursor += size;
        }
        assert_eq!(
            data_start + cursor,
            data.len(),
            "the file must end at the last tensor's last byte"
        );
        // 7 ternary projections × 2 layers
        assert_eq!(tq_tensors, 14);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// The exporter refuses the f32 model (the export is the ternary
    /// path's bridge).
    #[test]
    fn export_refuses_the_f32_model() {
        let config = TinyConfig {
            vocab: 16,
            d_model: 32,
            n_heads: 2,
            n_layers: 2,
            d_ff: 64,
            max_seq: 8,
            seed: 0x0F7,
            ternary: false,
        };
        let model = TinyModel::new(config);
        assert!(export_gguf(
            &model,
            ExportFlavor::Tq2_0,
            Path::new("/tmp/opencode/nope.gguf")
        )
        .is_err());
    }

    // ------------------------------------------------------------------
    // The TinyMLM arm (dashi #4 rung M2) — the matmulfree contract.
    // ------------------------------------------------------------------

    fn scratch(name: &str) -> PathBuf {
        let dir = if Path::new("/tmp/opencode").is_dir() {
            "/tmp/opencode".to_string()
        } else {
            std::env::temp_dir().to_string_lossy().into_owned()
        };
        let path = PathBuf::from(dir).join(format!("dashi-m2-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn mlm_config() -> dashi_model::tinymlm::TinyMLMConfig {
        dashi_model::tinymlm::TinyMLMConfig {
            vocab: 16,
            d_model: 32,
            n_layers: 2,
            d_ff: 64,
            max_seq: 8,
            seed: 0x0F7,
        }
    }

    /// CORRUPTION POINT 1 — the arch key. The exported file's
    /// `general.architecture` is `matmulfree`, NEVER `llama` (tempura's
    /// `from_gguf_name` falls unknown strings through to
    /// `Architecture::Llama` — a silent transformer forward over
    /// recurrent weights), and the file carries NO `llama.*` KVs to
    /// inherit llama machinery from.
    #[test]
    fn mlm_arch_key_never_falls_through() {
        let model = TinyMLM::new(mlm_config());
        let path = scratch("arch-key");
        let file = path.join("m.gguf");
        export_gguf_mlm(&model, ExportFlavor::Tq2_0, &file).unwrap();
        let parsed = parse_gguf(&std::fs::read(&file).unwrap()).unwrap();
        assert_eq!(
            parsed.kv_string("general.architecture").unwrap(),
            MLM_ARCH_KEY
        );
        assert_ne!(parsed.kv_string("general.architecture").unwrap(), "llama");
        assert!(
            parsed.kvs.iter().all(|(k, _)| !k.starts_with("llama.")),
            "a matmulfree file must carry zero llama.* KVs"
        );
        assert_eq!(parsed.kv_string("general.name").unwrap(), "dashi-tinymlm");
        let _ = std::fs::remove_dir_all(&path);
    }

    /// CORRUPTION POINT 2 — no positional machinery. The MLGRU has no
    /// positional encoding (the state carries position implicitly); the
    /// llama arm needed `rope.dimension_count = 0` to neutralize RoPE,
    /// this arm must carry NOTHING a loader could inherit a rotation
    /// from — the absence is the pin.
    #[test]
    fn mlm_no_positional_machinery_in_the_kv_set() {
        let model = TinyMLM::new(mlm_config());
        let path = scratch("no-rope");
        let file = path.join("m.gguf");
        export_gguf_mlm(&model, ExportFlavor::F32, &file).unwrap();
        let parsed = parse_gguf(&std::fs::read(&file).unwrap()).unwrap();
        assert!(
            parsed
                .kvs
                .iter()
                .all(|(k, _)| !k.contains("rope") && !k.contains("position")),
            "zero rope/positional KVs — found {:?}",
            parsed
                .kvs
                .iter()
                .filter(|(k, _)| k.contains("rope") || k.contains("position"))
                .map(|(k, _)| k)
                .collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    /// CORRUPTION POINT 3 — the initial state. h_{-1} = 0 is EXPLICIT
    /// machine-checkable contract (`matmulfree.mixer.initial_state =
    /// "zeros"`), never a loader-side assumption; the M3 loader matches
    /// the value exactly and fails closed on anything else.
    #[test]
    fn mlm_initial_state_is_explicit_zeros() {
        let model = TinyMLM::new(mlm_config());
        let path = scratch("init-state");
        let file = path.join("m.gguf");
        export_gguf_mlm(&model, ExportFlavor::Tq2_0, &file).unwrap();
        let parsed = parse_gguf(&std::fs::read(&file).unwrap()).unwrap();
        assert_eq!(
            parsed.kv_string("matmulfree.mixer.initial_state").unwrap(),
            "zeros"
        );
        // the dims contract the M3 loader reads
        assert_eq!(
            parsed.kv_string("matmulfree.embedding_length").unwrap(),
            "32"
        );
        assert_eq!(
            parsed.kv_string("matmulfree.feed_forward_length").unwrap(),
            "64"
        );
        assert_eq!(parsed.kv_string("matmulfree.block_count").unwrap(), "2");
        assert_eq!(parsed.kv_string("matmulfree.vocab_size").unwrap(), "16");
        assert_eq!(parsed.kv_string("matmulfree.context_length").unwrap(), "8");
        assert_eq!(
            parsed
                .kv_string("matmulfree.layer_norm_rms_epsilon")
                .unwrap(),
            format!("{}", 1e-6f32)
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    /// The tensor inventory + the round-trip gate at the small shape,
    /// BOTH flavors: the fixed documented order, the exact names, dims,
    /// types, the loader's contiguity sizing — and every tensor
    /// re-reads bit-faithfully (`verify_mlm_round_trip`): the F32
    /// tensors equal the checkpoint bits, the TQ2_0 codes equal
    /// `ternarize`'s (the trained forward's — QuantW::of calls it too),
    /// every block scale = f16(the per-tensor absmean).
    #[test]
    fn mlm_tensor_inventory_round_trips_both_flavors() {
        let model = TinyMLM::new(mlm_config());
        let path = scratch("inventory");
        for flavor in [ExportFlavor::F32, ExportFlavor::Tq2_0] {
            let file = path.join(format!("{flavor:?}.gguf"));
            export_gguf_mlm(&model, flavor, &file).unwrap();
            let parsed = parse_gguf(&std::fs::read(&file).unwrap()).unwrap();

            // the FIXED order (the module-doc inventory): 1 + 17·L + 2
            let mut want: Vec<String> = vec!["token_embd.weight".into()];
            for l in 0..2 {
                let p = format!("blk.{l}");
                want.push(format!("{p}.mixer_norm.weight"));
                for g in ["f", "c", "g", "o"] {
                    want.push(format!("{p}.mlgru_{g}.weight"));
                    want.push(format!("{p}.mlgru_{g}_sub_norm.weight"));
                    want.push(format!("{p}.mlgru_{g}.bias"));
                }
                want.push(format!("{p}.ffn_norm.weight"));
                want.push(format!("{p}.ffn_gate.weight"));
                want.push(format!("{p}.ffn_gate_sub_norm.weight"));
                want.push(format!("{p}.ffn_up.weight"));
                want.push(format!("{p}.ffn_up_sub_norm.weight"));
                want.push(format!("{p}.ffn_down.weight"));
                want.push(format!("{p}.ffn_down_sub_norm.weight"));
            }
            want.push("output_norm.weight".into());
            want.push("output.weight".into());
            let got: Vec<&str> = parsed.tensors.iter().map(|(n, ..)| n.as_str()).collect();
            assert_eq!(got, want, "the staged order is the documented contract");
            // per layer: mixer_norm + 4·(proj, gain, bias) + ffn_norm
            // + 3·(proj, gain) = 20 tensors
            assert_eq!(got.len(), 1 + 20 * 2 + 2);

            // dims + types at the shape (ne = [inner, outer])
            for (name, dims, ty, _) in &parsed.tensors {
                let want_dims: Vec<u64> = match name.as_str() {
                    n if n.contains("mlgru_")
                        && n.ends_with(".weight")
                        && !n.contains("sub_norm") =>
                    {
                        vec![32, 32]
                    }
                    n if n.ends_with("_sub_norm.weight") => {
                        if n.contains("ffn_down") {
                            vec![64]
                        } else {
                            vec![32]
                        }
                    }
                    n if n.starts_with("token_embd.") || n.starts_with("output.") => vec![32, 16],
                    n if n.ends_with("ffn_gate.weight") || n.ends_with("ffn_up.weight") => {
                        vec![32, 64]
                    }
                    n if n.ends_with("ffn_down.weight") => vec![64, 32],
                    _ => vec![32],
                };
                assert_eq!(dims, &want_dims, "{name}");
                let want_ty = match flavor {
                    ExportFlavor::F32 => GGML_F32,
                    ExportFlavor::Tq2_0 => {
                        let is_projection = !name.contains("sub_norm")
                            && !name.contains("bias")
                            && !name.contains("norm.weight")
                            && !name.starts_with("token_embd.")
                            && !name.starts_with("output.");
                        if is_projection {
                            GGML_TQ2_0
                        } else {
                            GGML_F32
                        }
                    }
                };
                assert_eq!(*ty, want_ty, "{name}");
            }
            // 14 TQ2_0 tensors at this shape (7 projections × 2 layers)
            if flavor == ExportFlavor::Tq2_0 {
                assert_eq!(
                    parsed
                        .tensors
                        .iter()
                        .filter(|(_, _, ty, _)| *ty == GGML_TQ2_0)
                        .count(),
                    14
                );
            }

            // THE round-trip gate — every tensor, bit-faithful
            verify_mlm_round_trip(&model, flavor, &file).unwrap();
        }
        let _ = std::fs::remove_dir_all(&path);
    }

    /// The d=256 grain-legal shape (dashi #2 rung 3's finding, the
    /// d256-arm contract extended to tinymlm): every TQ2_0 tensor's
    /// extents ≡ 0 mod 256 on BOTH axes — the file the typed serving
    /// route (trit-dot + Q8K activations) consumes.
    #[test]
    fn mlm_tq2_0_row_grain_at_the_d256_shape() {
        let config = dashi_model::tinymlm::TinyMLMConfig {
            vocab: 98,
            d_model: 256,
            n_layers: 2,
            d_ff: 512,
            max_seq: 8,
            seed: 0x0F7,
        };
        let model = TinyMLM::new(config);
        let path = scratch("d256");
        let file = path.join("d256-tq2.gguf");
        export_gguf_mlm(&model, ExportFlavor::Tq2_0, &file).unwrap();
        let parsed = parse_gguf(&std::fs::read(&file).unwrap()).unwrap();
        let mut tq = 0usize;
        for (name, dims, ty, _) in &parsed.tensors {
            if *ty == GGML_TQ2_0 {
                tq += 1;
                let (k, n) = (dims[0] as usize, dims[1] as usize);
                assert_eq!(
                    k % 256,
                    0,
                    "{name}: reduction dim k={k} must be ≡ 0 mod 256"
                );
                assert_eq!(n % 256, 0, "{name}: output dim n={n} must be ≡ 0 mod 256");
            }
        }
        assert_eq!(tq, 14, "7 ternary projections × 2 layers");
        verify_mlm_round_trip(&model, ExportFlavor::Tq2_0, &file).unwrap();
        let _ = std::fs::remove_dir_all(&path);
    }

    /// Byte-determinism: the export is a pure function of (model,
    /// flavor) — two exports are byte-identical (the cross-host arm of
    /// this gate runs on the GB10, recorded in the round's receipts).
    #[test]
    fn mlm_export_is_byte_deterministic() {
        let model = TinyMLM::new(mlm_config());
        let path = scratch("determinism");
        let a = path.join("a.gguf");
        let b = path.join("b.gguf");
        export_gguf_mlm(&model, ExportFlavor::Tq2_0, &a).unwrap();
        export_gguf_mlm(&model, ExportFlavor::Tq2_0, &b).unwrap();
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        let _ = std::fs::remove_dir_all(&path);
    }

    /// The F32 flavor's projections are the dequantized
    /// `trit · f32(scale)` — stage-1's arch-parity payload; and the
    /// flavors differ by EXACTLY the one recorded seam (the f16
    /// rounding of the scale) — nothing else.
    #[test]
    fn mlm_f32_flavor_is_the_dequantized_stage1_payload() {
        let model = TinyMLM::new(mlm_config());
        let params = &model.params;
        let path = scratch("f32-payload");
        let file = path.join("m.gguf");
        export_gguf_mlm(&model, ExportFlavor::F32, &file).unwrap();
        let data = std::fs::read(&file).unwrap();
        let parsed = parse_gguf(&data).unwrap();
        let (_, dims, ty, span) = parsed.tensor("blk.0.mlgru_f.weight").unwrap();
        assert_eq!(*ty, GGML_F32);
        assert_eq!(dims, &vec![32u64, 32u64]);
        let bytes = &data[span.0..span.1];
        let mut scale = 0.0f32;
        let mut codes = vec![0i8; 32 * 32];
        ternarize(params.view("l0.mixer.w_f"), &mut scale, &mut codes);
        for (i, &c) in codes.iter().enumerate() {
            let got = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            let want = c as f32 * scale;
            assert_eq!(got.to_bits(), want.to_bits(), "element {i}");
        }
        let _ = std::fs::remove_dir_all(&path);
    }
}
