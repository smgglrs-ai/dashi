//! The GGUF exporter — the dashi-trains-tempura-serves bridge (dashi #2
//! rung 2).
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

use std::io::Write;
use std::path::Path;

use dashi_kernels::ternary::ternarize;
use dashi_model::checkpoint::{Checkpoint, LoadedCheckpoint};
use dashi_model::tiny::{TinyConfig, TinyModel};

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

    let mut head = Vec::new();
    put_u32(&mut head, GGUF_MAGIC);
    put_u32(&mut head, GGUF_VERSION);
    put_u64(&mut head, tensors.len() as u64);
    put_u64(&mut head, kvs.len() as u64);
    for (k, v) in &kvs {
        put_kv(&mut head, k, v);
    }
    // tensor infos: offsets are RELATIVE to the 32-byte-aligned data
    // start, tensors laid out CONTIGUOUSLY (the loader derives byte
    // sizes from adjacent offsets — any padding would corrupt sizes)
    let mut info = Vec::new();
    let mut rel = 0u64;
    for t in &tensors {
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
    for t in &tensors {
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
}
