# The M2 export surface vs tempura#62's expected serving surface (the G5 cross-check)
# (read-only against tempura @ fa5a3640; the serving round — tempura#62 T1/M3 — is next)

tempura#62 §3 item 4 (the export/loader contract) and §1 (the arch spec),
graded line by line against the M2 artifact (both flavors, anchor shape):

| tempura#62 expects (VERIFIED/groomed) | the M2 export | verdict |
|---|---|---|
| FFN half: "the validated llama-SwiGLU ternary mapping verbatim (gate/up/down TQ2_0 + gains at trained placement)" | `blk.{l}.ffn_{gate,up,down}.weight` TQ2_0 (llama names); gains `blk.{l}.ffn_{gate,up,down}_sub_norm.weight` F32 at each projection's input — the BitLinear-internal placement BY CONSTRUCTION (the trained placement); TQ2_0 in the ggml stride geometry, every block scale = f16(the per-tensor absmean), never re-quantized per block; row-major [out,in] → ne=[in,out], zero transposes | MATCH |
| Mixer half: "new tensor surface — 4 TQ2_0 projections + 4 gains + 4 biases per layer" | `blk.{l}.mlgru_{f,c,g,o}.weight` TQ2_0 ×4 + `…_sub_norm.weight` F32 ×4 + `….bias` F32 ×4 (b_f/b_c/b_g/b_o zero-init-trained, exported as trained) | MATCH |
| "embedding/lm_head F32" | `token_embd.weight` F32, `output.weight` F32 (dashi keeps lm_head f32 — the reference's ternarized-lm_head divergence honored: the M3 loader must not assume either, per #62 §1) | MATCH |
| "f32-flavor (dequantized trit·scale) as the stage-1 arch-parity file before the packed stage-2" | `--flavor f32` writes trit·f32(scale) F32 tensors (stage-1); `--flavor tq2_0` packs the trained codes + f16 scales (stage-2); the two differ by EXACTLY the one fp16 scale rounding (the recorded stage-2 seam) | MATCH |
| The arch key: "SPECULATED name: matmulfree — the dashi exporter and this loader must agree; the naming is a rung-1 design decision" | ADOPTED `matmulfree`; `general.architecture == "matmulfree"` pinned by test; tempura's `from_gguf_name` (@fa5a3640 config.rs:372-390) matches NO existing arm for it — the M3 round grows the explicit arm (and should refuse unknown keys, never fall through to Llama) | MATCH (speculative→decided) |
| §1's equations → tensor surface: a_f/a_c/a_g = BitLinear + bias; op = a_g ⊙ σ(h); o = BitLinear_o + b_o; h_{-1} = 0 | mlgru_{f,c,g} + biases; mlgru_o + bias; `matmulfree.mixer.initial_state = "zeros"` (the h_{-1}=0 convention EXPLICIT — the M3 loader matches "zeros" exactly, fails closed otherwise); state size = embedding_length (h ∈ R^d/layer) | MATCH |
| §1: the FFN "no biases there" | zero .bias tensors on the FFN side | MATCH |
| "config keys for the mixer (which projections carry gains/biases)" (#62 §3 item 1) | the name grammar self-describes the wiring (every projection P carries P_sub_norm; mixer projections carry .bias) + `matmulfree.layer_norm_rms_epsilon` governs ALL RMSNorms (block norms + the 7 BitLinear gains — one EPS, tinymlm.rs:167); dims KVs: embedding_length/feed_forward_length/block_count/vocab_size/context_length | MATCH |
| NO positional machinery (the rope.dimension_count=0-equivalent corruption point) | ZERO rope/positional KVs (test-pinned absence — nothing a loader could inherit a rotation from; the recurrence's state carries position implicitly) | MATCH |

The M3 loader's inputs are all present: the arch key, the dims, the eps,
the state convention, the full named tensor inventory (43 tensors at the
anchor shape: 20/layer), the two flavors. The TQ2_0 block format is the
one tempura's typed path already decodes (first-class ggml type 35 —
validated in the ternary loop end-to-end, incl. the external
ggml-quants.c anchor); at the anchor's d=128 the k-axis grain violation
routes the file through tempura's f32-dequant loader path (the recorded
row-multiple grain — warned per-tensor at export, never silent; a d=256
tinymlm opens the typed route, gated by test).
