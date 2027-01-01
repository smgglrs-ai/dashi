# dashi numerics path: the driver-dependence mechanism inventory

(the owner's 2027-01-01 ruling context: "reproducibility should survive
driver upgrade, otherwise machines can't be updated for CVEs" — this maps
the surfaces, cites the code, and states what the driver-independence gate
empirically adds on top. Recorded regardless of the gate's verdict.)

## The pipeline (where the bits come from)

Tile Rust AST (dashi-kernels, `#[cutile::entry]`) → cutile-compiler
(frontend, pure Rust) → `.tileiras` bytecode → **`tileiras` subprocess**
(TOOLKIT binary at `/usr/local/cuda-13.5/bin/tileiras`, content-fingerprinted
by `--version` output + sha256 in every cubin cache key —
`cuda_tile_runtime_utils.rs:263` "Identifies which `tileiras` binary
compiled a cubin... belongs in every cache key that names a cubin") →
**cubin = SASS for sm_121** → content-addressed disk cache (SHA-256 over
bytecode + gpu_name + opt_level + fingerprint; torn entries are misses,
never loads) → `load_module_from_bytes(cubin)` → `cuModuleLoadData` →
the driver EXECUTES the SASS as-is.

## The inventory, surface by surface

| surface | class | driver-coupled? |
|---|---|---|
| kernel codegen (SASS emission) | `tileiras` — TOOLKIT, not driver | NO — a toolkit change re-JITs every cubin by construction (the fingerprint is in the cache key); a DRIVER change re-loads the SAME SASS bytes |
| PTX / driver-side JIT | **ABSENT by construction** — the module loads from cubin bytes; the driver-rejection fallback (`load_kernel_binary`, tile_kernel.rs:928) EVICTS + RECOMPILES via tileiras, never a PTX JIT. No `cuModuleLoadDataEx` JIT flags, no embedded PTX in the numerics path | NO — there is no driver JIT surface to drift |
| math libraries | **ZERO driver-provided math in the numerics path**: the bitexact exp is a fixed-order polynomial IN-KERNEL, the bitexact ln a Chebyshev-seed Newton IN-KERNEL (cutile_ternary.rs `bitexact_exp`/`bitexact_ln` — the exp/log classes' whole point); sqrt/divf are pinned IEEE ops (NearestEven + no-FTZ) compiled to SASS instructions; no libdevice, no `__nv_` intrinsics in the gated kernels | NO |
| FMA contraction | a `tileiras` (toolchain) property — pinned EMPIRICALLY (the STE/lm_head classes measured the toolchain uncontracted at [1] and [W]; the extract×generic product forms are per-rung pins, fail-closed) | NO (toolkit class — a toolkit upgrade re-gates by the standing toolchain-empirical law; the tileiras sha in the cache key forces the recompile) |
| SASS execution semantics | the driver loads and runs the SASS; instruction semantics are architectural. The empirical question the gate answers END-TO-END: is EXECUTION bit-stable across driver versions (allocation, module loading, SM scheduling — none of which touch arithmetic per the pinned schedules) | **THE GATE'S QUESTION — empirically verified, not assumed** |
| launch/sync/CTA scheduling | proven BIT-INVISIBLE with evidence: the CTA-structure round (G5–G16 + det-gate checksums reproduced EXACTLY through `num_worker_warps_per_cta` changes — scheduling, never arithmetic), the async sweep (ON≡OFF checksums through 71→21 sync restructure), the capture round (ON≡OFF through graph replay) | NO (proven) |
| host CPU path (companions, checksums, AdamW) | aarch64 libm + Rust — host_class_fingerprint `0x4558c3d239152736` | NO |

## The verdict-shape

The numerics path is **AOT-equivalent by construction**: toolkit-produced
cubins, content-cached, driver-loaded as SASS, no PTX JIT, no driver math.
What construction CANNOT prove is execution bit-stability — that is the
driver-independence gate's empirical contribution (the natural experiment:
the 2027-01-01 CVE upgrade). The standing procedure per upgrade: the
fingerprint battery re-run (G5–G16 + det-gate) at the unchanged tree; green
= the CVE patch is free; red = the P1 finding, root-caused against the
tileiras sha (toolkit drift vs driver-execution drift).

— the #4 spikes + driver-gate agent, recorded 2027-01-01 ~15:30 CET
